"""Two-rank replay exposure layered on the reference current-domain sampler.

The dataset must concatenate the unchanged reference current dataset followed
by indexed, context-validated saved seats. Replay occupies separate full batches;
no current seat is removed to make room for memory. This is a sampler primitive,
not a completed LDMR sequence or method/checkpoint identity.
"""
from copy import deepcopy
import math
import torch
from torch.utils.data import Sampler
from mmengine.dataset import DefaultSampler
from mmengine.dist import get_dist_info
from mmdet3d.registry import DATA_SAMPLERS
from .contract import stage_spec


@DATA_SAMPLERS.register_module()
class CDCILExtraReplaySampler(Sampler):
    def __init__(self, dataset, stage, current_size, replay_ids, seed=0,
                 shuffle=True, replay_draws=None):
        spec = stage_spec(stage)
        self.rank, self.world_size = get_dist_info()
        if self.world_size != 2:
            raise ValueError('aligned replay requires two training ranks')
        if stage == 1 or type(current_size) is not int or current_size != spec['samples_per_epoch']:
            raise ValueError('replay needs a later stage and the reference current partition')
        if (not isinstance(replay_ids, list) or not replay_ids
                or any(not isinstance(x, str) or not x for x in replay_ids)
                or len(set(replay_ids)) != len(replay_ids)):
            raise ValueError('saved replay seats need unique explicit identities')
        if len(dataset) != current_size + len(replay_ids):
            raise ValueError('dataset must contain current partition then exact replay seats')
        if (hasattr(dataset, 'replay_ids') and list(dataset.replay_ids) != replay_ids
                or hasattr(dataset, 'current_size') and dataset.current_size != current_size):
            raise ValueError('sampler seat order differs from the native replay dataset')
        if replay_draws is None:
            replay_draws = len(replay_ids)
        if type(replay_draws) is not int or replay_draws < len(replay_ids):
            raise ValueError('replay draws must cover every saved seat')
        self.dataset, self.stage = dataset, stage
        self.current_size, self.replay_ids = current_size, list(replay_ids)
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0
        self.current = DefaultSampler(range(current_size), shuffle=shuffle, seed=seed, round_up=True)
        self.replay_total = math.ceil(replay_draws / 8) * 8
        self.weights = torch.ones(len(replay_ids), dtype=torch.double)
        self.review_k = -1
        self.review_receipt = None

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self.epoch = epoch
        self.current.set_epoch(epoch)

    def update_review(self, weights_by_id, review_k):
        """Accept already validated LD weights; caller seals measurement evidence."""
        if type(review_k) is not int or review_k != self.review_k + 1:
            raise ValueError('review segments must advance once in order')
        if set(weights_by_id) != set(self.replay_ids):
            raise ValueError('review weights must cover exactly the saved seats')
        values = [weights_by_id[x] for x in self.replay_ids]
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or v < 1 for v in values):
            raise ValueError('review weights must be finite and at least one')
        weights = torch.tensor(values, dtype=torch.double)
        # Scale before multinomial to avoid overflow for large finite scores.
        self.weights = weights / weights.max()
        self.review_k = review_k
        self.review_receipt = dict(review_k=review_k, weights_by_id=dict(weights_by_id),
                                   exposure=self.exposure())
        return deepcopy(self.review_receipt)

    def exposure(self):
        current_per_rank = len(self.current)
        return dict(stage=self.stage, current_samples=self.current_size,
                    current_padded_per_rank=current_per_rank,
                    current_steps_per_epoch=math.ceil(current_per_rank / 4),
                    replay_seats=len(self.replay_ids), replay_draws=self.replay_total,
                    replay_steps_per_epoch=self.replay_total // 8,
                    optimizer_steps_per_epoch=math.ceil(current_per_rank / 4) + self.replay_total // 8,
                    extra_memory='saved_scene_replay_separate_batches')

    def __len__(self):
        return len(self.current) + self.replay_total // 2

    def __iter__(self):
        # Every rank constructs the same global memory list before sharding.
        # Membership changes only at LD review boundaries; epoch shuffling below
        # must not redraw weighted seats between those boundaries.
        generator = torch.Generator().manual_seed(self.seed + 9000 + 100 * self.stage + self.review_k + 1)
        count = len(self.replay_ids)
        draws = list(range(count))  # strict saved-seat coverage
        extra = self.replay_total - count
        if extra:
            draws += torch.multinomial(self.weights, extra, replacement=True,
                                       generator=generator).tolist()
        if self.shuffle:
            shuffle_generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(draws), generator=shuffle_generator).tolist()
            draws = [draws[i] for i in order]
        memory = [self.current_size + x for x in draws[self.rank::2]]
        # Replay first, in full batches, leaves the final partial current batch
        # exactly as DefaultSampler/DataLoader would emit it without replay.
        return iter(memory + list(self.current))
