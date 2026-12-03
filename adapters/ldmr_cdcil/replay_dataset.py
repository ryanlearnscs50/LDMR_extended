"""Native current partition plus explicitly indexed saved replay scenes.

Callers must verify bank provenance before supplying seats. This wrapper validates
scene membership/context and never uses a native random-index __getitem__ for
saved memory. It keeps the current reference dataset object and its sampling.
"""
from copy import deepcopy
from pathlib import Path
from torch.utils.data import Dataset
from mmdet3d.registry import DATASETS
from .contract import stage_spec
from .contexts import replay_context
import ldmr_cdcil.replay  # register the label transform


def replay_pipeline(pipeline, context, target_stage):
    expected = replay_context(context['dataset'], context['saved_stage'], 'revealed')
    if context != expected or context['saved_stage'] >= target_stage:
        raise ValueError('replay template must emit its saved revealed vocabulary')
    result = deepcopy(pipeline)
    found = []
    for i, transform in enumerate(result):
        kind = transform['type']
        if 'Pseudo' in kind or kind == 'CDCILReplayTargets':
            raise ValueError('replay template must contain native GT only')
        if kind == 'RemapToRevealedClasses':
            if (transform['stage'] != context['saved_stage']
                    or transform['dataset'] != context['dataset']
                    or transform.get('label_visibility', 'all_current') != 'all_current'):
                raise ValueError('replay template label mapping differs from saved context')
            found.append(i)
    if len(found) != 1:
        raise ValueError('replay template needs exactly one native-to-saved mapping')
    result.insert(found[0] + 1, dict(type='CDCILReplayTargets', context=context, target_stage=target_stage))
    return result


@DATASETS.register_module()
class CDCILReplayDataset(Dataset):
    def __init__(self, current, replay_templates, seats, stage):
        spec = stage_spec(stage)
        if stage == 1 or not seats:
            raise ValueError('later stages require explicit saved seats')
        self.stage = stage
        self.current = DATASETS.build(current)
        self.current_size = len(self.current)
        if self.current_size != spec['samples_per_epoch']:
            raise ValueError('current dataset partition differs from reference')
        self._metainfo = deepcopy(self.current.metainfo)
        self.children, lookup = [], {}
        for template in replay_templates:
            item = deepcopy(template)
            context = item.pop('cdcil_replay_context')
            item['pipeline'] = replay_pipeline(item['pipeline'], context, stage)
            if item.get('test_mode', False) or 'indices' in item:
                raise ValueError('replay requires full native training templates')
            child = DATASETS.build(item)
            child.full_init()
            child_index = len(self.children)
            self.children.append(child)
            population = len(child.data_address) if child.serialize_data else len(child.data_list)
            for index in range(population):
                info = child.get_data_info(index)
                path = str(Path(info['lidar_points']['lidar_path']).resolve())
                if path in lookup:
                    raise ValueError('duplicate native replay training scene')
                if context['dataset'] not in Path(path).parts:
                    raise ValueError('replay context domain differs from native point path')
                lookup[path] = (child_index, index, context)
        self.records, self.replay_ids = [], []
        for seat in seats:
            if set(seat) != {'lidar_path', 'context'}:
                raise ValueError('saved seat needs exact point identity and label context')
            path = str(Path(seat['lidar_path']).resolve())
            if path in self.replay_ids or path not in lookup:
                raise ValueError('duplicate or absent saved training scene')
            child_index, index, context = lookup[path]
            if seat['context'] != context:
                raise ValueError('saved seat and native template contexts differ')
            self.records.append((child_index, index, path))
            self.replay_ids.append(path)

    @property
    def metainfo(self):
        return deepcopy(self._metainfo)

    def __len__(self):
        return self.current_size + len(self.records)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < self.current_size:
            return self.current[index]
        child_index, native_index, expected_path = self.records[index - self.current_size]
        # prepare_data uses the exact native record and pipeline, bypassing
        # partition randomization/refetch. A rejected saved scene is an error.
        sample = self.children[child_index].prepare_data(native_index)
        if sample is None or str(Path(sample['data_samples'].lidar_path).resolve()) != expected_path:
            raise ValueError('native replay pipeline rejected or replaced the selected seat')
        return sample
