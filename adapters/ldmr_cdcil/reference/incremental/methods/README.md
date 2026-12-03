# Adding a continual-learning method

Sequential fine-tuning is the only method shipped. A new method touches four
places; nothing under `unidet3d/`, `tools/` or `configs/` is edited (those
stay byte-identical to upstream UniDet3D, so upstream fixes can be diffed in).

## 1. The model: subclass `UniDet3DIncremental`

```python
# incremental/methods/my_method.py
from mmdet3d.registry import MODELS
from incremental.model import UniDet3DIncremental


@MODELS.register_module()
class UniDet3DMyMethod(UniDet3DIncremental):
    def __init__(self, *args, my_weight=1.0, prev_ckpt=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.my_weight = my_weight
        self.prev_ckpt = prev_ckpt     # set per stage by the driver (step 3)

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        losses = super().loss(batch_inputs_dict, batch_data_samples, **kwargs)
        # add terms here, e.g. losses['my_term'] = self.my_weight * ...
        return losses
```

If the method needs intermediate tensors that `UniDet3D.loss` does not
return (decoder queries, per-query logits), copy `UniDet3D.loss`
(`unidet3d/unidet3d.py:277`) into the subclass and say so in its docstring:
a copied method drifts silently if upstream changes.

## 2. Register it

- add `from .methods.my_method import UniDet3DMyMethod` to
  `incremental/__init__.py` (configs import the package, so the registry only
  knows what is imported there);
- add a row `'my_method': 'UniDet3DMyMethod'` to `METHODS` in
  `incremental/run_experiment.py`. Generated configs then carry
  `model.type='UniDet3DMyMethod'`.

Configs are generated per run: `incremental/configs/<run>/`. Never hand-edit
them; change `config_builders.build_stage_train_cfg` or pass
`--cfg-options model.my_weight=2.0` to the driver.

## 3. Per-stage inputs from the driver

`run_experiment.run_incremental` is the stage loop. Anything a stage needs
from the previous one goes into `stage_opts` there, before `train_stage`. For
example, a teacher = the previous stage's final checkpoint:

```python
if args.method == 'my_method' and stage > 1:
    stage_opts.append(f'model.prev_ckpt={prev}')
```

`prev` is the previous stage's last-epoch checkpoint (before head surgery,
i.e. with the previous head width).

## 4. Evaluation stays one model

`eval_stage` loads **one** checkpoint into a plain `UniDet3D`
(`config_builders.build_eval_cfg`), and `eval_guard.py` refuses checkpoints
that carry a second model. If your model stores a teacher inside itself
(e.g. `self.teacher = ...`), its weights land in the checkpoint as
`teacher.*` keys: write a copy without them (delete the keys **in place** from
the loaded `state_dict`, see trap 2) and evaluate that. A method whose
forward pass differs at test time registers an evaluation model type and
passes it with `eval_stage --model-type <type>` (and
`build_eval_cfg(model_type=...)`); it must still deploy as one network from
one checkpoint.

## Traps we hit

1. **`_select_queries` mutates ground truth in place.**
   `UniDet3D._select_queries` (`unidet3d/unidet3d.py:182`) randomly subsamples
   queries on scenes with more than `query_thr` (3000) superpoints and
   overwrites `gt_instances[i].sp_centers` with the subsample (`:213`). Calling
   it twice on the same `gt_instances` (e.g. once for a teacher, once for the
   student) indexes an already-truncated tensor: an `IndexError`, or, worse,
   teacher and student queries that silently do not correspond. Draw the
   indices once and reuse them for both.
2. **Rebuilding a `state_dict` as a plain `dict` drops `_metadata`.** The
   spconv backbone's load hook reads `_metadata` to detect its weight layout;
   without it the weights load transposed and mAP collapses to about 0.0004
   with no error. Mutate the loaded `OrderedDict` in place, or copy
   `_metadata` across (`head_surgery.py` does).
3. **Test batch size is 1.** `predict_by_feat` reads element `[0]` of every
   input; a larger test batch evaluates only the first scene of each batch.
4. **Only ScanNet's test pipeline is deterministic**; the other five sample
   points at random, so evaluate with 2 passes and compare means.
5. **Per-dataset settings are parallel lists** in a fixed dataset order
   (`bbox_by_mask`, `use_superpoints`, `fast_nms`, decoder `datasets` /
   `angles`, criterion `topk` / `datasets_weights`, `test_cfg.iou_thr`).
   `config_builders.build_model_cfg` rebuilds all of them from one entry list;
   add per-dataset options there, never by editing one list by hand.
6. **Replay datasets and `partition`.** mmdet3d's `Seg3DDataset.__init__`
   re-slices `data_list` by `get_scene_idxs()`, and UniDet3D's ScanNet dataset
   returns `arange(len(self))`. A ScanNet subclass that shortens `__len__` to a
   partition keeps only the **first** `int(partition × n)` scenes, not a
   random subset, without an error. Override `get_scene_idxs` to span the whole
   list if you build a memory bank from ScanNet.
7. **MinkowskiEngine allocates on the current CUDA device**, so
   `model.to('cuda:3')` is not enough for a side computation: set
   `CUDA_VISIBLE_DEVICES` and run it as a subprocess, as the driver does.
8. **`SpConvUNet(use_sync_bn=False)` is ignored below the top level**
   (upstream positional-argument bug): the backbone still contains
   `SyncBatchNorm` and needs a process group even on one GPU.

