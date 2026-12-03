"""Loader/helpers for the frozen class manifest (class_manifest.json).

The manifest fixes the dataset order and, per stage, which unified classes
are revealed. This repository ships Order 1 (the canonical order). The
INCREMENTAL_MANIFEST env var overrides the default manifest path, so a new
order is a new JSON file with the same schema; subprocess drivers inherit it."""
import json
import os
import os.path as osp

MANIFEST_PATH = os.environ.get(
    'INCREMENTAL_MANIFEST',
    osp.join(osp.dirname(osp.abspath(__file__)), 'class_manifest.json'))


class Manifest:
    """Frozen per-stage revealed class sets."""

    def __init__(self, path=MANIFEST_PATH):
        with open(path) as f:
            self._m = json.load(f)
        self.stage_order = self._m['stage_order']
        self.datasets_classes = self._m['datasets_classes']
        self.unified_classes = self._m['unified_classes']
        self.stages = self._m['stages']

    def dataset_at(self, stage):
        """Dataset name of 1-based stage index."""
        return self.stage_order[stage - 1]

    def stage_of(self, dataset):
        """1-based stage index of a dataset name."""
        return self.stage_order.index(dataset) + 1

    def revealed(self, stage):
        """Sorted list C_k of unified classes revealed after stage k.

        stage=0 returns the empty list.
        """
        if stage == 0:
            return []
        return list(self.stages[stage - 1]['revealed_classes'])

    def new_classes(self, stage):
        return list(self.stages[stage - 1]['new_classes'])

    def canonical(self, dataset):
        """The dataset's positional class list (its native label space)."""
        return list(self.datasets_classes[dataset])

    def name_to_index(self, class_list):
        return {c: i for i, c in enumerate(class_list)}


_manifest = None


def get_manifest(path=MANIFEST_PATH):
    global _manifest
    if _manifest is None or path != MANIFEST_PATH:
        m = Manifest(path)
        if path != MANIFEST_PATH:
            return m
        _manifest = m
    return _manifest

