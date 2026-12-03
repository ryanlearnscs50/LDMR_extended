"""Backbone-independent six-dataset order and exact-name label mappings.

Dataset increments expose every annotated class in the current dataset. They
are not class increments: a previously seen name can occur in a new domain.
Names intentionally follow UniDet3D verbatim, without guessed synonym merges.
"""
import hashlib
import json
from pathlib import Path


DATASET_ORDER = ('scannet', 'arkitscenes', 's3dis', 'multiscan', '3rscan', 'scannetpp')


class DatasetIncrementalProtocol:
    def __init__(self, classes):
        if set(classes) != set(DATASET_ORDER):
            raise ValueError('expected exactly the six native dataset vocabularies')
        self.classes = {}
        for dataset in DATASET_ORDER:
            names = tuple(classes[dataset])
            if (not names or any(not isinstance(n, str) or not n for n in names)
                    or len(set(names)) != len(names) or 'no_obj' in names):
                raise ValueError(f'invalid class names for {dataset}')
            self.classes[dataset] = names
        self.global_classes = tuple(sorted(set().union(*self.classes.values())))
        self.local_to_global = {
            d: tuple(self.global_classes.index(n) for n in self.classes[d])
            for d in DATASET_ORDER}
        payload = dict(order=DATASET_ORDER, classes=self.classes,
                       label_policy='exact_name_union', version=1)
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def seen_datasets(self, stage):
        if type(stage) is not int or not 1 <= stage <= len(DATASET_ORDER):
            raise ValueError('dataset stage must be an integer from 1 through 6')
        return DATASET_ORDER[:stage]

    def current_dataset(self, stage):
        return self.seen_datasets(stage)[-1]

    def seen_classes(self, stage):
        return tuple(sorted(set().union(*(self.classes[d] for d in self.seen_datasets(stage)))))

    def pseudo_classes(self, stage):
        """Old names missing from current annotations, in global label indices."""
        current = self.current_dataset(stage)
        old = set(self.seen_classes(stage - 1)) if stage > 1 else set()
        return tuple(self.global_classes.index(n) for n in sorted(old - set(self.classes[current])))

    def scene_key(self, dataset, scene_id):
        if dataset not in self.classes or not isinstance(scene_id, str) or not scene_id:
            raise ValueError('scene identity needs a known dataset and nonempty string ID')
        # JSON encoding avoids delimiter collisions in arbitrary source IDs.
        return json.dumps([dataset, scene_id], separators=(',', ':'))


def native_dataset_from_path(path, allowed=DATASET_ORDER):
    matches = [d for d in allowed if d in Path(path).parts]
    if len(matches) != 1:
        raise ValueError(f'point path must identify exactly one native dataset: {path}')
    return matches[0]
