#!/usr/bin/env python
"""Prepare the one-based NYU40 box labels expected by the incremental configs.

The current 40-class converter already emits raw NYU40 IDs. Older index files
may use zero-based positions in the class table. Check class names and ranges
before preserving or shifting the labels. For a legacy file with ambiguous IDs
and no names, specify its known --source-label-space. Other fields are retained.
"""
import argparse
import os
import pickle
import runpy
import tempfile
from pathlib import Path

import numpy as np

SPLITS = ('train', 'val', 'test')
MAPPING = (Path(__file__).resolve().parents[2] / 'configs' / '_base_' /
           'class_mappings' / 'scannet_nyu40_mapping.py')
CLASS_NAMES = np.asarray(runpy.run_path(str(MAPPING))['NYU40_CLASSES'])
SOURCE_OFFSETS = {'nyu40': 0, 'nyu40_zero_based': 1}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, default=Path('data/scannet'),
                   help='Directory holding scannet_infos_<split>_40class.pkl')
    p.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS)
    p.add_argument('--source-label-space', choices=SOURCE_OFFSETS,
                   help='Known input numbering when names and ranges are ambiguous')
    p.add_argument('--overwrite', action='store_true',
                   help='Rewrite an existing *_corrected.pkl')
    return p.parse_args()


def correct(infos, source_label_space=None):
    """Validate one split, then normalize its box labels to raw NYU40 IDs."""
    possible = ({SOURCE_OFFSETS[source_label_space]} if source_label_space
                else set(SOURCE_OFFSETS.values()))
    annotated = []
    for info in infos:
        annos = info.get('annos', {})
        if not annos or 'class' not in annos:
            continue
        labels = np.asarray(annos['class'])
        if labels.size == 0:
            continue
        if labels.ndim != 1 or labels.dtype.kind not in 'iu':
            raise ValueError('Expected a one-dimensional array of integer NYU40 IDs')
        names = None
        if 'name' in annos:
            # Older exports spell floor_mat and shower_curtain with spaces.
            names = np.char.replace(np.asarray(annos['name']).astype(str), ' ', '_')
        # Compare in the stored integer range before adding an offset.
        possible = {
            offset for offset in possible
            if labels.min() >= 1 - offset and labels.max() <= len(CLASS_NAMES) - offset
            and (names is None or
                 np.array_equal(names, CLASS_NAMES[labels.astype(np.int64) + offset - 1]))
        }
        if not possible:
            raise ValueError('Inconsistent NYU40 class IDs, class names or declared label space')
        annotated.append((annos, labels))
    if not annotated:
        return 0, 0
    if len(possible) != 1:
        raise ValueError('Ambiguous NYU40 IDs: supply the known --source-label-space')
    offset = possible.pop()
    if offset:
        for annos, labels in annotated:
            annos['class'] = labels.astype(np.int64) + offset
    return len(annotated), sum(labels.size for _, labels in annotated)


def write_index(path, infos, overwrite):
    """Publish a complete index while respecting an existing destination."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            pickle.dump(infos, stream)
            stream.close()
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    args = parse_args()
    for split in args.splits:
        src = args.data_root / f'scannet_infos_{split}_40class.pkl'
        dst = args.data_root / f'scannet_infos_{split}_40class_corrected.pkl'
        if not src.exists():
            print(f'{split:<6} skip: {src} not found')
            continue
        if dst.exists() and not args.overwrite:
            print(f'{split:<6} skip: {dst.name} exists (use --overwrite)')
            continue

        with open(src, 'rb') as f:
            infos = pickle.load(f)
        n_scenes, n_boxes = correct(infos, args.source_label_space)
        write_index(dst, infos, args.overwrite)
        print(f'{split:<6} {len(infos):>5} scenes -> {dst.name}  '
              f'({n_scenes} annotated, {n_boxes} boxes in NYU40 numbering)')


if __name__ == '__main__':
    main()
