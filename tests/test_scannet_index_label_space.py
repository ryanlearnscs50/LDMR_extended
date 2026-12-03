import json
import pickle
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.data_converter.scannet_correct_class_ids import correct


ROOT = Path(__file__).resolve().parents[1]


def test_public_scannet_index_preparation_preserves_raw_labels(tmp_path):
    metadata = tmp_path / 'meta_data'
    metadata.mkdir()
    (metadata / 'scannetv2-labels.combined.tsv').write_text(
        'raw_category\tnyu40id\nchair\t5\notherprop\t40\n')
    splits = [('train', 5, 'chair'), ('val', 40, 'otherprop'), ('test', None, None)]
    for index, (split, label, name) in enumerate(splits):
        scene = f'scene{index:04d}_00'
        (metadata / f'scannetv2_{split}.txt').write_text(scene + '\n')
        directory = tmp_path / ('scans' if label is not None else 'scans_test') / scene
        directory.mkdir(parents=True)
        (directory / f'{scene}_vh_clean_2.ply').write_text(
            'ply\nformat ascii 1.0\nelement vertex 2\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\n'
            'end_header\n0 0 0 0 0 0\n1 1 1 255 255 255\n')
        (directory / f'{scene}.txt').write_text('')
        if label is not None:
            (directory / f'{scene}.aggregation.json').write_text(json.dumps(
                {'segGroups': [{'objectId': 0, 'label': name, 'segments': [1]}]}))
            (directory / f'{scene}_vh_clean_2.0.010000.segs.json').write_text(
                json.dumps({'segIndices': [1, 1]}))
    (metadata / 'scannet_train.txt').write_text(
        (metadata / 'scannetv2_train.txt').read_text() +
        (metadata / 'scannetv2_val.txt').read_text())
    subprocess.run([sys.executable, str(ROOT / 'data/scannet/batch_load_scannet_data_40class.py')],
                   cwd=tmp_path, check=True)
    subprocess.run([sys.executable, 'tools/create_data.py', 'scannet',
                    '--root-path', str(tmp_path), '--out-dir', str(tmp_path),
                    '--extra-tag', 'scannet', '--use-40-classes'], cwd=ROOT, check=True)
    subprocess.run([sys.executable, 'tools/data_converter/scannet_correct_class_ids.py',
                    '--data-root', str(tmp_path)], cwd=ROOT, check=True)
    for split, label, name in splits:
        with (tmp_path / f'scannet_infos_{split}_40class_corrected.pkl').open('rb') as stream:
            info, = pickle.load(stream)
        if label is None:
            assert 'annos' not in info
        else:
            np.testing.assert_array_equal(info['annos']['class'], [label])
            np.testing.assert_array_equal(info['annos']['name'], [name])


def test_legacy_names_and_explicit_numbering():
    named = {'class': np.array([4, 19, 27]), 'name': ['chair', 'floor mat', 'shower curtain']}
    assert correct([{'annos': named}]) == (1, 3)
    np.testing.assert_array_equal(named['class'], [5, 20, 28])
    with pytest.raises(ValueError, match='Inconsistent'):
        correct([{'annos': named}], 'nyu40_zero_based')

    unnamed = {'class': np.array([4])}
    with pytest.raises(ValueError, match='Ambiguous'):
        correct([{'annos': unnamed}])
    assert correct([{'annos': unnamed}], 'nyu40') == (1, 1)
    np.testing.assert_array_equal(unnamed['class'], [4])
    assert correct([{'annos': unnamed}], 'nyu40_zero_based') == (1, 1)
    np.testing.assert_array_equal(unnamed['class'], [5])


def test_mixed_numbering_fails_before_changing_labels():
    old = {'class': np.array([4]), 'name': ['chair']}
    current = {'class': np.array([40]), 'name': ['otherprop']}
    with pytest.raises(ValueError, match='Inconsistent'):
        correct([{'annos': old}, {'annos': current}])
    np.testing.assert_array_equal(old['class'], [4])
