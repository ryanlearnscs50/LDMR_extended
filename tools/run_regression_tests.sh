#!/usr/bin/env bash
# Run the complete suite in separate legacy and native framework processes.
set -euo pipefail

: "${LEGACY:?Set LEGACY to the absolute path of the legacy environment's Python}"
: "${HOST:?Set HOST to the absolute path of the UniDet3D environment's Python}"
: "${UNIDET3D_ROOT:?Set UNIDET3D_ROOT to the pinned upstream UniDet3D checkout}"
src=$(cd "$(dirname "$0")/.." && pwd)
upstream=$(cd "$UNIDET3D_ROOT" && pwd)
reference="$src/adapters/ldmr_cdcil/reference"
export UNIDET3D_ROOT="$upstream" LDMR_UNIDET3D_UPSTREAM="$upstream" LDMR_LEGACY_PYTHON="$LEGACY"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

legacy_tests=()
native_root_tests=()
for file in "$src"/tests/test_*.py; do
    case "${file##*/}" in
        test_cdcil_tr3d*|test_cdcil_joint_legacy.py) legacy_tests+=("$file") ;;
        test_cdcil_*|test_unidet3d_rotated_diou.py|test_unidet3d_sunrgbd.py) native_root_tests+=("$file") ;;
        *) legacy_tests+=("$file") ;;
    esac
done

cd "$src"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$src:$src/adapters:$reference:$src/configs/_base_/class_mappings" \
    "$LEGACY" -m pytest -q "${legacy_tests[@]}"

# Root conftest.py adds the legacy source tree. Preload native MMDetection3D
# here and use a fresh interpreter for the adapter tests and their workers.
cd "${TMPDIR:-/tmp}"
export PYTHONPATH="$src/adapters:$reference:$upstream"
"$HOST" -c 'import torch, mmdet3d, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -q "${native_root_tests[@]}"
"$HOST" -m pytest -q "$src/adapters/tests"
