# Isolated UniDet3D runtime

Keep this environment separate from LDMR's MMDetection3D 0.x runtime. Both the
venv and native-extension build directories must physically reside on an
executable filesystem. A workspace symlink to that location is fine. A
`noexec` mount causes PyTorch shared-library mapping and CMake execution to
fail even when the Python interpreter itself starts.

The current installation uses Python 3.9, PyTorch 2.1.2+cu121,
torchvision 0.16.2+cu121, NumPy 1.24.1, SciPy 1.10.1, MMEngine 0.9.0,
MMCV 2.1.0, MMDetection 3.3.0, MMDetection3D 1.4.0, spconv-cu120 2.3.6,
torch-scatter 2.1.2+pt21cu121, plyfile 1.0.2, CMake 3.28.4,
ninja 1.11.1, and pybind11 2.10.4. Install matching PyTorch/torchvision CUDA
wheels from https://download.pytorch.org/whl/cu121, MMCV from
https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html, and
scatter from https://data.pyg.org/whl/torch-2.1.0+cu121.html.

Native source pins:

- UniDet3D: https://github.com/filapro/unidet3d at
  `940a730a09711b0bf266fd972504da29a83b91f6`.
- Segmentator: https://github.com/Karbo123/segmentator at
  `76efe46d03dd27afa78df972b17d07f2c6cfb696`.
  Set its CMake C++ standard to 17 for PyTorch 2.1. Configure Torch's
  `torch.utils.cmake_prefix_path`, the matching Python development include
  directory and shared library, and install prefix from
  `sysconfig.get_path("purelib")`. Its install creates a symlink to the source,
  so keep that source/build directory on an executable filesystem.
- MinkowskiEngine: https://github.com/daizhirui/MinkowskiEngine at
  `ce930eeb403a8e3f99693662ec5ce329a0ab3528` (already includes CUDA 12 Thrust
  include fixes). Build with OpenBLAS, matching Python development headers,
  `CUDA_HOME`, and the target GPU architecture (`8.6` for this host's RTX 3090).

The local compiler is GCC 9.4 with CUDA toolkit 12.6; PyTorch's CUDA version is
12.1. This minor-version mismatch emits a build warning. The supplied
[minkowski_cuda126_gcc9.patch](minkowski_cuda126_gcc9.patch) disables conflicting
NVTX profiling headers and avoids GCC 9's ambiguous unique-to-shared pointer
conversion while retaining the factory's custom GPU deleter. It applies only
to the stated source pin; preserve the original source notices. NVTX motivation:
https://github.com/NVIDIA/MinkowskiEngine/issues/614. This is a local build
compatibility patch, not a claimed upstream release.

After installing, run `python -m pip check`, import every native module, and
run the adapter host tests on CUDA. Installation alone does not validate the
model. Do not put the LDMR repository root on host `PYTHONPATH`; use only its
`adapters` directory and the pinned UniDet3D root. The legacy LDMR interpreter
is still required by `export_memory.py`; `run_sequence.py` keeps these runtimes
separate automatically.


## Build the host environment

The following Bash commands target Linux x86_64 and a CUDA-capable RTX 3090. Install Python 3.9 with its matching development headers and library, GCC/G++ 9, Git, OpenBLAS development headers, and a CUDA development toolkit. The example uses the CUDA 12.6 / GCC 9 patch for this host. Select the toolkit location and compute capability for your own hardware. Start in the root of this repository. Keep the legacy environment in its own directory.

```bash
export SRC="$PWD"
export HOST_ENV="$HOME/.venvs/ldmr-host"
export BUILD="$HOME/ldmr-host-sources"
export UNIDET3D_ROOT="$BUILD/unidet3d"
export CUDA_HOME=/usr/local/cuda-12.6
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4
export CC=gcc-9 CXX=g++-9
mkdir -p "$BUILD"
python3.9 -m venv "$HOST_ENV"
source "$HOST_ENV/bin/activate"
export PATH="$HOST_ENV/bin:$CUDA_HOME/bin:$PATH"
PY_INCLUDE=${PY_INCLUDE:-$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')}
PY_LIBRARY=${PY_LIBRARY:-$(python -c 'import os,sysconfig as s; print(os.path.join(s.get_config_var("LIBDIR"),s.get_config_var("LDLIBRARY")))')}
export CPATH="$PY_INCLUDE:$(dirname "$PY_INCLUDE")${CPATH:+:$CPATH}"
python -m pip install 'pip==25.3' 'setuptools==69.5.1' 'wheel==0.48.0'
constraints="$SRC/adapters/environment/host-tested-freeze.txt"
python -m pip install -c "$constraints" --only-binary=mmcv,torch-scatter \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    --find-links https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html \
    --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html \
    'torch==2.1.2+cu121' 'torchvision==0.16.2+cu121' 'mmcv==2.1.0' \
    'torch-scatter==2.1.2+pt21cu121' mmengine mmdet mmdet3d spconv-cu120 \
    plyfile scipy cmake ninja pybind11 pytest tensorboard
git clone https://github.com/filapro/unidet3d.git "$UNIDET3D_ROOT"
git -C "$UNIDET3D_ROOT" checkout --detach 940a730a09711b0bf266fd972504da29a83b91f6
git clone https://github.com/daizhirui/MinkowskiEngine.git "$BUILD/MinkowskiEngine"
git -C "$BUILD/MinkowskiEngine" checkout --detach ce930eeb403a8e3f99693662ec5ce329a0ab3528
git -C "$BUILD/MinkowskiEngine" apply "$SRC/adapters/environment/minkowski_cuda126_gcc9.patch"
(cd "$BUILD/MinkowskiEngine" && python setup.py bdist_wheel --blas=openblas --force_cuda)
python -m pip install "$BUILD"/MinkowskiEngine/dist/MinkowskiEngine-0.5.4-*.whl
git clone https://github.com/Karbo123/segmentator.git "$BUILD/segmentator"
git -C "$BUILD/segmentator" checkout --detach 76efe46d03dd27afa78df972b17d07f2c6cfb696
sed -i 's/CMAKE_CXX_STANDARD 14/CMAKE_CXX_STANDARD 17/' "$BUILD/segmentator/csrc/CMakeLists.txt"
cmake -S "$BUILD/segmentator/csrc" -B "$BUILD/segmentator/csrc/build" \
    -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
    -DPYTHON_INCLUDE_DIR="$PY_INCLUDE" -DPYTHON_LIBRARY="$PY_LIBRARY" \
    -DCMAKE_INSTALL_PREFIX="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cmake --build "$BUILD/segmentator/csrc/build" --parallel 4
cmake --install "$BUILD/segmentator/csrc/build"
```

If Python development files are outside the standard locations, set `PY_INCLUDE` and `PY_LIBRARY` before running the commands. The Ubuntu validation host used extracted Python 3.9.5 headers and `libpython3.9.a`.

Verify from outside the repository so Python resolves the installed modern `mmdet3d`. The two test files below exercise GPU forward, backward, inference and the object-replay loss:

```bash
cd "$BUILD"
export PYTHONPATH="$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$UNIDET3D_ROOT"
python -m pip check
python -c 'import torch,mmcv.ops,mmdet3d,MinkowskiEngine,spconv.pytorch,torch_scatter,segmentator,unidet3d; assert torch.cuda.is_available(); print(mmdet3d.__file__, torch.cuda.get_device_name())'
python "$SRC/adapters/tools/run_sequence.py" --help
OMP_NUM_THREADS=1 python -m pytest -q \
    "$SRC/adapters/tests/test_host_runtime.py::test_host_forward_backward_and_predict" \
    "$SRC/adapters/tests/test_reference_object_pipeline.py"
```

## Moving the code to another researcher workspace

Set `UNIDET3D_ROOT` to the pinned upstream checkout when running either test
suite; it need not be a sibling of the maintained repository. The legacy suite
uses the maintained root on `PYTHONPATH`. The host suite uses only `adapters`
and the upstream checkout, as shown in the [handoff](../../docs/researcher_handoff.md).
Keep both Python environments separate after moving the sources.

[Tested constraints](host-tested-freeze.txt) record package versions and the historical native wheel digests. Record the wheels produced on your hardware. A fresh Python 3.9.5 environment on the Ubuntu RTX 3090 host resolved and installed 142 dependency wheels from a local cache. Their SHA-256 digests matched the public distributions. Segmentator and the patched MinkowskiEngine were rebuilt from the source pins above. Dependency checks passed. The four GPU tests above passed in 11.43 seconds. A separate evaluation of a ScanNet35 S5 object-replay stage-2 checkpoint reproduced the saved evaluation JSON on two real scenes and 14 seen classes. This verifies installation on the tested hardware and toolchain. Other platforms and full-dataset accuracy require separate validation.

### Running the host regression suite

Run host tests from outside the legacy repository so its vendored `mmdet3d`
directory does not shadow the modern installed framework. Keep `TMPDIR` on an executable filesystem because some subprocess tests create executable wrappers. Use absolute paths:

```bash
cd /tmp
UNIDET3D_ROOT=/absolute/path/to/UniDet3D \
PYTHONPATH=/absolute/path/to/repo/adapters:/absolute/path/to/UniDet3D \
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 \
/path/to/host/bin/python -m pytest -q /absolute/path/to/repo/adapters/tests
```

A collection error importing legacy `mmdet3d/__init__.py` indicates path
contamination; keep the host and legacy dependency environments separate.
