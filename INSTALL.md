# Installation

RDR follows the Python 3.8 environment and build order used by
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit). The checked-in
`environment.yml` records the research environment; it is a reference rather
than a promise of portability across all CUDA and GPU combinations.

## 1. Create The Environment

```bash
conda create -n rdr python=3.8
conda activate rdr

python -m pip install ninja yacs cython scipy h5py matplotlib tqdm \
  opencv-python overrides shapely ipdb numpy==1.23.5
python -m pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 \
  torchaudio==0.7.2 -f https://download.pytorch.org/whl/torch_stable.html
```

Install matching builds if the machine uses a different CUDA toolkit. Keep
PyTorch, torchvision, MMCV, and the compiler ABI mutually compatible.

## 2. Install External Dependencies

This repository does not vendor Apex or COCO API. Obtain them independently
from their upstream repositories or from the dependency archives referenced by
SGG-ToolKit, then install them into the active environment:

```bash
# COCO API
cd /path/to/cocoapi/PythonAPI
python setup.py build_ext install

# NVIDIA Apex
cd /path/to/apex
python setup.py install
```

Do not install the unrelated `apex` package from PyPI. Verify that both imports
resolve outside any older GL-Net checkout:

```bash
python -c "import apex, pycocotools._mask; print(apex.__file__); print(pycocotools._mask.__file__)"
```

Install the graph dependencies used by the relation head:

```bash
python -m pip install torch-geometric==2.0.4 torch-scatter==2.0.7 \
  torch-sparse==0.6.9
```

## 3. Build RDR

Run the native extension build from the repository root:

```bash
cd /path/to/RDR
python setup.py build develop
```

The clean-source acceptance build used Python 3.8, PyTorch `1.7.1+cu110`,
CUDA toolkit 11.6, GCC/G++ 9, and an RTX 3090. Its native build used:

```bash
export CC=/usr/bin/gcc-9
export CXX=/usr/bin/g++-9
export CUDAHOSTCXX=/usr/bin/g++-9
export TORCH_CUDA_ARCH_LIST=8.6
python setup.py build develop
```

Adjust `TORCH_CUDA_ARCH_LIST` for the target GPU.

## 4. Install Detector Dependencies

```bash
python -m pip install openmim
mim install mmcv-full==1.7.1
mim install mmdet==2.26.0

cd /path/to/RDR/mmrote_RS
python -m pip install -r requirements/build.txt
python -m pip install -v -e .
```

The HBB path uses the repository-compatible MMDetection implementation under
`lib_mmdet/`. Follow the SGG-ToolKit installation notes if the environment's
`mmdet` package must be replaced or placed earlier on `PYTHONPATH`.

## 5. Verify The Checkout

```bash
cd /path/to/RDR
python -m pytest -q tests
python -m compileall -q maskrcnn_benchmark tools configs
bash Scripts/predcls.sh dry_run
bash Scripts/sgcls.sh dry_run
bash Scripts/sgdet.sh dry_run
```

If an editable install resolves to an old checkout, remove stale
`maskrcnn-benchmark.egg-link`, `mmrotate.egg-link`, and matching entries in
`easy-install.pth`, then rebuild from the intended source tree.
