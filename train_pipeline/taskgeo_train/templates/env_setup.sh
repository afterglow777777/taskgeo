#!/bin/bash
# Python packages for the training workspace. numpy and scipy match the PGI run; torch must run on the RTX 5090.
set -e
PY=${PY:-python}
$PY --version
$PY -m pip install -q "numpy==1.26.4" "scipy==1.13.1" scikit-image trimesh tqdm matplotlib pillow pyyaml pandas scikit-learn requests
cat > /tmp/gpu_check.py <<'EOF'
import torch
a = torch.ones(64, 64).cuda()
assert float((a @ a).sum()) == 64 ** 3
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory >> 30, 'GB')
EOF
$PY /tmp/gpu_check.py || {
  echo "torch cannot use this GPU; installing the CUDA 12.8 build"
  $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128
  $PY /tmp/gpu_check.py
}
$PY -c "import numpy, scipy, skimage, trimesh; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'skimage', skimage.__version__, 'trimesh', trimesh.__version__)"
# Added by taskgeo_train: gpu_field.py imports warp when the GPU field switch is present.
$PY -m pip install -q warp-lang
$PY -c "import warp as wp; wp.init(); print('warp', wp.__version__, 'cuda devices', wp.get_cuda_device_count())"
