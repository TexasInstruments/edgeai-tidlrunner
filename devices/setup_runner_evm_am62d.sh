#!/usr/bin/env bash
#
# AM62D EVM (on-target) setup — audio-only (TVM-RT + TIDL, no vision models).
# Run this ON THE AM62D EVM itself (e.g. via `bash agent_ws/evm-run.sh
# "./devices/setup_runner_evm_am62d.sh"`), from the repo root.
#
# Unlike the generic setup_runner_evm.sh (pip install -e tidlrunner[evm], other
# boards like AM62A), this installs the package with --no-deps, then
# `pip install -r devices/requirements_evm_am62d.txt` — the packages the AM62D
# on-device inference path actually imports: numpy, pyyaml, tqdm, colorama,
# wurlitzer, librosa, soundfile, scipy.
#
# --no-deps is required, not just tidier: tidlrunner's base `dependencies` (in
# tidlrunner/pyproject.toml) unconditionally pin numpy<2 and pull in
# onnx/opencv-python-headless/pycocotools/tflite/etc, none of which AM62D
# needs (audio-only, TVM-RT + TIDL, no vision models, no onnxruntime
# execution), and none of which have cp314/aarch64 wheels, so resolving them
# here would build slowly from source again — as it did before this script
# existed. A pyproject.toml extra can't avoid this either: extras only ever
# *add* to base dependencies, they can't remove from it. Those pins stay
# untouched in pyproject.toml for AM62A and PC, which still need them.
#
# It also installs into a --system-site-packages venv so it inherits the
# Yocto image's pre-installed numpy/scipy/cv2/tvm/onnxruntime-tidl/tidlruntime
# instead of pip trying to reinstall them (which previously forced a slow
# from-source numpy build — no cp314 wheel exists for numpy 1.x, and Python on
# this board is 3.14).
#

# Full background: tidlrunner/docs/setup_am62d.md, section "Running on the
# AM62D EVM target".

set -e

# Repo root, resolved from this script's location (works from any cwd).
_REPO_ROOT="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VENV_DIR="${TIDLRUNNER_EVM_VENV:-$HOME/venv/tidlrunner}"
if [ ! -d "$VENV_DIR" ]; then
    echo "INFO: creating --system-site-packages venv at $VENV_DIR ..."
    python3 -m venv --system-site-packages "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

echo "INFO: installing tidlrunner (editable, --no-deps) ..."
pip3 install -e "$_REPO_ROOT/tidlrunner" --no-deps --verbose

echo "INFO: installing AM62D on-device runtime deps ..."
pip3 install --verbose -r "$_REPO_ROOT/devices/requirements_evm_am62d.txt"

# Report which TVM runtime Python will load, so a stale system TVM is easy to spot.
python3 -c "import tvm; from tvm._ffi import libinfo; print('INFO: tvm package :', tvm.__file__); print('INFO: libtvm used :', libinfo.find_lib_path()[0])"

echo "INFO: completed AM62D EVM setup."
