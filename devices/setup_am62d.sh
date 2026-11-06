#!/usr/bin/env bash
#
# One-shot AM62D setup — standalone, no other setup script needed. Run it
# AFTER activating the dedicated venv:
#
#   pyenv virtualenv 3.10 tidlrunner-am62d   # once
#   pyenv activate tidlrunner-am62d
#   ./devices/setup_am62d.sh
#   source devices/am62d_env.sh              # per shell, see that file
#
# It installs both cross-toolchains this flow needs into
# tools/tidl_tools_package/bin/ — ARM GCC 15.2 and C7x CGT 6.2.1.LTS, each
# skipped if already present — the x86 TVM wheel (force-reinstall so it wins
# over any resolved tvm), tidlrunner[pc,audio] + tools + onnxruntime, and
# tidl_onnx_model_optimizer (which this flow needs but the standard
# tidlrunner-tools-download — bypassed here — normally provides). It does NOT
# create the venv or source am62d_env.sh: those are prereq / per-shell runtime
# env, kept separate by design.
#
# Full setup: tidlrunner/docs/setup_am62d.md.

set -e

# ---------------------------------------------------------------------------
# TVM + TIDL version pins — update these together on an RC bump.
# Checklist: tidlrunner/docs/am62d_rc_migration.md.
# ---------------------------------------------------------------------------
# AM62D TVM wheel (x86, cp310): URL or local path. 12.2 RC wheels
# (ti_tvm_am62x-*) are not published on software-dl yet, so there is no
# default — set AM62D_TVM_WHEEL to the wheel you were given.
AM62D_TVM_WHEEL="${AM62D_TVM_WHEEL:-}"
# C7x CGT version the wheel's C7x codegen needs. The wheel's
# tvm/ti_example/setup_deps.sh pins CGT_VERSION, 
# Keep in sync with am62d_env.sh.
_CGT_VER="${C7X_CGT_VERSION:-6.2.1.LTS}"

# Ref for tidl_onnx_model_optimizer — match the TVM wheel's bundled tools version.
TIDL_OPT_REF="${TIDL_OPT_REF:-11_02_16_00}"

if [ -z "$AM62D_TVM_WHEEL" ]; then
    echo "Error: AM62D_TVM_WHEEL is not set. Point it at the AM62D x86 TVM wheel (URL or path):"
    echo "       AM62D_TVM_WHEEL=/path/to/ti_tvm_am62x-<ver>-cp310-cp310-linux_x86_64.whl ./devices/setup_am62d.sh"
    exit 1
fi

# Repo root, resolved from this script's location (works from any cwd).
_REPO_ROOT="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Guard 1: a venv must be active — installing into system Python (or the standard
# tidlrunner venv) would clobber its TVM with the git build.
if python -c "import sys; sys.exit(0 if sys.prefix == sys.base_prefix else 1)"; then
    echo "Error: no virtualenv active. Create and activate the dedicated venv first:"
    echo "       pyenv virtualenv 3.10 tidlrunner-am62d && pyenv activate tidlrunner-am62d"
    exit 1
fi
_VENV_NAME="${PYENV_VERSION:-$(basename "${VIRTUAL_ENV:-}")}"
if [ -n "$_VENV_NAME" ] && [[ "$_VENV_NAME" != *am62d* ]]; then
    echo "WARNING: active venv '$_VENV_NAME' does not look like the AM62D venv;"
    echo "         expected something containing 'am62d' (e.g. tidlrunner-am62d)."
fi

_TOOLS_BIN="$_REPO_ROOT/tools/tidl_tools_package/bin"
mkdir -p "$_TOOLS_BIN"

# ARM GCC 15.2 cross-toolchain — am62d_env.sh points ARM64_GCC_PATH here.
_GCC_NAME="arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu"
ARM_GCC_15_2_URL="${ARM_GCC_15_2_URL:-https://developer.arm.com/-/media/Files/downloads/gnu/15.2.rel1/binrel/${_GCC_NAME}.tar.xz}"
if [ -d "$_TOOLS_BIN/$_GCC_NAME" ]; then
    echo "INFO: ARM GCC 15.2 already present, skipping download."
else
    echo "INFO: downloading ARM GCC 15.2 cross-toolchain..."
    curl -L --fail -o "$_TOOLS_BIN/$_GCC_NAME.tar.xz" "$ARM_GCC_15_2_URL"
    echo "INFO: extracting into $_TOOLS_BIN ..."
    tar -xf "$_TOOLS_BIN/$_GCC_NAME.tar.xz" -C "$_TOOLS_BIN"
    rm -f "$_TOOLS_BIN/$_GCC_NAME.tar.xz"
fi

# C7x CGT compiler — CGT7X_ROOT in am62d_env.sh. The public URL on dr-download
# only exposes released CGT versions; internal RC drops are not downloadable,
# so stage the installer binary under $_TOOLS_BIN first and this script runs
# it. Released CGT versions (6.2.1.LTS and earlier) download from dr-download
# as usual.
_CGT_NAME="ti-cgt-c7000_${_CGT_VER}"
_CGT_FILE="ti_cgt_c7000_${_CGT_VER}_linux-x64_installer.bin"
C7X_CGT_URL="${C7X_CGT_URL:-https://dr-download.ti.com/software-development/ide-configuration-compiler-or-debugger/MD-707zYe3Rik/${_CGT_VER}/${_CGT_FILE}}"
if [ -d "$_TOOLS_BIN/$_CGT_NAME" ]; then
    echo "INFO: C7x CGT $_CGT_VER already present, skipping install."
else
    if [ ! -f "$_TOOLS_BIN/$_CGT_FILE" ]; then
        echo "INFO: no pre-staged installer at $_TOOLS_BIN/$_CGT_FILE — trying $C7X_CGT_URL ..."
        if ! curl -L --fail -o "$_TOOLS_BIN/$_CGT_FILE" "$C7X_CGT_URL"; then
            rm -f "$_TOOLS_BIN/$_CGT_FILE"
            echo "Error: C7x CGT $_CGT_VER is not downloadable (likely an internal RC drop)."
            echo "       Stage the installer at $_TOOLS_BIN/$_CGT_FILE and re-run."
            exit 1
        fi
    else
        echo "INFO: using pre-staged installer $_TOOLS_BIN/$_CGT_FILE"
    fi
    echo "INFO: running the unattended installer into $_TOOLS_BIN ..."
    chmod +x "$_TOOLS_BIN/$_CGT_FILE"
    "$_TOOLS_BIN/$_CGT_FILE" --mode unattended --prefix "$_TOOLS_BIN"
    # The installer picks its own dirname — fail loudly if it isn't what am62d_env.sh expects.
    [ -d "$_TOOLS_BIN/$_CGT_NAME" ] || {
        echo "Error: installer did not produce $_TOOLS_BIN/$_CGT_NAME"; exit 1; }
fi

# The wheel's distribution name changed across RCs (12.1: `tvm`, 12.2:
# `ti_tvm_am62x`) but every variant installs the same `tvm/` package dir, so
# remove any previous one first — otherwise their files mix in site-packages.
for _dist in tvm ti_tvm_am62x; do
    if pip show "$_dist" >/dev/null 2>&1; then
        echo "INFO: uninstalling previous TVM distribution '$_dist'..."
        pip uninstall -y "$_dist"
    fi
done

echo "INFO: installing x86 TVM wheel (force-reinstall)..."
echo "INFO:   $AM62D_TVM_WHEEL"
pip install --force-reinstall --upgrade "$AM62D_TVM_WHEEL"

echo "INFO: installing tidlrunner[pc,audio] + tools + onnxruntime..."
# Plain onnxruntime (CPU): tvmrt_wrapper.py's _get_{input,output}_details use it
# only to read onnx model I/O shapes via CPUExecutionProvider, not for TIDL
# inference — no need for the TI-modified onnxruntime-tidl the standard flow uses.
pip install -e "$_REPO_ROOT/tidlrunner[pc,audio]" onnxruntime
pip install -e "$_REPO_ROOT/tools"

echo "INFO: installing tidl_onnx_model_optimizer (git, ref $TIDL_OPT_REF)..."
pip install "tidl_onnx_model_optimizer@git+https://github.com/TexasInstruments/edgeai-tidl-tools.git@${TIDL_OPT_REF}#subdirectory=model-tools/tidl-onnx-model-optimizer"

echo "INFO: completed AM62D setup."
echo "INFO: next, per shell:  source devices/am62d_env.sh"
