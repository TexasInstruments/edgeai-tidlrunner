# Set up the AM62D TVM + TIDL RC toolchain env for tidlrunner-cli.
#
# SOURCE this file (don't execute it) — the vars must be live in your shell BEFORE
# Python starts, because TVM dlopen's libvx_tidl_rt.so from LD_LIBRARY_PATH.
#
# It exports the vars set_env.py honors when already present (it only fills absent
# ones), so the wheel-bundled x86 TIDL tools are used instead of the
# tools/tidl_tools_package download.
#
# TIDL tools variant: the 12.2+ wheels bundle a CPU and a GPU (CUDA) build under
# x86_tidl_tools/AM62D/{cpu,gpu}. AM62D_TIDL_TOOLS=cpu (default) or gpu picks one;
# the GPU build speeds up calibration and host-emulation inference and needs an
# NVIDIA driver (libcuda.so.1). Older wheels with a flat AM62D/ dir still work.
#
# ARM64_GCC_PATH / CGT7X_ROOT resolve to the toolchains inside this repo's
# tools/tidl_tools_package/bin/ (downloaded by devices/setup_am62d.sh).
# Override by exporting either var before sourcing.
#
# Prereqs: the dedicated venv (tidlrunner-am62d) with the x86 TVM wheel active,
# and tools/tidl_tools_package/bin/ populated (run ./devices/setup_am62d.sh once).
# Full setup: tidlrunner/docs/setup_am62d.md.
# Usage:
#   pyenv activate tidlrunner-am62d
#   source devices/am62d_env.sh              # or: AM62D_TIDL_TOOLS=gpu source devices/am62d_env.sh
#   CFG=data/configs/samples/models/audio/audio_classification/urbansound8k/yamnet_tvmrt_config.yaml
#   tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
#   tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D

# Refuse to run as an executed script — it would set vars in a throwaway subshell.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "Error: source this script, don't execute it:  source ${0##*/}"
    exit 1
fi

# Repo root, resolved from this script's location (works from any cwd).
# CDPATH= so a set CDPATH doesn't make `cd` echo the target (doubling the path).
_REPO_ROOT="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Resolve the installed tvm package dir (works with whichever venv is active).
_TVM_DIR="$(python -c 'import tvm, os; print(os.path.dirname(tvm.__file__))' 2>/dev/null)"
if [ -z "$_TVM_DIR" ]; then
    echo "Error: could not locate the tvm package. Activate the tidlrunner-am62d venv first."
    return 1
fi

# Bundled x86 TIDL tools for AM62D live inside the TVM wheel.
_TIDL_VARIANT="${AM62D_TIDL_TOOLS:-cpu}"
case "$_TIDL_VARIANT" in
    cpu|gpu) ;;
    *) echo "Error: AM62D_TIDL_TOOLS must be 'cpu' or 'gpu' (got '$_TIDL_VARIANT')"; return 1 ;;
esac
_TIDL_BASE="$_TVM_DIR/3rdparty/x86_tidl_tools/AM62D"
if [ -d "$_TIDL_BASE/$_TIDL_VARIANT" ]; then
    export TIDL_TOOLS_PATH="$_TIDL_BASE/$_TIDL_VARIANT"
elif [ -f "$_TIDL_BASE/tidl_model_import_relay.so" ]; then
    # Pre-12.2 wheel: one flat tools dir, no cpu/gpu split.
    echo "WARNING: $_TIDL_BASE has no cpu/gpu split (older wheel); using it as-is."
    export TIDL_TOOLS_PATH="$_TIDL_BASE"
else
    echo "Error: bundled TIDL tools not found at $_TIDL_BASE/$_TIDL_VARIANT"
    echo "       (is the AM62D TVM wheel installed?)"
    return 1
fi
if [ "$_TIDL_VARIANT" = "gpu" ] && ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; then
    echo "WARNING: AM62D_TIDL_TOOLS=gpu but libcuda.so.1 (NVIDIA driver) was not found."
fi

export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}"

# Cross-toolchains from the repo's tidl_tools_package download (setup_runner_pc.sh).
_TOOLS_BIN="$_REPO_ROOT/tools/tidl_tools_package/bin"
export ARM64_GCC_PATH="${ARM64_GCC_PATH:-$_TOOLS_BIN/arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu}"
# CGT version must match devices/setup_am62d.sh (_CGT_VER).
export CGT7X_ROOT="${CGT7X_ROOT:-$_TOOLS_BIN/ti-cgt-c7000_6.2.0.LTS}"
if [ ! -d "$ARM64_GCC_PATH" ] || [ ! -d "$CGT7X_ROOT" ]; then
    echo "Error: cross-toolchains not found under $_TOOLS_BIN"
    echo "       Both CGT7X_ROOT and ARM64_GCC_PATH come from ./devices/setup_am62d.sh —"
    echo "       run that setup first, or export ARM64_GCC_PATH/CGT7X_ROOT to existing"
    echo "       installs before sourcing."
    echo "       Full setup: tidlrunner/docs/setup_am62d.md."
    return 1
fi

# SOC identifier read by the TVM wheel's TIDL compile path.
export SOC="${SOC:-am62d}"

unset _TVM_DIR _REPO_ROOT _TOOLS_BIN _TIDL_BASE _TIDL_VARIANT

echo "INFO: TIDL_TOOLS_PATH = $TIDL_TOOLS_PATH"
echo "INFO: ARM64_GCC_PATH  = $ARM64_GCC_PATH"
echo "INFO: CGT7X_ROOT      = $CGT7X_ROOT"
echo "INFO: SOC             = $SOC"
echo "INFO: LD_LIBRARY_PATH = $LD_LIBRARY_PATH"
echo "INFO: AM62D toolchain env is set — run tidlrunner-cli directly in this shell."
