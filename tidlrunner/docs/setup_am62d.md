# Setup for AM62D (TVM toolchain)

AM62D is a device dedicated to audio DL models. Its compile flow differs from the standard [setup](./setup.md): it uses a **TVM wheel** whose bundled `x86_tidl_tools/AM62D` replaces the usual `tools/tidl_tools_package` download, and it offloads to the C7x via the TVM runtime (tvmrt).

Because the TVM wheel is `tvm==0.18.0` (a special git build) it would clobber the standard TVM in the main `tidlrunner` venv. Keep the AM62D flow in its own dedicated venv, **`tidlrunner-am62d`**, standalone from any standard `tidlrunner` setup.

For the audio models this device runs (and how to run their pipelines), see [audio_models_and_datasets.md](./audio_models_and_datasets.md).

Current toolchain (TVM + TIDL 12.2 RC):

| Component              | Version                                      | Where it lives                                                                           |
| ---------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| TVM wheel (x86, cp310) | `ti_tvm_am62x-3.0.4`                         | `tidlrunner-am62d` venv                                                                  |
| TIDL tools (x86)       | bundled in the wheel, `cpu` and `gpu` builds | `<venv>/lib/python3.10/site-packages/tvm/3rdparty/x86_tidl_tools/AM62D/{cpu,gpu}`        |
| C7x CGT                | `6.2.0.LTS`                                  | `tools/tidl_tools_package/bin/ti-cgt-c7000_6.2.0.LTS`                                    |
| ARM GCC                | `15.2.rel1`                                  | `tools/tidl_tools_package/bin/arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu` |

To move to a newer RC, follow [am62d_rc_migration.md](./am62d_rc_migration.md).

## 1. Create and activate the dedicated venv

```bash
pyenv virtualenv 3.10 tidlrunner-am62d
pyenv activate tidlrunner-am62d
```

## 2. Run the AM62D setup script

With the venv active, one script installs the ARM GCC 15.2 and C7x CGT 6.2.0.LTS cross-toolchains (into `tools/tidl_tools_package/bin/`, shared with the standard flow and skipped if already present), the RC TVM wheel, `tidlrunner[pc,audio]` + `tools` + `onnxruntime`, and `tidl_onnx_model_optimizer`.

The 12.2 RC wheel is not on a public download server yet, so pass its URL or local path in `AM62D_TVM_WHEEL` (required):

```bash
AM62D_TVM_WHEEL=/path/to/ti_tvm_am62x-3.0.4-cp310-cp310-linux_x86_64.whl ./devices/setup_am62d.sh
```

Notes:

- The wheel's distribution name changed from `tvm` (12.1 RC) to `ti_tvm_am62x` (12.2 RC). Both install the same `tvm/` package directory, so the script uninstalls either one before installing the new wheel. Re-running the script on an existing venv is the supported upgrade path.
- The wheel pulls in `numpy` 2.x, then `tidlrunner[pc,audio]` pins it back to `numpy<2`. The pip resolver warning printed between the two steps is expected; the final venv has `numpy` 1.26.

- `tidl_onnx_model_optimizer` is installed here because `surgery.py` imports it unconditionally for `.onnx` models, and this flow bypasses the standard `tidlrunner-tools-download` that normally provides it.
- Plain `onnxruntime` (CPU) is installed because `tvmrt_wrapper.py` imports it to read onnx model I/O shapes via `CPUExecutionProvider`; it is not declared as a dependency anywhere else in this flow. This is not the TI-modified `onnxruntime-tidl` the standard flow uses — that is only needed for TIDL-accelerated inference, which this code path does not do.
- **Build prereqs.** The script does not run `apt install`. Wheels cover everything on Python 3.10 x86_64, but if a source build fails: `sudo apt-get install -y cmake libffi-dev libjpeg-dev zlib1g-dev protobuf-compiler`.

## 3. Set the env (once per shell) and run

```bash
source devices/am62d_env.sh
```

`am62d_env.sh` **must be sourced, not executed** — `LD_LIBRARY_PATH` has to be live before Python starts, because TVM `dlopen`s `libvx_tidl_rt.so`. It exports `TIDL_TOOLS_PATH` (the wheel-bundled AM62D tools), `LD_LIBRARY_PATH`, `ARM64_GCC_PATH`, `CGT7X_ROOT`, and `SOC=am62d`, then prints an `INFO:` block confirming each.

Always pass `--target_device AM62D`; the CLI default is AM62A.

```bash
CFG=data/configs/samples/models/audio/audio_classification/urbansound8k/yamnet_tvmrt_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

A successful compile leaves both `deploy_lib.so.pc` (host emulation) and `deploy_lib.so.evm` (AArch64) in `artifacts/`, plus `model_info.json` (per-layer offload decisions, new in 12.2). `artifacts/tempDir/relay_graph.partitioned.txt` shows the split: functions named `@tvmgen_default_tidl_main_*` are TIDL subgraphs, and ops left in `@main` fall back to C7x codegen.

### GPU TIDL tools (faster host emulation)

The 12.2 RC wheel bundles two builds of the x86 TIDL tools: `cpu` (default) and `gpu` (CUDA). The GPU build speeds up calibration during compile and host-emulation inference. Select it when sourcing the env:

```bash
AM62D_TIDL_TOOLS=gpu source devices/am62d_env.sh
```

- Needs an NVIDIA GPU and driver (`libcuda.so.1`). The CUDA runtime is linked statically, so no CUDA toolkit install is required. `am62d_env.sh` warns if the driver is missing.
- `TIDL_TOOLS_PATH` and `LD_LIBRARY_PATH` both point at the selected build. Compile and infer with the same build. To switch builds, open a new shell: re-sourcing prepends the new path but leaves the old one in `LD_LIBRARY_PATH`.
- The EVM artifacts (`deploy_lib.so.evm`) are produced either way; the choice only affects the x86 host side.

Measured on a laptop RTX 2070 Max-Q (12.2 RC, 50 UrbanSound8K samples for evaluate):

| Model    | Step     | `cpu`              | `gpu`              |
| -------- | -------- | ------------------ | ------------------ |
| VGGish11 | compile  | 322 s              | 66 s               |
| VGGish11 | evaluate | 73 s (84.0% top-1) | 15 s (84.0% top-1) |
| YAMNet   | compile  | 69 s               | 49 s               |
| YAMNet   | evaluate | 19 s (58.0% top-1) | 14 s (56.0% top-1) |

The YAMNet gap is one sample out of 50. Treat `cpu` as the reference for accuracy numbers until the two builds have been compared on the full test fold.

## 4. Running on the AM62D EVM target

On the EVM itself (`/opt/edgeai-tidlrunner`, NFS-mapped from the host), setup is:

```bash
# install the TVM runtime from the same RC as the x86 compile wheel (recommended)
AM62D_TVM_WHEEL_EVM=/path/to/ti_tvm_am62x-3.0.4-cp314-cp314-linux_aarch64.whl ./devices/setup_runner_evm_am62d.sh

# or keep the SDK image's system TVM
./devices/setup_runner_evm_am62d.sh
```

With `AM62D_TVM_WHEEL_EVM` set, the script uninstalls any `tvm` / `ti_tvm_am62x` already in the venv and installs the wheel with `--no-deps`. Either way it ends by printing `INFO: libtvm used : ...`. If that path is `/usr/lib/libtvm.so`, inference uses the SDK image's TVM, which only works if the image comes from the same RC as the x86 wheel.

### Run inference on the EVM

The setup script activates the venv only inside its own process. In every new EVM shell (SSH login, new tmux pane), activate it before running `tidlrunner-cli`. Otherwise `tidlrunner-cli` is not found, or `python3` loads the SDK image's TVM instead of the venv's wheel:

```bash
source ~/venv/tidlrunner/bin/activate    # or $TIDLRUNNER_EVM_VENV/bin/activate if you overrode the path
cd /opt/edgeai-tidlrunner
CFG=data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gcrn_fixed_4sec_tvmrt_config.yaml
tidlrunner-cli infer --config_path "$CFG" --target_device AM62D --num_frames 3
```

`devices/am62d_env.sh` is for the x86 host (compile and host emulation) and is not needed on the EVM. The compiled `artifacts/` (with `deploy_lib.so.evm`) must already be on the EVM, which holds when `/opt/edgeai-tidlrunner` is NFS-mapped from the host.

### Matching runtime and firmware

EVM inference needs three pieces from the **same** TVM + TIDL RC:

| Piece                                              | Comes from                                                                                       |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `deploy_lib.so.evm` (embeds the C7x deploy module) | The x86 wheel used to compile                                                                    |
| `libtvm.so` on the board                           | The aarch64 wheel in the venv (`AM62D_TVM_WHEEL_EVM`), else the SDK image's `/usr/lib/libtvm.so` |
| C7x firmware (`/lib/firmware/am62d-c71_0-fw`)      | Built from the wheel's `tvm/src/runtime/ti_dsp` sources, else whatever the SDK image ships       |

A mismatch usually shows up when the model is loaded onto the DSP, not at connect time:

```
TVM AM62D: ping status=0 version=0x20100 ...
TVM AM62D: loading deploy_mod (6046456 bytes) with 1 input name(s)
c7x: DYN_LOAD_MEM failed: status=-9
TVMError: TVM AM62D: c7x_client_dyn_load_mem failed: -9
```

`-9` is `C7X_STATUS_ERR_LOAD`: the firmware could not load the deploy module (for example a symbol the module needs is not exported by the firmware) or the module's init failed. For example, 12.2 deploy modules import `appReadBinFromFile` and `appWriteBinToFile`, which 12.1 firmware does not export.

Check on the EVM (venv activated, see above):

```bash
# which TVM runtime Python loads (expect the venv's wheel, not /usr/lib)
python3 -c "import tvm; print(tvm.__file__); from tvm._ffi import libinfo; print(libinfo.find_lib_path())"
pip list 2>/dev/null | grep -i -E "^(tvm|ti.tvm)"

# which firmware booted
readlink -f /lib/firmware/am62d-c71_0-fw
dmesg | grep -i "Booting fw image" | tail -1

# after a failed run: the DSP-side reason for -9
cat /sys/kernel/debug/remoteproc/remoteproc0/trace0 | grep -E "DLOAD|COMPUTE|resolve" | tail -20
```

`Could not resolve symbol X` in `trace0` means the firmware is older than the module; `tvm_main_create failed` means the module loaded but its init failed.

Deploy firmware built from the same RC wheel (the build needs the C7x CGT, the MCU+ SDK and SysConfig; see the wheel's `tvm/src/runtime/ti_dsp/README.md`):

```bash
cp <path>/c7x_compute.out /lib/firmware/c7x_compute.out
echo stop  > /sys/class/remoteproc/remoteproc0/state
ln -sf /lib/firmware/c7x_compute.out /lib/firmware/am62d-c71_0-fw
echo start > /sys/class/remoteproc/remoteproc0/state
sleep 2; cat /sys/class/remoteproc/remoteproc0/state            # expect: running
cat /sys/kernel/debug/remoteproc/remoteproc0/trace0 | head      # expect: "C7x Compute Service v..." banner
```

(The repo-root `setup_runner_evm.sh` is the generic/other-board script — e.g. AM62A —
and is unaffected by anything below; use it instead if you're setting up an EVM other
than AM62D.)

`devices/setup_runner_evm_am62d.sh` creates (if missing) a venv at
`$HOME/venv/tidlrunner` with `python3 -m venv --system-site-packages`, activates it,
then:

```bash
pip3 install -e ./tidlrunner --no-deps
pip3 install -r devices/requirements_evm_am62d.txt
```

The `--system-site-packages` flag matters: the AM62D Yocto image already ships a
matched `numpy`/`scipy`/`cv2`/`tvm`/`onnxruntime-tidl`/`tidlruntime` stack in system
Python (3.14) for TVM-RT + TIDL inference, and the venv inherits it instead of pip
re-installing it.

**Why use `--no-deps` and a separate requirements file instead of a normal
`pip install .[some-extra]`?** AM62D only runs audio models (TVM-RT + TIDL, no vision
models, no onnxruntime execution — `onnxruntime` is only opened lazily to read `.onnx`
I/O shapes, via the pre-installed `onnxruntime-tidl`). The on-device path only actually
imports `numpy`, `pyyaml`, `tqdm`, `colorama`, `wurlitzer`, `librosa`, `soundfile`,
`scipy` — listed in `devices/requirements_evm_am62d.txt`. But `tidlrunner`'s shared base
`dependencies` (in `tidlrunner/pyproject.toml`) unconditionally pin `numpy<2` and pull
in `onnx`/`opencv-python-headless`/`pycocotools`/`tflite`/etc. (needed by other
boards/PC, not by AM62D), and pyproject.toml extras only ever _add_ to that base — they
can't remove from it, so no extra can avoid resolving those pins. `numpy<2` in
particular fights the pre-installed numpy 2.4.3 (whose matching `cv2` build is 4.13.0,
built for numpy 2.x) — pip tries to downgrade to numpy 1.26.4 to satisfy the pin, but no
`cp314` wheel exists for any numpy 1.x release (Python 3.14 postdates the 1.x line), so
it falls back to compiling from source, which is what made setup so slow. `--no-deps`
skips resolving the base list entirely; the plain requirements file then installs just
the small unconstrained list AM62D actually needs, with no dependency on
`tidlrunner/pyproject.toml`'s structure. Those pins stay fully untouched in
`pyproject.toml` — the older **AM62A** board (whose system `cv2` needs `numpy<2`) and
PC installs still get them via the generic `evm`/`pc` extras and the repo-root
`setup_runner_evm.sh`.
