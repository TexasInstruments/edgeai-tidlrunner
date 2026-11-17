# Setup for AM62D (TVM toolchain)

AM62D is a device dedicated to audio DL models. Its compile flow differs from the standard [setup](./setup.md): it uses a **TVM wheel** whose bundled `x86_tidl_tools/AM62D` replaces the usual `tools/tidl_tools_package` download, and it offloads to the C7x via the TVM runtime (tvmrt).

Because the TVM wheel (`ti_tvm_am62x`, a TI build of TVM) installs the same `tvm` package as the standard TVM wheel, it would clobber the standard TVM in the main `tidlrunner` venv. Keep the AM62D flow in its own dedicated venv, **`tidlrunner-am62d`**, standalone from any standard `tidlrunner` setup.

For the audio models this device runs (and how to run their pipelines), see [audio_models_and_datasets.md](./audio_models_and_datasets.md).

Toolchain versions:

| Component              | Version                                      | Where it lives                                                                           |
| ---------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| TVM wheel (x86, cp310) | `ti_tvm_am62x-3.0.0` (12.2 public release)   | `tidlrunner-am62d` venv                                                                  |
| TIDL tools (x86)       | bundled in the wheel, `cpu` and `gpu` builds | `<venv>/lib/python3.10/site-packages/tvm/3rdparty/x86_tidl_tools/AM62D/{cpu,gpu}`        |
| C7x CGT                | `6.2.1.LTS`                                  | `tools/tidl_tools_package/bin/ti-cgt-c7000_6.2.1.LTS`                                    |
| ARM GCC                | `15.2.rel1`                                  | `tools/tidl_tools_package/bin/arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu` |

## 1. Create and activate the dedicated venv

```bash
pyenv virtualenv 3.10 tidlrunner-am62d
pyenv activate tidlrunner-am62d
```

## 2. Run the AM62D setup script

With the venv active, one script installs the ARM GCC 15.2 and C7x CGT 6.2.1.LTS cross-toolchains (into `tools/tidl_tools_package/bin/`, shared with the standard flow and skipped if already present), the TVM wheel, `tidlrunner[pc,audio]` + `tools` + `onnxruntime`, and `tidl_onnx_model_optimizer`. By default it installs the public 12.2 x86 (cp310) wheel from software-dl ([`ti_tvm_am62x-3.0.0-cp310-cp310-linux_x86_64.whl`](https://software-dl.ti.com/mctools/esd/tvm/c7x/am62d/12_2/ti_tvm_am62x-3.0.0-cp310-cp310-linux_x86_64.whl)):

```bash
./devices/setup_am62d.sh
```

To use a local copy or a different wheel (for example a newer RC), point `AM62D_TVM_WHEEL` at it (URL or path):

```bash
AM62D_TVM_WHEEL=/path/to/ti_tvm_am62x-<ver>-cp310-cp310-linux_x86_64.whl ./devices/setup_am62d.sh
```

C7x CGT 6.2.1.LTS is a public release, so the script downloads it from dr-download ([installer](https://dr-download.ti.com/software-development/ide-configuration-compiler-or-debugger/MD-707zYe3Rik/6.2.1.LTS/ti_cgt_c7000_6.2.1.LTS_linux-x64_installer.bin)) if it is not already under `tools/tidl_tools_package/bin/`. (For internal CGT drops that are not on dr-download, stage the `ti_cgt_c7000_<ver>_linux-x64_installer.bin` under that same directory before running the script and it will run the unattended installer from there.)

Notes:

- Re-running the script on an existing venv is the supported upgrade path: it uninstalls any previous `tvm` / `ti_tvm_am62x` distribution before installing the wheel.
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
CFG=data/configs/samples/models/audio/audio_classification/urbansound8k/yamnet_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

A successful compile leaves both `deploy_lib.so.pc` (host emulation) and `deploy_lib.so.evm` (AArch64) in `artifacts/`, plus `model_info.json` (per-layer offload decisions). `artifacts/tempDir/relay_graph.partitioned.txt` shows the split: functions named `@tvmgen_default_tidl_main_*` are TIDL subgraphs, and ops left in `@main` fall back to C7x codegen.

### GPU TIDL tools (faster host emulation)

The TVM wheel bundles two builds of the x86 TIDL tools: `cpu` (default) and `gpu` (CUDA). The GPU build speeds up calibration during compile and host-emulation inference. Select it when sourcing the env:

```bash
AM62D_TIDL_TOOLS=gpu source devices/am62d_env.sh
```

- Needs an NVIDIA GPU and driver (`libcuda.so.1`). The CUDA runtime is linked statically, so no CUDA toolkit install is required. `am62d_env.sh` warns if the driver is missing.
- `TIDL_TOOLS_PATH` and `LD_LIBRARY_PATH` both point at the selected build. Compile and infer with the same build. To switch builds, open a new shell: re-sourcing prepends the new path but leaves the old one in `LD_LIBRARY_PATH`.
- The EVM artifacts (`deploy_lib.so.evm`) are produced either way; the choice only affects the x86 host side.

## 4. Running on the AM62D EVM target

On the EVM itself (`/opt/edgeai-tidlrunner`, NFS-mapped from the host), setup is:

```bash
./devices/setup_runner_evm_am62d.sh
```

(The repo-root `setup_runner_evm.sh` is the generic/other-board script — e.g. AM62A —
and is unaffected by anything here; use it instead if you're setting up an EVM other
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

### Run inference on the EVM

The setup script activates the venv only inside its own process. In every new EVM shell (SSH login, new tmux pane), activate it before running `tidlrunner-cli`. Otherwise `tidlrunner-cli` is not found:

```bash
source ~/venv/tidlrunner/bin/activate    # or $TIDLRUNNER_EVM_VENV/bin/activate if you overrode the path
cd /opt/edgeai-tidlrunner
CFG=data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gcrn_fixed_4sec_config.yaml
tidlrunner-cli infer --config_path "$CFG" --target_device AM62D --num_frames 3
```

`devices/am62d_env.sh` is for the x86 host (compile and host emulation) and is not needed on the EVM. The compiled `artifacts/` (with `deploy_lib.so.evm`) must already be on the EVM, which holds when `/opt/edgeai-tidlrunner` is NFS-mapped from the host.

Inference uses the SDK image's TVM runtime and C7x firmware as shipped; no TVM wheel or firmware update is needed on the EVM.
