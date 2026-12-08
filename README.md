# edgeai-tidlrunner

An easy-to-use command-line tool for "Bring Your Own Edge AI Models" (BYOM), for working with TI Deep Learning (TIDL) on TI MPU processors for Edge AI. It wraps [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) to make model compilation, inference, benchmarking and inspection easy.

## Notice
* More details about TIDL and other tools are explained in [Edge AI developer landing page for MPUs](https://github.com/TexasInstruments/edgeai/tree/main/edgeai-mpu) and [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools). We highly recommend reading both.
* The core documentation for TIDL software (compilation and inference arguments, supported operators, debugging tips) is in the [edgeai-tidl-tools repository](https://github.com/TexasInstruments/edgeai-tidl-tools).

## What is new?
See the [CHANGELOG](./CHANGELOG.md) for release notes and recent changes.

## Workflow
* Model compilation is done on a PC (typically Ubuntu Linux).
* Inference can be verified on PC host emulation to check the correctness of the output.
* The compiled artifacts are then copied to an EVM/device, where the actual inference is run.

## Setup

Pick the script that matches where and how you run:
- PC CPU setup: `./setup_runner_pc.sh`
- PC GPU setup: `./setup_runner_pc_gpu.sh`
- EVM setup: `./setup_runner_evm.sh`
- Optional dataset extras: `./setup_runner_extra_pc.sh`

**Read [setup.md](./tidlrunner/docs/setup.md) before running setup.** Pay particular attention to the [Branching and versioning strategy](./tidlrunner/docs/setup.md#branching-and-versioning-strategy) and [Version compatibility](./tidlrunner/docs/setup.md#version-compatibility-important-information) sections. Each git branch is tied to a specific tidl-tools version, and model artifacts compiled with a tidl-tools version that differs from the one on the EVM/device will not run. This is the easiest place to trip up.

To run the examples with real data (needed to check accuracy; random data is enough for latency/FPS), download the example datasets with `./examples/example_download_datasets.sh`.

## Repository layout

| Folder | Contents |
|---|---|
| [tidlrunner](./tidlrunner) | Python package with `tidlrunner-cli` and `tidlrunner-gui` interfaces and its documentation. See its [README](./tidlrunner/README.md). |
| [scripts](./scripts) | Benchmark wrapper scripts (`run_benchmark_*.sh`) for preset-based runs of the model zoo configs. |
| [data/configs](./data/configs) | Config files: [modelzoo](./data/configs/modelzoo/) and [samples](./data/configs/samples/). |
| [examples](./examples) | Example scripts, including dataset download. |
| [tools](./tools) | Supporting tools installed with the PC setup. |
| [devices](./devices) | Device-specific setup, such as AM62D. |

## Documentation

All documentation is in [tidlrunner/docs](./tidlrunner/docs)

### Common documentation

| Topic | Document |
|---|---|
| Setup, branching and version compatibility | [Setup](./tidlrunner/docs/setup.md) |
| Getting started, command-line and config-file usage | [User guide](./tidlrunner/docs/user_guide.md) |
| Running on an EVM/device | [Running on EVM](./tidlrunner/docs/running_on_evm.md) |
| Commandline options | [Options](./tidlrunner/docs/options.md) |
| Model analysis | [Model Inspector](./tidlrunner/edgeai_tidlrunner/modelinspector/README.md) |
| Dataset formats | [Generic datasets](./tidlrunner/docs/generic_datasets.md) |
| Internals and settings | [Deep dive](./tidlrunner/docs/deep_dive.md) |
| Frequently asked questions | [tidlrunner FAQ](./tidlrunner/docs/faq.md), [edgeai-tidl-tools FAQ](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/faq.md) |

### Devices and tasks that need specific setup

| Topic | Document |
|---|---|
| AM62D setup | [AM62D setup](./tidlrunner/docs/setup_am62d.md) |
| Audio models (sound classification, speech enhancement) | [Audio models and datasets](./tidlrunner/docs/audio_models_and_datasets.md) |
