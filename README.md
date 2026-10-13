# edgeai-tidlrunner

An easy-to-use command-line tool for "Bring Your Own Edge AI Models" (BYOM), for working with TI Deep Learning (TIDL) on TI MPU processors for Edge AI.


## Notice
* More details about TIDL and other tools are explained in [Edge AI developer landing page for MPUs](https://github.com/TexasInstruments/edgeai/tree/main/edgeai-mpu) and [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools). We highly recommend reading both.


## Introduction

This repository contains the following package:
* [tidlrunner](tidlrunner): Tool for model compilation, inference, benchmarking, and inspection/analysis.

## Documentation for tidlrunner

### Setup quick selector

Use these scripts depending on where and how you run:
- PC CPU setup: `./setup_runner_pc.sh`
- PC GPU setup: `./setup_runner_pc_gpu.sh`
- EVM setup: `./setup_runner_evm.sh`
- Optional dataset extras: `./setup_runner_extra_pc.sh`

### Setup and versioning

Before running setup, read [setup.md](./tidlrunner/docs/setup.md). Pay particular attention to the [Branching and versioning strategy](./tidlrunner/docs/setup.md#branching-and-versioning-strategy) and [Version compatibility](./tidlrunner/docs/setup.md#version-compatibility-important-information) subsections. Each git branch is tied to a specific tidl-tools version, and model artifacts compiled with a tidl-tools version that differs from the one on the EVM/device will not run. This is the easiest place to trip up.

### Getting started

Please go through the documentation of [tidlrunner](tidlrunner) to get started with this repository.

The core documentation for TIDL software is available in the [edgeai-tidl-tools repository](https://github.com/TexasInstruments/edgeai-tidl-tools). Please refer there for detailed guidance on model compilation and inference arguments, supported operators, versioning, debugging tips, and more.

Frequently asked questions and their solutions are in the [tidlrunner FAQ](./tidlrunner/docs/faq.md) or in the [edgeai-tidl-tools FAQ](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/faq.md).

## What is new?
* 2026-07-29: The r11.2.16 branch is being released, with the tidl_tools version updated to 11_02_16_00. Models compiled with it may need a [firmware update](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/scripts/setup/README.md) to work in SDK 11.2, as described in [SDK Version Compatibility](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/sdk_version_compatibility_table.md). Configs for models in edgeai-modelzoo have been added in [modelzoo configs](./data/configs/modelzoo/).
* 2026-04-04: [Model Inspector](./tidlrunner/edgeai_tidlrunner/modelinspector/README.md) is an interactive HTML visualization tool for analyzing ONNX models compiled with TIDL. Model Inspector provides comprehensive insights into model structure, performance, accuracy, and hardware acceleration. A `modelinspector.html` file is generated when you invoke compile, infer or inspect commands in tidlrunner.
