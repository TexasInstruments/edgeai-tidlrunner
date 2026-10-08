# Introduction

Welcome to the **edgeai-tidlrunner** repository! This guide will help you quickly get up and running with model compilation and inference using TIDL (Texas Instruments Deep Learning) tools.

## What is edgeai-tidlrunner?

edgeai-tidlrunner is a comprehensive toolkit that provides easy-to-use interfaces for compiling AI models to run on TI processors with the C7 NPU accelerator. It supports various operations including model compilation, inference, evaluation, and performance analysis.

This package provides a wrapper over the core [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) to make model compilation, inference, and accuracy and performance benchmarking easy to use.

This package provides all the resources to enable compilation, inference and benchmark of models. This will be installed as **edgeai_tidlrunner** Python package and **tidlrunner-cli** command-line interface.
* TIDL model compilation is done on a PC (Ubuntu Linux typically).
* The inference can be verified on PC host emulation (for checking the correctness of output).
* Finally, the artifacts can be mounted on or copied to an EVM/device, and the actual inference can be done on the EVM/device.

<hr>

# Setup and preparation instructions

## Setup

[Setup instructions](docs/setup.md)

## Preparation: download datasets to run the examples in this repository
Model compilation can be run using random data if the intention is just to measure latency/FPS. However, to actually check the correctness of output / accuracy, actual data is required.

To run example models in this repository with actual data, download example datasets:
```
./examples/example_download_datasets.sh
```

<hr>
<hr>

# Usage documentation

## User guide

This section has details on getting started, usage instructions (including direct command-line usage and config-file-based usage) and examples.

See the [user guide](docs/user_guide.md).

## Quick start with benchmark scripts

### Vision models in Model Zoo
Easy-to-use benchmark script wrappers are in [../scripts](../scripts/) to try out and benchmark example configs in this repository. Use these wrapper scripts for preset-based runs using the [configs for models in the modelzoo](../data/configs/modelzoo/).

The benchmark wrappers under `scripts/run_benchmark_*.sh` are thin entry points that call internal helpers (`scripts/_run_benchmark_pc.sh` and `scripts/_run_benchmark_evm.sh`) with preset arguments.

### Audio models and datasets
Audio inference pipelines are available for sound classification (VGGish11, YAMNet on UrbanSound8K) and speech enhancement (GTCRN, GCRN on VoiceBank-DEMAND-16k).

See the [Audio Models and Datasets](audio_models_and_datasets.md) guide.

## Model Inspector

An interactive HTML visualization tool for analyzing ONNX models compiled with TIDL. Model Inspector provides comprehensive insights into model structure, performance, accuracy, and hardware acceleration. A `modelinspector.html` file is generated when you invoke compile, infer, or inspect commands in tidlrunner.

See [Model Inspector](./edgeai_tidlrunner/modelinspector/README.md).

<hr>
<hr>
