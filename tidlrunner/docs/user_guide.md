# Getting Started

`tidlrunner-cli` is the primary command-line interface. It is generally assumed that the `tidlrunner-cli` tool will be run from the root of this repository (but it is not an explicit requirement). Outputs of the tool will be placed into [work_dirs](../../work_dirs) by default.

Note: Alternatively, you can choose to run this script with Python, providing arguments: [tidlrunner/edgeai_tidlrunner/cli.py](../edgeai_tidlrunner/cli.py). This is the interface to be used for debugging using VS Code or any other Python IDE.

There are two primary ways to use this tool: config-file-based usage and command-line-based usage.

## Interfaces in edgeai_tidlrunner package

### edgeai_tidlrunner.runner
* **edgeai_tidlrunner.runner** (high-level interface) - the runner has additional pipeline functionality, such as data loaders and preprocessing, required to run the entire pipeline correctly. This is a high-level interface that hides most of the details and provides Pythonic and command-line APIs. The command-line interface is invoked via the command **tidlrunner-cli** (installed as part of the setup), which can **accept config files**. This is the **recommended interface**.

### Config files
These config files are examples that can be used with **tidlrunner-cli**.
- Basic example config files in [data/configs/samples](../../data/configs/samples).
- The config files in [data/configs/modelhub](../../data/configs/modelhub) use models in [edgeai-modelhub](https://github.com/TexasInstruments/edgeai-tensorlab/blob/main/edgeai-modelhub). These are the latest/state-of-the-art models curated from the public domain.
- The config files in [data/configs/modelzoo](../../data/configs/modelzoo) use models in [edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-tensorlab/blob/main/edgeai-modelzoo). These are legacy and TI-trained, embedded-friendly models.

The focus in this repository is a simple user interface and support for compiling users' models and datasets. These examples will provide an understanding of how to **Bring Your Own Models (BYOM)** to be compiled/benchmarked with this package.

### edgeai_tidlrunner.rtwrapper
* **edgeai_tidlrunner.rtwrapper** (advanced interface) - rtwrapper is a thin wrapper over the core OSRT and TIDL-RT runtimes. It is provided for ease of use and to make the usage of the various runtimes consistent. This is an advanced wrapper that does not impose many restrictions on usage, and the full flexibility and functionality of the underlying runtimes are available to the user.

## Usage instructions: config-file-based usage

For more control and reproducible workflows, you can use configuration files. This approach allows you to specify all parameters including datasets, preprocessing options, target devices, and much more.

The config file based approach provides:
- Full control over all compilation parameters
- Ability to specify custom datasets for calibration
- Reproducible configurations
- Support for complex preprocessing pipelines

##### tidlrunner-cli config file interface

tidlrunner-cli can also accept a config file as input. The syntax is:

```
tidlrunner-cli <command> --config_path <configfile> --target_device <SOC> [override-options...]
```

The config file can be an aggregate config file listing multiple config files as in [this example](../../data/configs/samples/models/configs.yaml) or it can be individual config files provided [in this directory](../../data/configs/samples/models/vision/).


##### Example: running a single config file
* Config file can be provided with the required arguments, instead of providing them on the command line. The fields that can be used in the config file are described in the section on command-line arguments.
```
tidlrunner-cli compile --config_path ./data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml --target_device AM62A
```

To run inference:
```
tidlrunner-cli infer --config_path ./data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml --target_device AM62A
```

##### Automatic mixed-precision compilation

Use the existing compile command with `--mixed_precision_mode 1` to automatically select 16-bit activation tensors and compile an 8-bit ONNX model:

```bash
tidlrunner-cli compile --mixed_precision_mode 1 --config_path /path/to/model_config.yaml --target_device AM62A
```

`--config_path` accepts the same individual or aggregate model config as normal compilation, including edgeai-modelhub configs. Alternatively, add the flag to the existing model config's `session` section:

```yaml
session:
  mixed_precision_mode: true
  runtime_options:
    tensor_bits: 8
```

Keep the other model, dataset, and preprocessing settings unchanged. Automatic selection runs **after model surgery and before compilation**, using `mixed_precision_utils.tensors_16bit()`. It selects floating-point activation tensor names downstream of the last weighted layers, excluding graph outputs; it does not convert the model to FP16 or select parameter precision. ONNX input, `tensor_bits: 8`, and TIDL offload are required.

The selected names are appended to **`advanced_options:output_feature_16bit_names_list`**, removing duplicates. Existing explicit lists and `output_feature_16bit_names_search` retain their normal precedence, including any `runtime_options_dict` override; automatic names are appended afterward. An empty automatic selection retains the existing list. The effective list is saved in the generated `config.yaml` and `param.yaml`, without changing the input config. Inference uses the compiled artifacts without repeating selection.

Normal compilation is unchanged when the flag is unset (default `0`, or overridden with `--mixed_precision_mode 0`). Incremental behavior is also unchanged: compilation runs by default, but explicitly setting `--incremental True` can skip an existing build without applying a new selection. Use a separate `--run_label` if you want to keep baseline and mixed-precision builds side by side.

##### Example: running an aggregate config file
* Using an aggregate config file that lists other config files under the configs field.
* When an aggregate config file is provided, multiple models will run in parallel, and the log for each model will go into a model-specific log file (it will not be displayed on screen).
```
tidlrunner-cli compile --config_path ./data/configs/samples/models/configs.yaml --target_device AM62A
```

To run inference:
```
tidlrunner-cli infer --config_path ./data/configs/samples/models/configs.yaml --target_device AM62A
```

##### Example: running all the models in the edgeai-modelzoo
* It is possible to compile the models in [edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-modelzoo) using a simple command.
* Clone edgeai-modelzoo in the parent folder of this repository.
* Then run using the config_path argument.
* Important note: edgeai-modelzoo has a large number of models, but for now only ImageNet and COCO models are supported. Support for more datasets can be added in [pipelines/common_/compile_base.py](../edgeai_tidlrunner/runner/common/pipelines/common_/compile_base.py) in the `_upgrade_kwargs()` method.

```
tidlrunner-cli compile --config_path ../edgeai-modelzoo/models/configs.yaml --target_device AM62A
```

To run inference:
```
tidlrunner-cli infer --config_path ../edgeai-modelzoo/models/configs.yaml --target_device AM62A
```


## Usage instructions: command-line usage (without a config file)

##### tidlrunner-cli command-line interface

tidlrunner-cli is the interface script to run model compilation and inference via the command line. The syntax is:

```
tidlrunner-cli <command> --target_device <SOC> [options...]
```

###### Example: compile a model with random inputs
Compile is one of the most basic commands and needs only the model path. The given model will be compiled with TIDL using random inputs for fixed-point calibration (i.e. quantization). It can be used to quickly check whether a model works in TIDL or not.

The simplest way to get started is by providing only the model path. This approach uses random inputs for calibration, making it suitable for quick testing and evaluation.

```
tidlrunner-cli compile --model_path=./data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv.onnx --target_device AM62A
```

The compiled artifacts will be placed under [../work_dirs/](../work_dirs/) in a folder with the model name.

*Note: Direct command-line usage is useful for quickly checking whether compilation works. It is not our recommended method for actual compilation and inference, because it is easy to miss required arguments (in which case random inputs may be used for quantization calibration and the outputs may not be usable). For this reason, the config-file-based interface described above is our recommended method.*

###### Example: compile a model with actual input data
There are several options that can be specified to configure the run.

This is the example for an image classification model:
```
tidlrunner-cli compile --model_path=./data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv.onnx --target_device AM62A --data_name image_classification_dataloader --data_path=./data/datasets/imagenetv2c/val --preprocess_name image_preprocess
```

This is the example for an object detection model:
```
tidlrunner-cli compile --model_path=./data/configs/samples/models/vision/detection/coco/edgeai-mmdet/ssd_mobilenetv2_lite_512x512_20201214_model.onnx --target_device AM62A --data_name coco_detection_dataloader --data_path=./data/datasets/coco --preprocess_name image_preprocess --meta_arch_type 3 --meta_arch_file_path=./data/configs/samples/models/vision/detection/coco/edgeai-mmdet/ssd_mobilenetv2_lite_512x512_20201214_model.prototxt
```
* Note the additional arguments for 'meta_arch'. These are important for accelerating SSD and object detection heads. See the relevant [edgeai-tidl-tools document](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/od_meta_arch.md) for more information.

This is the example for a semantic segmentation model:
```
tidlrunner-cli compile --model_path=./data/configs/samples/models/vision/segmentation/cocoseg21/edgeai-tv/deeplabv3plus_mobilenetv2_edgeailite_512x512_20210405.onnx --target_device AM62A --data_name coco_segmentation_dataloader --data_path=./data/datasets/coco --preprocess_name image_preprocess
```
* Note: If the model simplification with onnxslim fails on a model, it can be disabled with `--simplify_mode None`.

##### Additional examples
See the command-line examples in [examples/example_runner_pc.sh](../../examples/example_runner_pc.sh) and [examples/example_runner_evm.sh](../../examples/example_runner_evm.sh).


## Quick start with benchmark scripts

Easy-to-use benchmark script wrappers are in [scripts](../../scripts/) to try out and benchmark example configs in this repository. Use these wrapper scripts for preset-based runs using the [configs for models in the modelzoo](../../data/configs/modelzoo/).

The benchmark wrappers under `scripts/run_benchmark_*.sh` are thin entry points that call internal helpers (`scripts/_run_benchmark_pc.sh` and `scripts/_run_benchmark_evm.sh`) with preset arguments.


## Command-line and config file options

Supported commands and the options that can be used with them are listed.

See [options and their description](./options.md).


## Getting Help

Use the help commands below to understand the options supported by each command.

For basic help, use:
```bash
tidlrunner-cli --help
```

Detailed help is available for each command - for example:
```
tidlrunner-cli <command> --help
```

This will show all the available options for each specific command.

For example:
```
tidlrunner-cli compile --help
```
```
tidlrunner-cli infer --help
```


## Device-specific details and running on the EVM

#### Running inference or evaluation on the EVM
To run the compiled model artifacts on EVM, follow these instructions: [running_on_evm](./running_on_evm.md).


#### Compiling models for a specific device
It is important to use the correct target device while compiling the model. By default, this tool assumes AM62A, but that may not be the device/EVM that you have.

The devices supported by TIDL are listed on the page [Supported Devices & SDKs](https://github.com/TexasInstruments/edgeai/blob/main/edgeai-mpu/readme_sdk.md).

All those devices are supported by this tool. A specific device can be specified using the `--target_device` option. For example:

```bash
tidlrunner-cli compile --config_path data/configs/samples/models/vision/classification/imagenet1k/torchvision/mobilenet_v2_tv_config.yaml --target_device TDA4VH
```

If you need more details, please refer to [this script that downloads tidl_tools](../../tools/tidl_tools_package/download.py).


## Advanced Documentation (for experts)

[Generic datasets](./generic_datasets.md): More details on some of the generic dataset formats supported.

[Deep dive](./deep_dive.md) documentation for internal details.


## Help and support
#### FAQ
For other types of help, check the [FAQ](./faq.md) and the other docs within this repo.

#### Reporting Issues
For bugs or issues, open an issue on this repository or create a support ticket on TI's [e2e forums](https://e2e.ti.com/support/processors-group/processors/f/processors-forum).
