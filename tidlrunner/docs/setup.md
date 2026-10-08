# Setup

Model compilation is done on an x86 PC (Ubuntu Linux recommended). Scripts starting with setup_runner_pc are used to prepare and install dependencies on PC. Scripts starting with setup_runner_evm are for installing dependencies on EVM/device.

## Python environment

We recommend creating a new Python environment with tidlrunner in the Python environment name (tidlrunner or my-tidlrunner or similar) to avoid confusion with other environments.

We also recommend using Python 3.10 as of now, as the tidl-tools used for model compilation on PC are compatible with that version of Python.

For simplicity, these instructions assume that you are using the pyenv Python environment manager on Linux OS with the bash shell. Any Python environment manager could be used, such as venv or conda, but we have tested these scripts with the pyenv Python environment manager. If you would like to use pyenv, please find the instructions here: https://github.com/pyenv/pyenv

Once pyenv is installed and your .bashrc is configured to use it, make sure Python 3.10 is installed.

```
pyenv install 3.10
```

Create a virtual environment and activate it:

```
pyenv virtualenv 3.10 tidlrunner
pyenv activate tidlrunner
```

> **AM62D (audio):** the AM62D device uses a separate TVM toolchain and a dedicated venv — see [setup_am62d.md](./setup_am62d.md).

## Setup script selection

Use the table below to choose the setup script based on target and use-case:

| Target | Use-case                                             | Script                       |
| ------ | ---------------------------------------------------- | ---------------------------- |
| PC     | CPU-based setup (default)                            | `./setup_runner_pc.sh`       |
| PC     | GPU-based setup (faster compile, extra dependencies) | `./setup_runner_pc_gpu.sh`   |
| PC     | Optional dataset/package extras                      | `./setup_runner_extra_pc.sh` |
| EVM    | EVM-side setup                                       | `./setup_runner_evm.sh`      |

## Setup on PC

```
./setup_runner_pc.sh
```

This will download the tidl_tools in the [tools](../../tools) folder as part of the tidl_tools_package. The actual device-specific tools will be held in the corresponding [bin directory](../../tools/tidl_tools_package/bin/).

### Setup on PC with GPU-based tidl-tools (faster to run, but has more dependencies)

Running with a CUDA GPU has additional dependencies. The details are in the file [setup_runner_pc_gpu.sh](../../setup_runner_pc_gpu.sh).

Example:

```
./setup_runner_pc_gpu.sh
```

This script installs the CUDA-based tidl-tools and nvidia-hpc-sdk. It is up to the user to make sure the system has a CUDA-compatible GPU with appropriate NVIDIA graphics drivers.


### Branching and versioning strategy
- Each git branch of this repository uses a specific tidl-tools version by default.
- For example, the branch r11.2 uses the first released tidl-tools version in the 11_02 series, specifically 11_02_04_00.
- When support for subsequent minor versions is added in this repository, the git branch for that will have the minor version as well. For example, the r11.2.16 branch corresponds to the 11_02_16_00 version of tidl-tools.
- Similarly, r11.2.17 corresponds to the 11_02_17_00 version of tidl-tools.
- See the releases of [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) to understand more details.


### Version compatibility (important information)
- The version of tidl-tools that is installed will be used for model compilation. tidl-tools have a specific convention for compatibility with the Linux and RTOS SDK versions.
- The version of tidl-tools used for compiling and generating model artifacts has to match the version on the EVM/device. Model artifacts compiled with another version of tidl-tools than what is installed in the SDK will not run on the device.
- If the tidl-tools version used in this package does not match the tidl-tools version that is installed by default in the SDK, then an upgrade of firmware and libraries will be required on the SoC.
- For more details, see [SDK Version Compatibility](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/sdk_version_compatibility_table.md).
- Also note that artifacts are specific to the target device and will not run on a different device.

### Changing the tidl-tools version
The environment variable **TIDL_TOOLS_VERSION**, defined in [setup_runner_pc.sh](../setup_runner_pc.sh), determines the version of tidl_tools that is downloaded and installed by [setup_runner_pc.sh](../setup_runner_pc.sh) or [setup_runner_pc_gpu.sh](../setup_runner_pc_gpu.sh). Change the value of this variable (if needed) and run setup to download and install a different version of tidl_tools.

The version of tidl-tools can be changed during setup in setup_runner_pc.sh - open this file and change the line that specifies TIDL_TOOLS_VERSION at the top of the file. It may also be specified from the command line. For example:

```
TIDL_TOOLS_VERSION="11.2.16" ./setup_runner_pc.sh
TIDL_TOOLS_VERSION="11.2" ./setup_runner_pc.sh
TIDL_TOOLS_VERSION="11.1" ./setup_runner_pc.sh
```

Or, for GPU-based tidl-tools:

```
TIDL_TOOLS_VERSION="11.2.16" ./setup_runner_pc_gpu.sh
```

**Note**: This kind of tidl-tools version change may not always work across all versions of tidl-tools. The best practice would be to use the specific git branch corresponding to the tidl-tools that needs to be used - as described in `branching and versioning strategy` above.

#### Environment variables (for information only)
* tidl-tools require TIDL_TOOLS_PATH and LD_LIBRARY_PATH to be set to the appropriate folder. For example: `tools/tidl_tools_package/bin/<target_device>/tidl_tools`.
* This is automatically taken care of when you run **tidlrunner-cli**. More details can be seen in [`restart_with_proper_environment` in rtwrapper](../edgeai_tidlrunner/rtwrapper/set_env.py). See how it is used in [cli.py](../edgeai_tidlrunner/cli.py).


## Setup on EVM

This package can also be used on the SoC/EVM. Run this on the EVM to set it up:

```
./setup_runner_evm.sh
```

More details are in the document that describes [running on EVM](./running_on_evm.md).
