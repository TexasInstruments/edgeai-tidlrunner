# tidlrunner

The Python package of [edgeai-tidlrunner](../README.md). It provides model compilation, inference, evaluation, benchmarking and inspection for TI processors with the C7x NPU accelerator, as a wrapper over [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools).

For setup, usage and the documentation index, see the [repository README](../README.md). For recent changes, see the [CHANGELOG](../CHANGELOG.md). This file only describes the package itself.

## Entry points

Following interfaces are available in this package:
* `tidlrunner-cli`: command-line interface. Accepts command-line arguments or config files. This is the recommended interface. See the [user guide](docs/user_guide.md).
* `tidlrunner-gui`: optional GUI interface.
* Python import: `edgeai_tidlrunner`.

## Package structure

| Folder | Purpose |
|---|---|
| [edgeai_tidlrunner/runner](./edgeai_tidlrunner/runner) | High-level interface: pipelines, data loaders, preprocessing, settings. Language-model pipelines are described in its [lm README](./edgeai_tidlrunner/runner/lm/README.md). |
| [edgeai_tidlrunner/rtwrapper](./edgeai_tidlrunner/rtwrapper) | Low-level wrappers over the inference runtimes, for advanced use. |
| [edgeai_tidlrunner/modelinspector](./edgeai_tidlrunner/modelinspector) | Interactive HTML analysis of compiled models. See its [README](./edgeai_tidlrunner/modelinspector/README.md). |
| [edgeai_tidlrunner/gui_](./edgeai_tidlrunner/gui_) | GUI implementation. |
| [docs](./docs) | Documentation: setup, user guide, FAQ, EVM, AM62D, audio, datasets, internals. |

For how the runner and rtwrapper layers relate and how settings flow through them, see the [deep dive](docs/deep_dive.md).
