# Changelog

Newest entries first.

* 2026-07-29: The r11.2.16 branch is being released, with the tidl_tools version updated to 11_02_16_00. Models compiled with it may need a [firmware update](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/scripts/setup/README.md) to work in SDK 11.2, as described in [SDK Version Compatibility](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/sdk_version_compatibility_table.md). Configs for models in edgeai-modelzoo have been added in [modelzoo configs](./data/configs/modelzoo/).
* 2026-04-04: [Model Inspector](./tidlrunner/edgeai_tidlrunner/modelinspector/README.md) is an interactive HTML visualization tool for analyzing ONNX models compiled with TIDL. A `modelinspector.html` file is generated when you invoke compile, infer or inspect commands.
