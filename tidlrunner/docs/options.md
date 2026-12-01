# Options

## Commandline and configfile options
* These options have a short form that is easy to use on the commandline and an equivalent long form (the *Config Field*) that can be used in a config file.
To understand how short options map to the config fields see the **Config Field** column in the tables below.
* The **Default** column shows the default value for each option.
* For boolean options, recommended values of flags are 0 or 1. (Other values such as True and False are also accepted, but can cause confusion due to the differences in how they are interpreted by argparse and by yaml loading.)
* Details and usage of Model Surgery can be seen in [tidl-onnx-model-optimizer](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/model-tools/tidl-onnx-model-optimizer/README.md#usage)
* See [example config files](../../data/configs/) for a a variety of examples.
* For more details, check [default settings](../edgeai_tidlrunner/runner/common/settings/settings_default.py)


## Commands

### compile

Compile models and generate target-specific artifacts

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `10` | number of frames to process |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `0` | debug level for compile and infer |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--mixed_precision_mode` | `session.mixed_precision_mode` | `0` | enable automatic mixed-precision compilation (1/true): selects 16-bit activation tensors for an 8-bit ONNX model (requires an ONNX model, `tensor_bits: 8`, and `tidl_offload: True`); the selected names are appended to `advanced_options:output_feature_16bit_names_list` after model surgery and before compilation - see [user guide](user_guide.md#automatic-mixed-precision-compilation) |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `False` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |

### evaluate

Evaluate model accuracy against ground truth labels

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `1000` | number of frames to process for accuracy evaluation |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `0` | debug level for compile and infer |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--mixed_precision_mode` | `session.mixed_precision_mode` | `0` | enable automatic mixed-precision compilation (1/true): selects 16-bit activation tensors for an 8-bit ONNX model (requires an ONNX model, `tensor_bits: 8`, and `tidl_offload: True`); the selected names are appended to `advanced_options:output_feature_16bit_names_list` after model surgery and before compilation - see [user guide](user_guide.md#automatic-mixed-precision-compilation) |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `True` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |
| `--display_benchmark` | `common.display_benchmark` | `False` | display benchmark statistics after inference on EVM |
| `--label_path` | `dataloader.label_path` | `` | path to ground truth labels for accuracy evaluation |
| `--postprocess_resize_with_pad` | `postprocess.resize_with_pad` | `False` | resize output with padding to maintain aspect ratio |
| `--postprocess_normalized_detections` | `postprocess.normalized_detections` | `False` | whether detections are normalized coordinates |
| `--postprocess_formatter` | `postprocess.formatter` | `` | format for postprocessing output |
| `--postprocess_shuffle_indices` | `postprocess.shuffle_indices` | `` | indices for shuffling postprocess output |
| `--postprocess_squeeze_axis` | `postprocess.squeeze_axis` | `` | axis to squeeze from output tensor |
| `--postprocess_reshape_list` | `postprocess.reshape_list` | `` | list of reshape operations for output tensors |
| `--postprocess_ignore_index` | `postprocess.ignore_index` | `` | index to ignore during accuracy calculation |
| `--postprocess_logits_bbox_to_bbox_ls` | `postprocess.logits_bbox_to_bbox_ls` | `False` | convert logits bounding box format to bounding box list |
| `--postprocess_keypoint` | `postprocess.keypoint` | `False` | enable keypoint postprocessing |
| `--save_output` | `postprocess.save_output` | `True` | save postprocessed output to files |
| `--save_output_frames` | `postprocess.save_output_frames` | `10` | number of output frames to save |
| `--show_output` | `postprocess.show_output` | `False` | show postprocessed output images on screen (using opencv imshow) |

### extract

Extract model submodules, operators, or layer ranges

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM62A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `extract` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--extract_mode` | `common.extract.mode` | `operators` | extraction mode (submodules, submodule, start2end, operators) |
| `--submodule_name` | `common.extract.submodule_name` | `` | name of specific submodule to extract |
| `--max_depth` | `common.extract.max_depth` | `3` | maximum depth for submodule extraction |
| `--start_names` | `common.extract.start_names` | `` | starting layer names for start2end extraction |
| `--end_names` | `common.extract.end_names` | `` | ending layer names for start2end extraction |

### infer

Run inference using compiled models

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `10` | number of frames to process |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `0` | debug level for compile and infer |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--mixed_precision_mode` | `session.mixed_precision_mode` | `0` | enable automatic mixed-precision compilation (1/true): selects 16-bit activation tensors for an 8-bit ONNX model (requires an ONNX model, `tensor_bits: 8`, and `tidl_offload: True`); the selected names are appended to `advanced_options:output_feature_16bit_names_list` after model surgery and before compilation - see [user guide](user_guide.md#automatic-mixed-precision-compilation) |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `False` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |
| `--display_benchmark` | `common.display_benchmark` | `False` | display benchmark statistics after inference on EVM |
| `--save_output` | `postprocess.save_output` | `True` | save postprocessed output to files |
| `--save_output_frames` | `postprocess.save_output_frames` | `10` | number of output frames to save |
| `--show_output` | `postprocess.show_output` | `False` | show postprocessed output images on screen (using opencv imshow) |

### inspect

Analyze model runtime and layer-level statistics

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `1` | number of frames to process for accuracy evaluation |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `4` | debug level for compile and infer. 4 or 5: per-layer trace comparison (default for inspect), below 4: model output comparison only |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--mixed_precision_mode` | `session.mixed_precision_mode` | `0` | enable automatic mixed-precision compilation (1/true): selects 16-bit activation tensors for an 8-bit ONNX model (requires an ONNX model, `tensor_bits: 8`, and `tidl_offload: True`); the selected names are appended to `advanced_options:output_feature_16bit_names_list` after model surgery and before compilation - see [user guide](user_guide.md#automatic-mixed-precision-compilation) |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `False` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |
| `--display_benchmark` | `common.display_benchmark` | `False` | display benchmark statistics after inference on EVM |
| `--save_output` | `postprocess.save_output` | `True` | save postprocessed output to files |
| `--save_output_frames` | `postprocess.save_output_frames` | `10` | number of output frames to save |
| `--show_output` | `postprocess.show_output` | `False` | show postprocessed output images on screen (using opencv imshow) |
| `--act_data` | `common.act_data` | `True` | extract activation data for model inspector visualization (enabled by default, use --act_data=false to disable) |
| `--no_inspector` | `common.no_inspector` | `False` | skip model inspector JSON/HTML generation and updates entirely, leaving any existing inspector files untouched (disabled by default, use --no_inspector to enable) |

### lmdemo

Run LM Demo with Python Server

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `1000` | number of frames to process for accuracy evaluation |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `0` | debug level for compile and infer |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `True` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |
| `--display_benchmark` | `common.display_benchmark` | `False` | display benchmark statistics after inference on EVM |
| `--label_path` | `dataloader.label_path` | `` | path to ground truth labels for accuracy evaluation |
| `--postprocess_resize_with_pad` | `postprocess.resize_with_pad` | `False` | resize output with padding to maintain aspect ratio |
| `--postprocess_normalized_detections` | `postprocess.normalized_detections` | `False` | whether detections are normalized coordinates |
| `--postprocess_formatter` | `postprocess.formatter` | `` | format for postprocessing output |
| `--postprocess_shuffle_indices` | `postprocess.shuffle_indices` | `` | indices for shuffling postprocess output |
| `--postprocess_squeeze_axis` | `postprocess.squeeze_axis` | `` | axis to squeeze from output tensor |
| `--postprocess_reshape_list` | `postprocess.reshape_list` | `` | list of reshape operations for output tensors |
| `--postprocess_ignore_index` | `postprocess.ignore_index` | `` | index to ignore during accuracy calculation |
| `--postprocess_logits_bbox_to_bbox_ls` | `postprocess.logits_bbox_to_bbox_ls` | `False` | convert logits bounding box format to bounding box list |
| `--postprocess_keypoint` | `postprocess.keypoint` | `False` | enable keypoint postprocessing |
| `--save_output` | `postprocess.save_output` | `True` | save postprocessed output to files |
| `--save_output_frames` | `postprocess.save_output_frames` | `10` | number of output frames to save |
| `--show_output` | `postprocess.show_output` | `False` | show postprocessed output images on screen (using opencv imshow) |

### lmevaluate

Evaluate model accuracy against ground truth labels

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |
| `--task_type` | `common.task_type` | `` | type of AI task (classification, detection, segmentation etc.) |
| `--task_name` | `common.task_name` | `` | specific name of the task (if any) |
| `--num_frames` | `common.num_frames` | `1000` | number of frames to process for accuracy evaluation |
| `--start_frame` | `common.start_frame` | `0` | starting frame index |
| `--input_dataset` | `common.input_dataset` | `` | name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL |
| `--display_step` | `common.display_step` | `0.1` | interval for displaying progress information |
| `--upgrade_config` | `common.upgrade_config` | `True` | upgrade edgeai-benchmark config to work with tidlrunner |
| `--model_selection` | `common.model_selection` | `` | select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not |
| `--model_shortlist` | `common.model_shortlist` | `` | select a subset of models to run - models configs with model_shortlist value <= this specified value will be used |
| `--preset_selection` | `common.preset_selection` | `DEFAULT` | select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED |
| `--config_template` | `common.config_template` | `data/templates/configs/param_template_config.yaml` | param template path |
| `--incremental` | `common.incremental` | `False` | if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step |
| `--clear_run_dir` | `common.clear_run_dir` | `True` | clear_run_dir |
| `--save_tensors` | `common.save_tensors` | `False` | save inputs to the model after preprocessing |
| `--instance_timeout` | `common.instance_timeout` | `` | max time (seconds) to keep an instance alive for parallel runs |
| `--overall_timeout` | `common.overall_timeout` | `` | max time (seconds) to run the entire pipeline for parallel runs |
| `--model_id` | `session.model_id` | `` | unique id of a model - optional |
| `--artifacts_folder` | `session.artifacts_folder` | `` | folder to store compilation artifacts |
| `--runtime_name` | `session.name` | `` | name of the runtime session |
| `--session_type_dict` | `common.session_type_dict` | `` | mapping of model extensions to session names |
| `--dataset_type_dict` | `common.dataset_type_dict` | `{'imagenet': 'imagenetv2c'}` | dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco |
| `--data_name` | `dataloader.name` | `` | name of the input dataset |
| `--data_path` | `dataloader.path` | `` | path to the input data directory |
| `--tidl_offload` | `session.tidl_offload` | `True` | enable TIDL acceleration for inference |
| `--graph_optimization_level` | `session.onnxruntime:graph_optimization_level` | `0` | ONNX Runtime graph optimization level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--debug_level` | `session.runtime_options.debug_level` | `0` | debug level for compile and infer |
| `--deny_list_layer_type` | `session.runtime_options.deny_list:layer_type` | `` | comma separated layer types to exclude from TIDL offload |
| `--deny_list_layer_name` | `session.runtime_options.deny_list:layer_name` | `` | comma separated layer names to exclude from TIDL offload |
| `--deny_list_layer_name_search` | `session.deny_list_layer_name_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--accuracy_level` | `session.runtime_options.accuracy_level` | `1` | calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration |
| `--enable_tfr_optimization` | `session.runtime_options.advanced_options:enable_tfr_optimization` | `0` | transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range |
| `--quantization_scale_type` | `session.runtime_options.advanced_options:quantization_scale_type` | `` | type of quantization scale to use |
| `--calibration_frames` | `session.runtime_options.advanced_options:calibration_frames` | `12` | number of frames for quantization calibration |
| `--calibration_iterations` | `session.runtime_options.advanced_options:calibration_iterations` | `12` | number of calibration iterations |
| `--prequantized_model` | `session.runtime_options.advanced_options:prequantized_model` | `==SUPPRESS==` | whether prequantized model |
| `--quant_params_file_path` | `session.runtime_options.advanced_options:quant_params_proto_path` | `==SUPPRESS==` | path to quantization parameters file |
| `--max_num_subgraph_nodes` | `session.runtime_options.advanced_options:max_num_subgraph_nodes` | `3000` | maximum number of nodes in a subgraph |
| `--add_data_convert_ops` | `session.runtime_options.advanced_options:add_data_convert_ops` | `3` | data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM |
| `--output_feature_16bit_names_list` | `session.runtime_options.advanced_options:output_feature_16bit_names_list` | `==SUPPRESS==` | list of output layers to keep in 16-bit precision |
| `--output_feature_16bit_names_search` | `session.output_feature_16bit_names_search` | `` | a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None |
| `--meta_arch_type` | `session.runtime_options.object_detection:meta_arch_type` | `==SUPPRESS==` | meta architecture type for object detection |
| `--meta_arch_file_path` | `session.runtime_options.object_detection:meta_layers_names_list` | `==SUPPRESS==` | path to meta architecture file |
| `--runtime_options_dict` | `session.runtime_options_dict` | `` | runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}" |
| `--preprocess_name` | `preprocess.name` | `` | name of the preprocessing pipeline |
| `--resize` | `preprocess.resize` | `` | resize dimensions for input images (height width) |
| `--crop` | `preprocess.crop` | `` | crop dimensions for input images (height width) |
| `--data_layout` | `preprocess.data_layout` | `` | data layout format (NCHW, NHWC) |
| `--reverse_channels` | `preprocess.reverse_channels` | `False` | reverse color channel order (RGB to BGR) |
| `--resize_with_pad` | `preprocess.resize_with_pad` | `False` | resize image with padding to maintain aspect ratio |
| `--sample_rate` | `preprocess.sample_rate` | `16000` | audio sample rate in Hz |
| `--audio_duration` | `preprocess.audio_duration` | `` | audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |
| `--postprocess_enable` | `common.postprocess_enable` | `True` | enable postprocessing after inference |
| `--postprocess_name` | `postprocess.name` | `` | name of the postprocessing pipeline |
| `--postprocess_detection_threshold` | `postprocess.detection_threshold` | `0.3` | detection confidence threshold for postprocessing. eg. 0.3 |
| `--postprocess_detection_top_k` | `postprocess.detection_top_k` | `200` | top-k detections to keep in postprocessing. eg. 200 |
| `--postprocess_detection_nms_threshold` | `postprocess.detection_nms_threshold` | `0.45` | NMS IoU threshold for postprocessing. eg. 0.45 |
| `--postprocess_detection_keep_top_k` | `postprocess.detection_keep_top_k` | `200` | number of detections to keep after NMS in postprocessing. eg. 200 |
| `--postprocess_detection_nms_enable` | `postprocess.enable_nms` | `False` | NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable |
| `--display_benchmark` | `common.display_benchmark` | `False` | display benchmark statistics after inference on EVM |
| `--label_path` | `dataloader.label_path` | `` | path to ground truth labels for accuracy evaluation |
| `--postprocess_resize_with_pad` | `postprocess.resize_with_pad` | `False` | resize output with padding to maintain aspect ratio |
| `--postprocess_normalized_detections` | `postprocess.normalized_detections` | `False` | whether detections are normalized coordinates |
| `--postprocess_formatter` | `postprocess.formatter` | `` | format for postprocessing output |
| `--postprocess_shuffle_indices` | `postprocess.shuffle_indices` | `` | indices for shuffling postprocess output |
| `--postprocess_squeeze_axis` | `postprocess.squeeze_axis` | `` | axis to squeeze from output tensor |
| `--postprocess_reshape_list` | `postprocess.reshape_list` | `` | list of reshape operations for output tensors |
| `--postprocess_ignore_index` | `postprocess.ignore_index` | `` | index to ignore during accuracy calculation |
| `--postprocess_logits_bbox_to_bbox_ls` | `postprocess.logits_bbox_to_bbox_ls` | `False` | convert logits bounding box format to bounding box list |
| `--postprocess_keypoint` | `postprocess.keypoint` | `False` | enable keypoint postprocessing |
| `--save_output` | `postprocess.save_output` | `True` | save postprocessed output to files |
| `--save_output_frames` | `postprocess.save_output_frames` | `10` | number of output frames to save |
| `--show_output` | `postprocess.show_output` | `False` | show postprocessed output images on screen (using opencv imshow) |

### package

Package artifacts for deployment

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM68A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `package` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--tensor_bits` | `session.runtime_options.tensor_bits` | `8` | quantization bit-width for tensors (8 or 16) |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--package_path` | `common.package_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | packaged path |
| `--param_template` | `common.param_template` | `data/templates/configs/param_template_package.yaml` | param template path |

### report

Generate compile and performance reports

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `NONE` | target device for report (AM62A, AM69A, etc. None for all devices) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `compile` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--report_mode` | `common.report.mode` | `detailed` | report generation mode (summary or detailed) |
| `--report_path` | `common.report.path` | `./work_dirs/{run_label}/{pipeline_type}` | path where reports will be generated |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--report_perfsim` | `common.report_perfsim` | `True` | include perfsim report |

### surgery

Run model surgery optimizations on the input model

**Optional arguments:**

| Argument | Config Field | Default | Description |
|---|---|---|---|
| `--capture_log` | `common.capture_log` | `adaptive` | capture log mode (True, False, adaptive) |
| `--parallel_processes` | `common.parallel_processes` | `8` | number of parallel processes to use |
| `--parallel_devices` | `common.parallel_devices` | `` | number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed) |
| `--target_machine` | `session.target_machine` | `pc` | target machine for running the inference (pc, evm) |
| `--target_device` | `session.target_device` | `AM62A` | target device for inference (AM62A, AM69A, etc.) |
| `--log_file` | `common.log_file` | `run.log` | None |
| `--pipeline_type` | `common.pipeline_type` | `optimize` | type of pipeline to run |
| `--verbose` | `common.verbose` | `0` | verbosity level |
| `--config_path` | `common.config_path` | `` | path to configuration file |
| `--model_path` | `session.model_path` | `` | input model |
| `--work_path` | `common.work_path` | `./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits` | work path |
| `--run_label` | `common.run_label` | `` | run_label to create run_dir |
| `--run_dir` | `session.run_dir` | `{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}` | run_dir |
| `--downgrade_onnx_ir_version` | `common.downgrade_onnx_ir_version` | `` | downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated). |
| `--input_optimization` | `session.input_optimization` | `False` | merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32 |
| `--input_mean` | `session.input_mean` | `128.0` | mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53 |
| `--input_scale` | `session.input_scale` | `0.015625` | scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429 |
| `--enable_model_surgery` | `model_surgery.enable` | `True` | enable model surgery optimizations |
| `--simplify_mode` | `model_surgery.simplify_mode` | `pre` | enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification |
| `--shape_inference_mode` | `model_surgery.shape_inference_mode` | `all` | enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference |

## Dataloaders

| Name | Task | Required Args | Optional Args | Description |
|---|---|---|---|---|
| ade20k32_segmentation_dataloader | segmentation | path | label_path, split, num_classes |  |
| ade20k_segmentation_dataloader | segmentation | path | label_path, split |  |
| audio_classification_dataloader | audio_classification | path |  |  |
| camera_capture_dataloader | video-capture |  | source, num_frames |  |
| cityscapes_segmentation_dataloader | segmentation | path | label_path |  |
| coco_detection_dataloader | detection | path | label_path |  |
| coco_keypoint_detection_dataloader | keypoint_detection | path | label_path |  |
| coco_segmentation_dataloader | segmentation | path | label_path |  |
| image_classification_dataloader | classification | path | label_path |  |
| image_files_dataloader | classification | path | label_path |  |
| image_list_dataloader | classification | path |  |  |
| image_pix2pix_dataloader | image-to-image | path | label_path |  |
| image_segmentation_dataloader | segmentation | path | label_path |  |
| imagenet_classification_dataloader | classification |  |  |  |
| imagenet_dataloader | classification | path | label_path |  |
| imagenetv2c_classification_dataloader | classification |  |  |  |
| imagenetv2c_dataloader | classification | path | label_path, variant |  |
| modelmaker_classification_dataloader | classification | path, label_path |  |  |
| modelmaker_detection_dataloader | detection | path | label_path |  |
| modelmaker_segmentation_dataloader | segmentation | path, label_path |  |  |
| nyudepthv2_dataloader | depth-estimation | path | label_path, split |  |
| random_dataloader |  |  |  |  |
| robokit_segmentation_dataloader | segmentation | path | label_path |  |
| robokit_visloc_dataloader | visual-localization | path | label_path |  |
| speech_enhancement_dataloader | speech-enhancement | path |  |  |
| video_capture_dataloader | video-capture |  | source, num_frames |  |
| video_file_dataloader | video-capture | video_path | num_frames |  |
| voc_segmentation_dataloader | segmentation | path | label_path |  |
| widerface_detection_dataloader | detection | path | label_path, split |  |
| ycbv_object_6d_pose_dataloader | 6d-pose | path | label_path |  |

