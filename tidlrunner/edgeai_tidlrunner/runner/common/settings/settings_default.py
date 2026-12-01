# Copyright (c) 2018-2025, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import enum
import copy
import os
import sys
import warnings
import argparse

from edgeai_tidlrunner.rtwrapper.options import enumerations
from . import constants
from .constants import presets
from ...common import utils
from ...common.bases import settings_base
from .settings_help import register_help
from ...common.bases.settings_base import RUNTIME_SETTINGS_DEFAULT, SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT


##########################################################################
SETTINGS_DEFAULT['commands.surgery'] = SETTINGS_DEFAULT['common.basic'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'surgery', 'help': 'run surgery command'},
    'config_path':                      {'dest': 'common.config_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', '_gui':True, 'help': 'path to configuration file'},
    'model_path':                       {'dest': 'session.model_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', '_gui':True, 'help': 'input model'},
    'work_path':                {'dest': 'common.work_path', 'default':'./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits', 'type':str, 'metavar':'value', '_gui':True, 'help':'work path'},
    'run_label':                {'dest': 'common.run_label', 'default': '', 'type': str, 'metavar': 'value', 'help': 'run_label to create run_dir'},
    'run_dir':                      {'dest': 'session.run_dir', 'default':'{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}', 'type':str, 'metavar':'value', '_gui':True, 'help':'run_dir'},
    'pipeline_type':                    {'dest': 'common.pipeline_type', 'default': 'optimize', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'},
    'downgrade_onnx_ir_version':        {'dest': 'common.downgrade_onnx_ir_version', 'default': None, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'downgrade ir_version, if the onnx model has higher value (temporary workaround until tidl-onnx-model-optimizer is updated).'},
    'input_optimization':               {'dest': 'session.input_optimization', 'default': False, 'type': utils.str_to_bool, 'metavar': 'value', '_gui':True, 'help': 'merge in input_mean and input_scale into the model if possible, so that model input can be in uint8 and not float32'},
    'input_mean':                       {'dest': 'session.input_mean', 'default': 128.0, 'type': float, 'nargs': '*', 'metavar': 'value', '_gui':True, 'help': 'mean values for input normalization (RGB channels) - depends on the model. eg: 123.675, 116.28, 103.53'},
    'input_scale':                      {'dest': 'session.input_scale', 'default': 1/64.0, 'type': float, 'nargs': '*', 'metavar': 'value', '_gui':True, 'help': 'scale values for input normalization (RGB channels) - depends on the model. eg: 0.017125, 0.017507, 0.017429'},
    'enable_model_surgery':             {'dest': 'model_surgery.enable', 'default': True, 'type': utils.str_to_bool, 'metavar': 'value', '_gui':True, 'help': 'enable model surgery optimizations'},
    'simplify_mode':                   {'dest': 'model_surgery.simplify_mode', 'default': 'pre', 'type': utils.str_or_none_or_bool, 'metavar': 'value', '_gui':True, 'help': 'enable model simplification optimizations. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable simplification'},
    'shape_inference_mode':            {'dest': 'model_surgery.shape_inference_mode', 'default': 'all', 'type': utils.str_or_none_or_bool, 'metavar': 'value', '_gui':True, 'help': 'enable shape inference during surgery optimization. supported values: pre, post, all, None. pre: before surgery, post: after surgery, all: both pre and post, None: disable shape inference'},
}

register_help(
    section='command',
    name='surgery',
    description='Run model surgery optimizations on the input model'
)(SETTINGS_DEFAULT['commands.surgery'])


COPY_SETTINGS_DEFAULT['commands.surgery'] = COPY_SETTINGS_DEFAULT['common.basic'] | {
}


##########################################################################
# compile can be followed by infer, analyze or accuracy
# compile is used to indicate a more sophisticated import - populate real data_path for that.
##########################################################################
SETTINGS_DEFAULT['commands.compile'] = SETTINGS_DEFAULT['common.basic'] | SETTINGS_DEFAULT['commands.surgery'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'compile', 'help': 'run compile command'},
    'config_path':              {'dest': 'common.config_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', '_gui':True, 'help': 'path to configuration file'},
    'model_path':               {'dest': 'session.model_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', '_gui':True, 'help': 'input model'},
    'work_path':                {'dest': 'common.work_path', 'default':'./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits', 'type':str, 'metavar':'value', '_gui':True, 'help':'work path'},
    'run_label':                {'dest': 'common.run_label', 'default': '', 'type': str, 'metavar': 'value', 'help': 'run_label to create run_dir'},
    'run_dir':                  {'dest': 'session.run_dir', 'default':'{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}', 'type':str, 'metavar':'value', '_gui':True, 'help':'run_dir'},
    'pipeline_type':            {'dest': 'common.pipeline_type', 'default': 'compile', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'},
    # common options
    'task_type':                {'dest': 'common.task_type', 'default': None, 'type': str, 'metavar': 'value', 'help': 'type of AI task (classification, detection, segmentation etc.)'},
    'task_name':                {'dest': 'common.task_name', 'default': None, 'type': str, 'metavar': 'value', 'help': 'specific name of the task (if any)'},
    'num_frames':               {'dest': 'common.num_frames', 'default': 10, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'number of frames to process'},
    'start_frame':               {'dest': 'common.start_frame', 'default': 0, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'starting frame index'},
    'input_dataset':            {'dest': 'common.input_dataset', 'default': None, 'type': utils.str_or_none, 'metavar': 'value', 'help': 'name of the input dataset - to override  dataloader settings (if needed) based on the dataset_type_dict mapping - OPTIONAL'},
    'display_step':             {'dest': 'common.display_step', 'default': 0.1, 'type': str, 'metavar': 'value', 'help': 'interval for displaying progress information'},
    'upgrade_config':           {'dest': 'common.upgrade_config', 'default': True, 'type': str, 'metavar': 'value', 'help': 'upgrade edgeai-benchmark config to work with tidlrunner'},
    'model_selection':          {'dest': 'common.model_selection', 'default': None, 'type': utils.str_or_none, 'metavar': 'value', 'help': 'select a subset of models to run - path of the model is compared using this model_selection regex to select a particular model or not'},
    'model_shortlist':          {'dest': 'common.model_shortlist', 'default': constants.MODEL_SHORTLIST_DEFAULT, 'type': utils.int_or_none, 'metavar': 'value', 'help': 'select a subset of models to run - models configs with model_shortlist value <= this specified value will be used'},
    'preset_selection':         {'dest': 'common.preset_selection', 'default': constants.ModelCompilationPreset.PRESET_DEFAULT, 'type': utils.str_or_none, 'metavar': 'value', 'choices': utils.enum_to_list(constants.ModelCompilationPreset), 'help': 'select a preset for speed accuracy trade-off: None, SPEED, ACCURACY, BALANCED'},
    'config_template':          {'dest': 'common.config_template', 'default':'data/templates/configs/param_template_config.yaml', 'type':str, 'metavar':'value', 'help':'param template path'},
    'incremental':              {'dest': 'common.incremental', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help':'if the model is already compiled (param.yaml present) or evaluated (result.yaml present), skip and run the next step'},
    'clear_run_dir':            {'dest': 'common.clear_run_dir', 'default':True, 'type':utils.str_to_bool, 'metavar':'value', 'help':'clear_run_dir'},
    'save_tensors':             {'dest': 'common.save_tensors', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help':'save inputs to the model after preprocessing'},
    # parallel
    'instance_timeout':         {'dest': 'common.instance_timeout', 'default': None, 'type': utils.int_or_none, 'metavar': 'value', 'help': 'max time (seconds) to keep an instance alive for parallel runs'},
    'overall_timeout':          {'dest': 'common.overall_timeout', 'default': None, 'type': utils.int_or_none, 'metavar': 'value', 'help': 'max time (seconds) to run the entire pipeline for parallel runs'},
    # compile/infer session
    ## model
    'model_id':                 {'dest': 'session.model_id', 'default': None, 'type': str, 'metavar': 'value', 'help': 'unique id of a model - optional'},
    'artifacts_folder':         {'dest': 'session.artifacts_folder', 'default': None, 'type': str, 'metavar': 'value', 'help': 'folder to store compilation artifacts'},
    ## runtime
    'runtime_name':             {'dest': 'session.name', 'default': None, 'type': str, 'group': 'runtime_name', 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.RuntimeType), '_gui':True, 'help': 'name of the runtime session'},
    'session_type_dict':        {'dest': 'common.session_type_dict', 'default': None, 'type': str, 'group': 'runtime_name', 'metavar': 'value', 'help': 'mapping of model extensions to session names'},
    # input_data
    'dataset_type_dict':        {'dest': 'common.dataset_type_dict', 'default': {'imagenet':'imagenetv2c'}, 'type': utils.str_to_dict, 'metavar': 'value', 'help': 'dataset_type maping. example: imagenet:imagenetv2c, cocoseg21:coco'},
    'data_name':                {'dest': 'dataloader.name', 'default': None, 'type': str, 'metavar': 'value', 'help': 'name of the input dataset'},
    'data_path':                {'dest': 'dataloader.path', 'default': None, 'type': str, 'metavar': 'path', 'help': 'path to the input data directory'},
    # runtime_settings
    'target_device':            {'dest': 'session.target_device', 'default': presets.TargetDeviceType.TARGET_DEVICE_AM62A, 'type': str, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TargetDeviceType), '_gui':True, 'help': 'target device for inference (AM68A, AM69A, etc.)'},
    'tidl_offload':             {'dest': 'session.tidl_offload', 'default': True, 'type': utils.str_to_bool, 'metavar': 'value', '_gui':True, 'help': 'enable TIDL acceleration for inference'},
    'graph_optimization_level': {'dest': 'session.onnxruntime:graph_optimization_level', 'default': presets.GraphOptimizationLevel.ORT_DISABLE_ALL, 'type': int, 'metavar': 'value', 'help': 'ONNX Runtime graph optimization level'},
    # runtime_settings.runtime_options
    'tensor_bits':              {'dest': 'session.runtime_options.tensor_bits', 'default': 8, 'type': int, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TensorBits), '_gui':True, 'help': 'quantization bit-width for tensors (8 or 16)'},
    'debug_level':              {'dest': 'session.runtime_options.debug_level', 'default': 0, 'type': int, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.DebugLevel), '_gui':True, 'help': 'debug level for compile and infer'},
    'deny_list_layer_type':     {'dest': 'session.runtime_options.deny_list:layer_type', 'default': '', 'type': utils.str_or_empty, 'nargs':'*', 'metavar': 'value', '_gui':True, 'help': 'comma separated layer types to exclude from TIDL offload'},
    'deny_list_layer_name':     {'dest': 'session.runtime_options.deny_list:layer_name', 'default': '', 'type': utils.str_or_empty, 'nargs':'*', 'metavar': 'value', '_gui':True, 'help': 'comma separated layer names to exclude from TIDL offload'},
    'deny_list_layer_name_search':     {'dest': 'session.deny_list_layer_name_search', 'default': '', 'type': utils.str_to_list_of_tuples, 'metavar': 'value', 'help': 'a list contaning tuples of start and end nodes - it will be used to generate deny_list:layer_name. example: /decoder/Concat_3:None, /aux/Relu_5:None'},
    'accuracy_level':  {'dest': 'session.runtime_options.accuracy_level', 'default': presets.AccurcyLevel.ACCURACY_LEVEL_ADVANCED1, 'type': int, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.AccurcyLevel), '_gui':True, 'help': 'calibration method to use: 0 - frame minmax with running avg, 1 - frame histogram with running avg across frames and bias calibration, 2 - global histogram and bias calibration'},
    'enable_tfr_optimization':  {'dest': 'session.runtime_options.advanced_options:enable_tfr_optimization', 'default': 0, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'transformer specific range calibation optimizations - uses float range. 0 - range update for every iteration, 1 - use float range'},
    'quantization_scale_type':  {'dest': 'session.runtime_options.advanced_options:quantization_scale_type', 'default': None, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'type of quantization scale to use'},
    'calibration_frames':       {'dest': 'session.runtime_options.advanced_options:calibration_frames', 'default': 12, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'number of frames for quantization calibration'},
    'calibration_iterations':   {'dest': 'session.runtime_options.advanced_options:calibration_iterations', 'default': 12, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'number of calibration iterations'},
    'prequantized_model':   {'dest': 'session.runtime_options.advanced_options:prequantized_model', 'default': argparse.SUPPRESS, 'type': utils.int_or_none, 'metavar': 'value', 'help': 'whether prequantized model'},
    'quant_params_file_path':   {'dest': 'session.runtime_options.advanced_options:quant_params_proto_path', 'default': argparse.SUPPRESS, 'type': utils.str_or_none_or_bool, 'metavar': 'value', 'help': 'path to quantization parameters file'},
    'max_num_subgraph_nodes':   {'dest': 'session.runtime_options.advanced_options:max_num_subgraph_nodes', 'default': 3000, 'type': int, 'metavar': 'value', 'help': 'maximum number of nodes in a subgraph'},    
    'add_data_convert_ops':    {'dest': 'session.runtime_options.advanced_options:add_data_convert_ops', 'default': presets.DataConvertOps.DATA_CONVERT_OPS_INPUT_OUTPUT, 'type': int, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.DataConvertOps), 'help': 'data convert in DSP (0: disable, 1: input, 2: output, 3: input and output) - otherwise it will happen in ARM'}, 
    'output_feature_16bit_names_list':   {'dest': 'session.runtime_options.advanced_options:output_feature_16bit_names_list', 'default': argparse.SUPPRESS, 'type': utils.str_or_empty, 'metavar': 'value', 'help': 'list of output layers to keep in 16-bit precision'},
    'mixed_precision_mode':         {'dest': 'session.mixed_precision_mode', 'default': 0, 'type': utils.str_to_bool, 'metavar': 'value', 'help': 'enable automatic mixed-precision compilation: selects 16-bit activation tensors for an 8-bit ONNX model (requires an ONNX model, tensor_bits=8, and tidl_offload=True)'},
    'output_feature_16bit_names_search':     {'dest': 'session.output_feature_16bit_names_search', 'default': '', 'type': utils.str_to_list_of_tuples, 'metavar': 'value', 'help': 'a list contaning tuples of start and end nodes - it will be used to generate advanced_options:output_feature_16bit_names_list. example: /decoder/Concat_3:None, /aux/Relu_5:None'},    
    # runtime_settings.runtime_options.object_detection
    'meta_arch_type':           {'dest': 'session.runtime_options.object_detection:meta_arch_type', 'default': argparse.SUPPRESS, 'type': int, 'metavar': 'value', 'help': 'meta architecture type for object detection'},
    'meta_arch_file_path':      {'dest': 'session.runtime_options.object_detection:meta_layers_names_list', 'default': argparse.SUPPRESS, 'type': str, 'metavar': 'value', 'help': 'path to meta architecture file'},
    # TODO: revisit, as these are also defined under postprocess
    # 'runtime_detection_threshold':      {'dest': 'session.runtime_options.object_detection:confidence_threshold', 'default': 0.3, 'type': float, 'metavar': 'value', 'help': 'confidence threshold for object detection'},
    # 'runtime_detection_top_k':          {'dest': 'session.runtime_options.object_detection:top_k', 'default': 200, 'type': int, 'metavar': 'value', 'help': 'number of top detections to keep before NMS'},
    # 'runtime_detection_nms_threshold':  {'dest': 'session.runtime_options.object_detection:nms_threshold', 'default': 0.45, 'type': float, 'metavar': 'value', 'help': 'NMS threshold for object detection'},    
    # 'runtime_detection_keep_top_k':     {'dest': 'session.runtime_options.object_detection:keep_top_k', 'default': 200, 'type': int, 'metavar': 'value', 'help': 'number of top detections to keep after NMS'},   
    # runtime_settings.runtime_options as a dict
    'runtime_options_dict':     {'dest': 'session.runtime_options_dict', 'default': None, 'type': utils.str_to_literal, 'metavar': 'value', 'help': 'runtime_options as a dict. example: "{"advanced_options:enable_shape_folding:0"}"'},        
    # preprocess
    'preprocess_name':          {'dest':'preprocess.name', 'default':None, 'type':str, 'metavar':'value', 'group':'preprocess_name', 'help': 'name of the preprocessing pipeline'},
    'resize':                   {'dest':'preprocess.resize', 'default':None, 'type':int, 'nargs':'*', 'metavar':'value', 'help': 'resize dimensions for input images (height width)'},
    'crop':                     {'dest':'preprocess.crop', 'default':None, 'type':int, 'nargs':'*', 'metavar':'value', 'help': 'crop dimensions for input images (height width)'},
    'data_layout':              {'dest':'preprocess.data_layout', 'default':None, 'type':str, 'metavar':'value', 'choices':utils.enum_to_list(enumerations.DataLayoutType), 'help': 'data layout format (NCHW, NHWC)'},
    'reverse_channels':         {'dest':'preprocess.reverse_channels', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'reverse color channel order (RGB to BGR)'},
    'resize_with_pad':          {'dest':'preprocess.resize_with_pad', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'resize image with padding to maintain aspect ratio'},
    # audio preprocess
    'sample_rate':              {'dest':'preprocess.sample_rate', 'default':16000, 'type':int, 'metavar':'value', 'help': 'audio sample rate in Hz'},
    'audio_duration':           {'dest':'preprocess.audio_duration', 'default':None, 'type':float, 'metavar':'value', 'help': 'audio clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length'},
    # postprocess
    'postprocess_enable':       {'dest': 'common.postprocess_enable', 'default': False, 'type': utils.str_to_bool, 'metavar': 'value', 'help': 'enable postprocessing after inference'},
    'postprocess_name':         {'dest': 'postprocess.name', 'default': None, 'type': str, 'metavar': 'value', 'help': 'name of the postprocessing pipeline'},
    # TODO: revisit, as these are also defined under session.runtime_options
    'postprocess_detection_threshold':      {'dest':'postprocess.detection_threshold', 'default':0.3, 'type':utils.float_or_none, 'metavar':'value', '_gui':True, 'help': 'detection confidence threshold for postprocessing. eg. 0.3'},
    'postprocess_detection_top_k':          {'dest':'postprocess.detection_top_k', 'default':200, 'type':utils.int_or_none, 'metavar':'value', '_gui':True, 'help': 'top-k detections to keep in postprocessing. eg. 200'},
    'postprocess_detection_nms_threshold':  {'dest':'postprocess.detection_nms_threshold', 'default':0.45, 'type':utils.float_or_none, 'metavar':'value', '_gui':True, 'help': 'NMS IoU threshold for postprocessing. eg. 0.45'},
    'postprocess_detection_keep_top_k':     {'dest':'postprocess.detection_keep_top_k', 'default':200, 'type':utils.int_or_none, 'metavar':'value', '_gui':True, 'help': 'number of detections to keep after NMS in postprocessing. eg. 200'},
    'postprocess_detection_nms_enable':     {'dest':'postprocess.enable_nms', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'NMS IoU threshold for postprocessing. eg. 0 for disable, 1 for enable'},
}

register_help(
    section='command',
    name='compile',
    description='Compile models and generate target-specific artifacts'
)(SETTINGS_DEFAULT['commands.compile'])

COPY_SETTINGS_DEFAULT['commands.compile'] = COPY_SETTINGS_DEFAULT['common.basic'] | COPY_SETTINGS_DEFAULT['commands.surgery'] | {
    'session.data_layout': 'preprocess.data_layout',
    'postprocess.data_layout': 'preprocess.data_layout',
    'session.runtime_options.object_detection:confidence_threshold': 'postprocess.detection_threshold',
    'session.runtime_options.object_detection:top_k': 'postprocess.detection_top_k',
    'session.runtime_options.object_detection:nms_threshold': 'postprocess.detection_nms_threshold',
    'session.runtime_options.object_detection:keep_top_k': 'postprocess.detection_keep_top_k',
    # --config is a short alias for --config_path; copy it here so all compile-derived pipelines
    # (infer, evaluate, inspect, etc.) recognise it.  Only present when explicitly passed
    # because its ARGS_DICT entry uses argparse.SUPPRESS as default.
    'common.config_path': 'config',
}

##########################################################################
SETTINGS_DEFAULT['commands.infer'] = SETTINGS_DEFAULT['commands.compile'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'infer', 'help': 'run infer command'},
    'display_benchmark':        {'dest': 'common.display_benchmark', 'default': False, 'type': utils.str_to_bool, 'nargs': '?', 'const': True, 'metavar': 'value', '_gui':True, 'help': 'display benchmark statistics after inference on EVM'},
    # save or show output
    'save_output':            {'dest':'postprocess.save_output', 'default':True, 'type':utils.str_to_bool, 'metavar':'value', '_gui':True, 'help': 'save postprocessed output to files'},
    'save_output_frames':     {'dest':'postprocess.save_output_frames', 'default':10, 'type':int, 'metavar':'value', '_gui':True, 'help': 'number of output frames to save'},
    'show_output':            {'dest':'postprocess.show_output', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', '_gui':True, 'help': 'show postprocessed output images on screen (using opencv imshow)'},
}

register_help(
    section='command',
    name='infer',
    description='Run inference using compiled models'
)(SETTINGS_DEFAULT['commands.infer'])

COPY_SETTINGS_DEFAULT['commands.infer'] = COPY_SETTINGS_DEFAULT['commands.compile'] | {
}


##########################################################################
# accuracy requires label_path as well
SETTINGS_DEFAULT['commands.evaluate'] = SETTINGS_DEFAULT['commands.compile'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'evaluate', 'help': 'run evaluate command'},
    'display_benchmark':        {'dest': 'common.display_benchmark', 'default': False, 'type': utils.str_to_bool, 'nargs': '?', 'const': True, 'metavar': 'value', '_gui':True, 'help': 'display benchmark statistics after inference on EVM'},
    'label_path':                         {'dest': 'dataloader.label_path', 'default':None, 'type':str, 'metavar':'path', 'help': 'path to ground truth labels for accuracy evaluation'},
    # increase number of frames for infer_accuracy
    'num_frames': {'dest': 'common.num_frames', 'default': 1000, 'type': int, 'metavar': 'value', 'help': 'number of frames to process for accuracy evaluation'},
    # postprocess
    'postprocess_enable':                 {'dest':'common.postprocess_enable', 'default': True, 'type': utils.str_to_bool, 'metavar': 'value', 'help': 'enable postprocessing after inference'},    
    'postprocess_resize_with_pad':        {'dest':'postprocess.resize_with_pad', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'resize output with padding to maintain aspect ratio'},
    'postprocess_normalized_detections':  {'dest':'postprocess.normalized_detections', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'whether detections are normalized coordinates'},
    'postprocess_formatter':              {'dest':'postprocess.formatter', 'default':None, 'type':str, 'metavar':'value', 'help': 'format for postprocessing output'},
    'postprocess_shuffle_indices':        {'dest':'postprocess.shuffle_indices', 'default':None, 'type':int, 'metavar':'value', 'nargs':'*', 'help': 'indices for shuffling postprocess output'},
    'postprocess_squeeze_axis':           {'dest':'postprocess.squeeze_axis', 'default':None, 'type':utils.str_to_int, 'metavar':'value', 'help': 'axis to squeeze from output tensor'},
    'postprocess_reshape_list':           {'dest':'postprocess.reshape_list', 'default':None, 'type':utils.str_to_list_of_tuples, 'metavar':'value', 'help': 'list of reshape operations for output tensors'},
    'postprocess_ignore_index':           {'dest':'postprocess.ignore_index', 'default':None, 'type':str, 'metavar':'value', 'help': 'index to ignore during accuracy calculation'},
    'postprocess_logits_bbox_to_bbox_ls': {'dest':'postprocess.logits_bbox_to_bbox_ls', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'convert logits bounding box format to bounding box list'},
    'postprocess_keypoint':               {'dest':'postprocess.keypoint', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', 'help': 'enable keypoint postprocessing'},
    # save or show output
    'save_output':            {'dest':'postprocess.save_output', 'default':True, 'type':utils.str_to_bool, 'metavar':'value', '_gui':True, 'help': 'save postprocessed output to files'},
    'save_output_frames':     {'dest':'postprocess.save_output_frames', 'default':10, 'type':int, 'metavar':'value', '_gui':True, 'help': 'number of output frames to save'},
    'show_output':            {'dest':'postprocess.show_output', 'default':False, 'type':utils.str_to_bool, 'metavar':'value', '_gui':True, 'help': 'show postprocessed output images on screen (using opencv imshow)'},
}

register_help(
    section='command',
    name='evaluate',
    description='Evaluate model accuracy against ground truth labels'
)(SETTINGS_DEFAULT['commands.evaluate'])

COPY_SETTINGS_DEFAULT['commands.evaluate'] = COPY_SETTINGS_DEFAULT['commands.compile'] | {   
}

##########################################################################
SETTINGS_DEFAULT['commands.inspect'] = SETTINGS_DEFAULT['commands.infer'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'inspect', 'help': 'run inspect command'},
    # 'pipeline_type':                      {'dest': 'common.pipeline_type', 'default': 'inspect', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'},
    # inspect needs the per-layer float traces, so it defaults to debug_level 4 (other commands: 0)
    'debug_level':                        SETTINGS_DEFAULT['commands.infer']['debug_level'] | {'default': 4, 'help': 'debug level for compile and infer. 4 or 5: per-layer trace comparison (default for inspect), below 4: model output comparison only'},
    'num_frames': {'dest': 'common.num_frames', 'default': 1, 'type': int, 'metavar': 'value', '_gui':True, 'help': 'number of frames to process for accuracy evaluation'},
    'act_data':                           {'dest': 'common.act_data', 'default': True, 'type': utils.str_to_bool, 'nargs': '?', 'const': True, 'metavar': 'value', 'help': 'extract activation data for model inspector visualization (enabled by default, use --act_data=false to disable)'},
    'no_inspector':                       {'dest': 'common.no_inspector', 'default': False, 'type': utils.str_to_bool, 'nargs': '?', 'const': True, 'metavar': 'value', 'help': 'skip model inspector JSON/HTML generation and updates entirely, leaving any existing inspector files untouched (disabled by default, use --no_inspector to enable)'},
}

register_help(
    section='command',
    name='inspect',
    description='Analyze model runtime and layer-level statistics'
)(SETTINGS_DEFAULT['commands.inspect'])

COPY_SETTINGS_DEFAULT['commands.inspect'] = COPY_SETTINGS_DEFAULT['commands.infer'] | {
}

##########################################################################
SETTINGS_DEFAULT['commands.extract'] = SETTINGS_DEFAULT['common.basic'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'extract', 'help': 'run extract command'},
    'config_path':            {'dest': 'common.config_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', 'help': 'path to configuration file'},
    'model_path':             {'dest': 'session.model_path', 'default': None, 'type': str, 'group':'model', 'metavar': 'value', 'help': 'input model'},
    'work_path':                {'dest': 'common.work_path', 'default':'./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits', 'type':str, 'metavar':'value', 'help':'work path'},
    'run_label':                {'dest': 'common.run_label', 'default': '', 'type': str, 'metavar': 'value', 'help': 'run_label to create run_dir'},
    'run_dir':            {'dest': 'session.run_dir', 'default':'{work_path}/{model_id}_{runtime_name}_{model_path}_{model_ext}', 'type':str, 'metavar':'value', 'help':'run_dir'},
    'pipeline_type':          {'dest': 'common.pipeline_type', 'default': 'extract', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'}, 
    'extract_mode':           {'dest': 'common.extract.mode', 'default': 'operators', 'type': str, 'metavar': 'value', 'choices': ['submodules', 'submodule', 'start2end', 'operators'], 'help': 'extraction mode (submodules, submodule, start2end, operators)'},
    'submodule_name':         {'dest': 'common.extract.submodule_name', 'default': None, 'type': str, 'metavar': 'value', 'help': 'name of specific submodule to extract'},
    'max_depth':              {'dest': 'common.extract.max_depth', 'default': 3, 'type': int, 'metavar': 'value', 'help': 'maximum depth for submodule extraction'},
    'start_names':            {'dest': 'common.extract.start_names', 'default': None, 'type': str, 'metavar': 'value', 'help': 'starting layer names for start2end extraction'},
    'end_names':              {'dest': 'common.extract.end_names', 'default': None, 'type': str, 'metavar': 'value', 'help': 'ending layer names for start2end extraction'},
}

register_help(
    section='command',
    name='extract',
    description='Extract model submodules, operators, or layer ranges'
)(SETTINGS_DEFAULT['commands.extract'])

COPY_SETTINGS_DEFAULT['commands.extract'] = COPY_SETTINGS_DEFAULT['common.basic'] | {
}


##########################################################################
SETTINGS_DEFAULT['commands.report'] = SETTINGS_DEFAULT['common.basic'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'report', 'help': 'run report command'},
    'pipeline_type':          {'dest': 'common.pipeline_type', 'default': 'compile', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'},
    'target_device':          {'dest': 'session.target_device', 'default': 'NONE', 'type': str, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TargetDeviceType)+['NONE'], '_gui':True, 'help': 'target device for report (AM62A, AM69A, etc. None for all devices)'},
    'report_mode':            {'dest': 'common.report.mode', 'default': 'detailed', 'type': str, 'metavar': 'value', 'choices': ['summary', 'detailed'], '_gui':True, 'help': 'report generation mode (summary or detailed)'},
    'report_path':            {'dest': 'common.report.path', 'default': './work_dirs/{run_label}/{pipeline_type}', 'type': str, 'metavar': 'value', '_gui':True, 'help': 'path where reports will be generated'},
    'run_label':              {'dest': 'common.run_label', 'default': '', 'type': str, 'metavar': 'value', 'help': 'run_label to create run_dir'},
    'report_perfsim':         {'dest': 'common.report_perfsim', 'default': True, 'type': utils.str_to_bool, 'metavar': 'value', 'help': 'include perfsim report'},
}

register_help(
    section='command',
    name='report',
    description='Generate compile and performance reports'
)(SETTINGS_DEFAULT['commands.report'])

COPY_SETTINGS_DEFAULT['commands.report'] = COPY_SETTINGS_DEFAULT['common.basic'] | {
}


##########################################################################
SETTINGS_DEFAULT['commands.package'] = SETTINGS_DEFAULT['common.basic'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'package', 'help': 'run package command'},
    'pipeline_type':        {'dest': 'common.pipeline_type', 'default': 'package', 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'}, 
    'target_device':        {'dest': 'session.target_device', 'default': presets.TargetDeviceType.TARGET_DEVICE_DEFAULT_, 'type': str, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TargetDeviceType), '_gui':True, 'help': 'target device for inference (AM68A, AM69A, etc.)'},
    'tensor_bits':          {'dest': 'session.runtime_options.tensor_bits', 'default': 8, 'type': int, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TensorBits), '_gui':True, 'help': 'quantization bit-width for tensors (8 or 16)'},
    'work_path':                {'dest': 'common.work_path', 'default':'./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits', 'type':str, '_gui':True, 'metavar':'value', 'help':'work path'},
    'run_label':            {'dest': 'common.run_label', 'default': '', 'type': str, 'metavar': 'value', 'help': 'run_label to create run_dir'},
    'package_path':         {'dest': 'common.package_path', 'default':'./work_dirs/{run_label}/{pipeline_type}/{target_device}/{tensor_bits}bits', 'type':str, 'metavar':'value', '_gui':True, 'help':'packaged path'},
    'param_template':       {'dest': 'common.param_template', 'default':'data/templates/configs/param_template_package.yaml', 'type':str, 'metavar':'value', 'help':'param template path'},
}

register_help(
    section='command',
    name='package',
    description='Package artifacts for deployment'
)(SETTINGS_DEFAULT['commands.package'])

COPY_SETTINGS_DEFAULT['commands.package'] = COPY_SETTINGS_DEFAULT['common.basic'] | {
}

