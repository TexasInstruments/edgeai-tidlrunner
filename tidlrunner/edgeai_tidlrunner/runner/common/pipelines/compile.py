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


import os
import re
import sys
import shutil
import copy
import ast
import traceback

from edgeai_tidlrunner.rtwrapper.core import presets

from ...common import bases
from ...common import utils
from ...common.utils import onnx_utils

from .. import blocks
from ..settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from .common_.compile_base import CompileModelBase
from . import surgery


class CompileModel(CompileModelBase):
    ARGS_DICT=SETTINGS_DEFAULT['commands.compile']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.compile']
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.kwargs['session.model_path'] is None and self.kwargs['common.config_path'] is None:
            raise RuntimeError(f'ERROR: model_path or config_path must be provided')

    def _prepare_model(self):
        print(f'INFO: running model surgery {self.model_path}')
        surgery_kwargs = self.settings.get('model_surgery', {})
        surgery.ModelSurgery._run_func(self.settings, self.model_path, self.model_path, **surgery_kwargs)
    
    def _prepare_runtime_settings(self):
        session_kwargs = self.settings[self.session_prefix]
        runtime_options = session_kwargs['runtime_options']

        if runtime_options['deny_list:layer_type']:
            deny_list_node_str = ', '.join(runtime_options['deny_list:layer_type'])
            runtime_options['deny_list:layer_type'] = deny_list_node_str

        if not runtime_options['deny_list:layer_name']:
            runtime_options['deny_list:layer_name'] = []

        if session_kwargs['deny_list_layer_name_search']:
            deny_list_node_names = onnx_utils.get_all_node_names(self.model_path, session_kwargs['deny_list_layer_name_search'])
            runtime_options['deny_list:layer_name'] += ('' if runtime_options['deny_list:layer_name'] == '' else ', ')
            runtime_options['deny_list:layer_name'] += ', '.join(deny_list_node_names)

        if session_kwargs['output_feature_16bit_names_search']:
            output_16bit_names = onnx_utils.get_all_output_names(self.model_path, session_kwargs['output_feature_16bit_names_search'])
            runtime_options['advanced_options:output_feature_16bit_names_list'] += ('' if runtime_options['advanced_options:output_feature_16bit_names_list'] == '' else ', ')
            runtime_options['advanced_options:output_feature_16bit_names_list'] += ', '.join(output_16bit_names)

        if session_kwargs['runtime_options_dict']:
            runtime_options_dict = session_kwargs['runtime_options_dict']
            # runtime_options_dict = utils.str_to_literal(runtime_options_dict)
            runtime_options.update(runtime_options_dict)

        if session_kwargs.get('mixed_precision_mode', 0):
            if os.path.splitext(self.model_path)[1].lower() != '.onnx':
                raise ValueError('ERROR: mixed_precision mode requires an ONNX model')
            if runtime_options.get('tensor_bits') != 8 or not session_kwargs.get('tidl_offload', True):
                raise ValueError('ERROR: mixed_precision mode requires tensor_bits=8 and tidl_offload=True')

            from ...common.utils.mixed_precision_utils import tensors_16bit

            try:
                automatic_names = tensors_16bit(self.model_path)
            except Exception as e:
                raise RuntimeError(f'ERROR: mixed_precision selection failed for {self.model_path}: {e}') from e

            option_key = 'advanced_options:output_feature_16bit_names_list'
            existing_names = re.split(r'[,\s]+', runtime_options.get(option_key) or '')
            names = [name for name in existing_names + automatic_names if name]
            runtime_options[option_key] = ', '.join(dict.fromkeys(names))
            print(f'INFO: mixed_precision selected {len(automatic_names)} automatic 16-bit activation tensors')
            if not automatic_names:
                print('WARNING: mixed_precision found no automatic 16-bit tensors; retaining manual selections')

    def _prepare(self):
        super()._prepare()
        common_kwargs = self.settings[self.common_prefix]
        session_kwargs = self.settings[self.session_prefix]
        
        if session_kwargs['target_machine'] != presets.TargetMachineType.TARGET_MACHINE_PC_EMULATION:
            raise RuntimeError(f'ERROR: CompileModel pipeline can only be run on {presets.TargetMachineType.TARGET_MACHINE_PC_EMULATION}')

        self.param_yaml = os.path.join(self.run_dir,'param.yaml')
        
        if common_kwargs['incremental']:
            if os.path.exists(self.param_yaml):
                return
            #
        #

        dataloader_kwargs = self.settings[self.dataloader_prefix]
        preprocess_kwargs = self.settings[self.preprocess_prefix]
        postprocess_kwargs = self.settings[self.postprocess_prefix]
        runtime_options = session_kwargs['runtime_options']

        if os.path.exists(self.run_dir) and common_kwargs['clear_run_dir']:
            print(f'INFO: clearing run_dir folder before compile: {self.run_dir}')
            shutil.rmtree(self.run_dir, ignore_errors=True)
        #

        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.artifacts_folder, exist_ok=True)
        os.makedirs(self.model_folder, exist_ok=True)

        config_path = os.path.dirname(common_kwargs['config_path']) if common_kwargs['config_path'] else None
        self.download_file(self.model_source, dest_dir=self.model_folder, source_dir=config_path)

        if self.object_detection_meta_layers_names_list_source:
            self.download_file(self.object_detection_meta_layers_names_list_source, dest_dir=self.model_folder,
                               source_dir=config_path)
        #

        self._prepare_model()
        self._prepare_runtime_settings()

        # session
        if self.kwargs['common.pipeline_type'] == 'compile' and not self.session and \
            not self.pipeline_config and session_kwargs.get('name',None):
            session_name = session_kwargs['name']
            session_type = blocks.sessions.SESSION_TYPES_MAPPING[session_name]
            self.session = session_type(self.settings, **session_kwargs)
            self._update_settings_after_init()
            self.session.start_import()
        #

        # write config to a file
        # config_yaml_template = common_kwargs.get('config_template', None)
        self._write_params(self.settings, os.path.join(self.run_dir,'config.yaml'), param_template=None)

        # input_data
        try:
            if self.pipeline_config and 'dataloader' in self.pipeline_config:
                self.dataloader = self.pipeline_config['dataloader']
            elif self.pipeline_config and 'calibration_dataset' in self.pipeline_config:
                self.dataloader = self.pipeline_config['calibration_dataset']
            elif self.pipeline_config and 'input_dataset' in self.pipeline_config:
                self.dataloader = self.pipeline_config['input_dataset']
            elif callable(dataloader_kwargs['name']):
                dataloader_method = dataloader_kwargs['name']
                self.dataloader = dataloader_method()
            elif hasattr(blocks.dataloaders, dataloader_kwargs['name']):
                dataloader_method = getattr(blocks.dataloaders, dataloader_kwargs['name'])
                self.dataloader = dataloader_method(self.settings, shuffle=True, **dataloader_kwargs)
                if self.session and hasattr(self.dataloader, 'set_size_details'):
                    input_details, output_details = self.session.get_input_output_details()
                    self.dataloader.set_size_details(input_details)
                #
            #
            if len(self.dataloader) == 0:
                raise RuntimeError(f'ERROR: dataloader has no data: len(self.dataloader)={len(self.dataloader)}, args: {dataloader_kwargs}')
            #
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f'ERROR: invalid dataloader args: {dataloader_kwargs}, Exception occurred: {e}')
        #

        # preprocess
        if self.pipeline_config and 'preprocess' in self.pipeline_config:
            self.preprocess = self.pipeline_config['preprocess']
        elif callable(preprocess_kwargs['name']):
            preprocess_method = preprocess_kwargs['name']
            self.preprocess = preprocess_method()
        elif hasattr(blocks.preprocess, preprocess_kwargs['name']):
            preprocess_method = getattr(blocks.preprocess, preprocess_kwargs['name'])
            is_audio_task = (common_kwargs.get('task_type') or '').startswith('audio')
            if self.session and not is_audio_task and not (preprocess_kwargs.get('resize', None) or preprocess_kwargs.get('crop', None)):
                # input shape was not provided - use the model input size
                input_details, output_details = self.session.get_input_output_details()
                if preprocess_kwargs.get('data_layout') == presets.DataLayoutType.NCHW:
                    preprocess_kwargs['resize'] = copy.deepcopy(tuple(input_details[0]['shape'][-2:]))
                    preprocess_kwargs['crop'] = copy.deepcopy(tuple(input_details[0]['shape'][-2:]))
                elif preprocess_kwargs.get('data_layout') == presets.DataLayoutType.NHWC:
                    preprocess_kwargs['resize'] = copy.deepcopy(tuple(input_details[0]['shape'][-3:-1]))
                    preprocess_kwargs['crop'] = copy.deepcopy(tuple(input_details[0]['shape'][-3:-1]))
                #
            #
            self.preprocess = preprocess_method(self.settings, **preprocess_kwargs)
            # Set input names for multi-modal models to help identify text vs image inputs
            if self.session and hasattr(self.preprocess, 'set_input_names'):
                input_details, _ = self.session.get_input_output_details()
                input_names = [inp['name'] for inp in input_details]
                self.preprocess.set_input_names(input_names)
        else:
            raise RuntimeError(f'ERROR: invalid preprocess args: {preprocess_kwargs}')
        #

        # postprocess
        if self.pipeline_config and 'postprocess' in self.pipeline_config:
            self.postprocess = self.pipeline_config['postprocess']
        elif self.kwargs['common.postprocess_enable'] and postprocess_kwargs['name']:
            if callable(postprocess_kwargs['name']):
                postprocess_method = postprocess_kwargs['name']
                self.postprocess = postprocess_method()
            elif hasattr(blocks.postprocess, postprocess_kwargs['name']):
                postprocess_method = getattr(blocks.postprocess, postprocess_kwargs['name'])
                self.postprocess = postprocess_method(self.settings, **postprocess_kwargs)
            else:
                raise RuntimeError(f'ERROR: invalid postprocess args: {postprocess_kwargs}')
            #
        #
        
    def info(self):
        print(f'INFO: Model import - {__file__}')

    def _run(self):
        print(f'INFO: starting model import')
        common_kwargs = self.settings[self.common_prefix]

        if common_kwargs['incremental']:
            if os.path.exists(self.param_yaml):
                print(f'INFO: incremental={common_kwargs["incremental"]} AND param.yaml exists: {self.param_yaml}')
                print(f'INFO: skipping compile. To re-run, delete the param.yaml file OR set incremental to False')
                return
            #
        #

        dataloader_kwargs = self.settings[self.dataloader_prefix]
        session_kwargs = self.settings[self.session_prefix]
        preprocess_kwargs = self.settings[self.preprocess_prefix]
        postprocess_kwargs = self.settings[self.postprocess_prefix]
        runtime_options = session_kwargs['runtime_options']

        # session
        if not self.session:
            session_name = session_kwargs['name']
            session_type = blocks.sessions.SESSION_TYPES_MAPPING[session_name]
            self.session = session_type(self.settings, **session_kwargs)
            self._update_settings_after_init()
            self.session.start_import()
        #

        super()._run()

        # infer model
        run_data = []
        print(f'INFO: running model import {self.model_path}')
        calibration_frames = runtime_options['advanced_options:calibration_frames']
        start_frame = common_kwargs.get('start_frame', 0)
        end_frame = min(len(self.dataloader), start_frame + calibration_frames)
        for input_index in range(start_frame, end_frame):
            print(f'INFO: import frame: {input_index}')
            run_dict = self._run_frame(input_index)
            run_data.append(run_dict)
            self._run_counter += 1
        #
        print(f'INFO: model import done. output is in: {self.run_dir}')
        self.run_data = run_data

        # TODO - cleanup the parameters and write param.yaml
        self._write_params(self.settings, self.param_yaml, cleanup_paths=True)
        return run_data
    
    def _run_frame(self, input_index):
        common_kwargs = self.settings[self.common_prefix]
        info_dict = self.get_info_dict(input_index)
        input_data, info_dict = self.dataloader(input_index, info_dict)
        input_data, info_dict = self.preprocess(input_data, info_dict=info_dict) if self.preprocess else (input_data, info_dict)

        # run the underlying runtime session to import the model
        input_data, output_dict = self.session.run_import(input_data)

        # Dump inputs to NPZ file if enabled
        # if common_kwargs.get('save_tensors', False):
        #     self._save_input_tensors(input_data, phase='import')
        #     self._save_output_tensors(output_dict, phase='import')

        # Update temporal queue for temporal detection (BEV) models 
        if hasattr(self.dataloader, 'update_queue_mem'):
            output_dict, info_dict = self.dataloader.update_queue_mem(output_dict, info_dict)

        if self.postprocess:
            outputs, info_dict = self.postprocess(output_dict, info_dict=info_dict) 
            run_data = {'input':input_data, 'output':outputs, 'info_dict':info_dict}
        else:
            run_data = {'input':input_data, 'output':output_dict, 'info_dict':info_dict}
        #
        return run_data
    