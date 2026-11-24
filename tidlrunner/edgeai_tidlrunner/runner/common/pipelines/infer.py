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
import sys
import shutil
import copy
import ast
import math
import tqdm
import platform

from edgeai_tidlrunner.rtwrapper.core import presets

from ...common import bases
from .. import blocks
from ...common import utils
from ..settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from .common_.compile_base import CompileModelBase


class InferModel(CompileModelBase):
    ARGS_DICT=SETTINGS_DEFAULT['commands.infer']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.infer']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.kwargs['session.model_path'] is None and self.kwargs['common.config_path'] is None:
            raise RuntimeError(f'ERROR: model_path or config_path must be provided')

    def _prepare(self):
        super()._prepare()
        self.result_yaml = os.path.join(self.run_dir,'result.yaml')

        common_kwargs = self.settings[self.common_prefix]
        dataloader_kwargs = self.settings[self.dataloader_prefix]
        session_kwargs = self.settings[self.session_prefix]
        preprocess_kwargs = self.settings[self.preprocess_prefix]
        postprocess_kwargs = self.settings[self.postprocess_prefix]
        runtime_options = session_kwargs['runtime_options']

        if common_kwargs['incremental']:
            if os.path.exists(self.result_yaml):
                return
            #
        #

        if not os.path.exists(self.run_dir) and not os.path.exists(self.model_folder) and not os.path.exists(
                self.artifacts_folder):
            raise RuntimeWarning(f'self.run_dir does not exist {self.run_dir} - compile the model before inference')

        # shutil.copy2(self.model_source, self.model_path)

        # session
        if self.kwargs['common.pipeline_type'] == 'compile' and not self.session and \
            not self.pipeline_config and session_kwargs.get('name',None):
            session_name = session_kwargs['name']
            session_type = blocks.sessions.SESSION_TYPES_MAPPING[session_name]
            self.session = session_type(self.settings, **session_kwargs)
            self._update_settings_after_init()
            self.session.start_inference()
        #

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
                self.dataloader = dataloader_method(self.settings, **dataloader_kwargs)
                if self.session and hasattr(self.dataloader, 'set_size_details'):
                    input_details, output_details = self.session.get_input_output_details()
                    self.dataloader.set_size_details(input_details)
                #
            #
            if len(self.dataloader) == 0:
                raise RuntimeError(f'ERROR: dataloader has no data: len(self.dataloader)={len(self.dataloader)}, args: {dataloader_kwargs}')
            #
        except Exception as e:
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
                # print(f'INFO: postprocess_name={postprocess_kwargs["name"]} - no postprocess will be applied')
                raise RuntimeError(f'ERROR: invalid postprocess args: {postprocess_kwargs}')
            #
        #
        
    def info(self):
        print(f'INFO: Model inference - {__file__}')

    def _run(self):
        print(f'INFO: starting model infer')
        common_kwargs = self.settings[self.common_prefix]
        session_kwargs = self.settings[self.session_prefix]
        
        if common_kwargs['incremental']:
            if os.path.exists(self.result_yaml):
                print(f'INFO: incremental {common_kwargs["incremental"]} param.yaml exists: {self.result_yaml}')
                print(f'INFO: skipping infer')
                return
            #
        #

        super()._run()
                
        self.settings['result'] = dict()

        common_kwargs = self.settings[self.common_prefix]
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
            self.session.start_inference()
        #
        # infer model
        run_data = []
        num_frames = min(len(self.dataloader), common_kwargs['num_frames'])
        print(f'INFO: inference starting for {num_frames} frames')
        input_index = 0
        display_step = common_kwargs['display_step']
        display_step = math.ceil(display_step * num_frames) if isinstance(display_step, float) else display_step
        tqdm_obj = tqdm.tqdm(range(num_frames))
        start_frame = common_kwargs.get('start_frame', 0)
        end_frame = min(len(self.dataloader), start_frame + num_frames)
        for input_index in range(start_frame, end_frame):
            run_dict = self._run_frame(input_index)
            run_data.append(run_dict)
            if input_index % display_step == 0:
                tqdm_obj.update(input_index - tqdm_obj.n)
            #
            self._run_counter += 1
        #
        tqdm_obj.update(input_index + 1 - tqdm_obj.n)
        print(f'INFO: model infer done. output is in: {self.run_dir}')
        self.run_data = run_data

        result = self.session.get_stats()   
        self.settings['result'] = result     
        # Display benchmark results if enabled and running on EVM
        if common_kwargs.get('display_benchmark', False):
            self._display_result()

        self._write_params(self.settings, self.result_yaml, cleanup_paths=True)
        print(f'INFO: results written to {self.result_yaml}')
        return run_data

    def _run_frame(self, input_index):
        common_kwargs = self.settings[self.common_prefix]
        info_dict = self.get_info_dict(input_index)
        input_data, info_dict = self.dataloader(input_index, info_dict)
        input_data, info_dict = self.preprocess(input_data, info_dict=info_dict) if self.preprocess else (input_data, info_dict)

        # run the underlying runtime session to infer the model
        input_data, output_dict = self.session.run_inference(input_data)

        # Dump inputs to NPZ file if enabled
        if common_kwargs.get('save_tensors', False):
            self._save_input_tensors(input_data, phase='infer')
            self._save_output_tensors(output_dict, phase='infer')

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

    def _display_result(self):
        session_kwargs = self.settings[self.session_prefix]

        # Only display benchmark if enabled and target is EVM
        target_machine = session_kwargs.get('target_machine')
        result = self.settings.get('result', None)
        if result and target_machine == presets.TargetMachineType.TARGET_MACHINE_EVM:
            print(f'INFO: Displaying benchmark results for {result["num_frames"]} inferences: ')
            print(f'\tModel contains {int(result["num_subgraphs"])} subgraphs')
            print(f'\tInference latency (wall clock):\t\t{result["infer_time_invoke_ms"]:.3f} ms')
            print(f'\tInference latency (core runtime):\t{result["infer_time_core_ms"]:.3f} ms')
            if 'infer_time_copy_ms' in result:
                # tvmrt (AM62D): measured copy-in + copy-out time
                copy_ms = result['infer_time_copy_ms']
                print(f'\tInput/Output Data copy latency:\t\t' + ('N/A' if copy_ms is None else f'{copy_ms:.3f} ms'))
            else:
                print(f'\tInput/Output Data copy latency:\t\t{(result["infer_time_core_ms"] - result["infer_time_subgraph_ms"]):.3f} ms')
            #
            # DDR measurements includes all reads and writes during inference, even if not related to inference
            if 'ddr_read_mb' in result:
                # tvmrt (AM62D): TIDL per-layer DDR, only measured when TIDL_RT_DEBUG>=2
                if result['ddr_transfer_mb'] is None:
                    print(f'\tDDR transfers per frame:\t\tN/A (not measured; needs TIDL_RT_DEBUG=2 with --debug_level 2)')
                else:
                    print(f'\tDDR transfers per frame:\t\t{result["ddr_transfer_mb"]:.3f} MB '
                          f'(read {result["ddr_read_mb"]:.3f} + write {result["ddr_write_mb"]:.3f}, TIDL layers only)')
                #
            else:
                print(f'\tDDR transfers per frame:\t\t{result["ddr_transfer_mb"]:.3f} MB')
            #
            if result.get('infer_cycles_total') is not None:
                print(f'\tC7x cycles per frame:\t\t\t{result["infer_cycles_total"]:,.0f}')
            #
        else:
            print(f'WARNING: cannot display benchmark data if the model is not run on the target processor / EVM')
            if result and result.get('infer_cycles_total') is not None:
                # host emulation: cycle counts only, no time
                print(f'\tC7x cycles per frame (host emulation):\t{result["infer_cycles_total"]:,.0f}')
            #
