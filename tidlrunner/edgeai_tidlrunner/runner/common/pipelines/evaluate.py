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
import traceback

from edgeai_tidlrunner import rtwrapper
from edgeai_tidlrunner.rtwrapper.core import presets

from ...common import utils
from ..settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from ..settings.constants import TaskType
from ..blocks import postprocess
from ..blocks import dataloaders
from ..blocks import sessions
from . import infer

_LM_TASK_TYPES = (TaskType.TASK_TYPE_LLM, TaskType.TASK_TYPE_VLM, TaskType.TASK_TYPE_VLA)


class InferEvaluate(infer.InferModel):
    ARGS_DICT=SETTINGS_DEFAULT['commands.evaluate']
    COPY_ARGS=COPY_SETTINGS_DEFAULT['commands.evaluate']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _prepare(self):
        # LMEvaluate handles LLM/VLM; skip the whole vision prepare/session/dataloader setup
        if self.kwargs.get('common.task_type', None) in _LM_TASK_TYPES:
            return
        super()._prepare()

    def _run(self):
        # LMEvaluate handles LLM/VLM task types; skip here to avoid running vision inference on LM models
        task_type = self.kwargs.get('common.task_type', None)
        if task_type in _LM_TASK_TYPES:
            return

        print(f'INFO: starting model accuracy evaluation')
        common_kwargs = self.settings[self.common_prefix]
        if common_kwargs['incremental']:
            if os.path.exists(self.result_yaml):
                print(f'INFO: incremental={common_kwargs["incremental"]} AND result.yaml exists: {self.result_yaml}')
                print(f'INFO: skipping infer/evaluate. o re-run, delete the result.yaml file OR set incremental to False')
                return
            #
        #

        start_frame = common_kwargs.get('start_frame', 0)
        if start_frame != 0:
            print(f'WARNING: given start_frame={start_frame}, start_frame != 0 is not yet supported for accuracy evaluation - accuracy may be incorrect.')

        outputs = super()._run()
        run_data = self.get_run_data()

        # now calculate the accuracy
        evaluate_method = getattr(self.dataloader, 'evaluate', None)
        if not evaluate_method:
            print(f'WARNING: dataloader {self.dataloader.__class__.__name__} does not have evaluate method, skipping accuracy calculation')
            return self.settings['result']
        #
        metric_kwargs = self.settings.get('metric', dict())
        if isinstance(self.pipeline_config, dict):
            metric_kwargs['task_name'] = self.pipeline_config.get('task_name', {})
            metric_kwargs['dataset_category'] = self.pipeline_config.get('dataset_category', {})
        #
        try:
            accuracy = evaluate_method(run_data, **metric_kwargs)
            print(f'INFO: Accuracy - {accuracy}')
            self.settings['result'].update(accuracy)
            self._write_params(self.settings, os.path.join(self.run_dir,'result.yaml'), cleanup_paths=True)
            return self.settings['result']
        except Exception as e:
            print(f'ERROR: exception occurred during accuracy evaluation of {self.dataloader.__class__.__name__}: \n{e}')
            traceback.print_exc()
            return self.settings['result']


    
