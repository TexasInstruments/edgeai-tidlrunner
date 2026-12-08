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


from . import common, lm
from .interfaces import *


target_modules = [
    common,
    # lm
]


def get_command_pipelines(**kwargs):
    all_pipelines = dict()
    for t in target_modules:
        all_pipelines = all_pipelines | t.get_command_pipelines()

    return all_pipelines


def get_command_names(**kwargs):
    all_pipelines = get_command_pipelines(**kwargs)
    return list(all_pipelines.keys())


def get_pipeline(pipeline_name):
    command_pipelines_dict = get_command_pipelines()
    supported_pipeline_names = list(command_pipelines_dict.keys())
    assert pipeline_name in supported_pipeline_names, f'ERROR: invalid pipeline name: {pipeline_name} - must be one of {supported_pipeline_names}'
    for t in target_modules:
        t_pipelines = t.get_command_pipelines()
        if pipeline_name in t_pipelines:
            return t.get_pipeline(pipeline_name)

    return None


def get_command_modules(**kwargs):
    all_modules = dict()
    for t in target_modules:
        all_modules = all_modules | t.get_command_modules()

    return all_modules

