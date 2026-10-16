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


import argparse

from ....rtwrapper.options import enumerations, options_default
from ....rtwrapper.core import presets
from .. import utils


class CaptureLogModes:
    CAPTURE_LOG_MODE_OFF = False  # only to screen
    CAPTURE_LOG_MODE_ON = True    # only to file
    CAPTURE_LOG_MODE_TEE = 'tee'  # to screen and to file - not working
    CAPTURE_LOG_MODE_ADAPTIVE = 'adaptive'  # True if there are multiple models in parallel, otherwise tee


class SettingsBaseDefaults:
    NUM_PARALLEL_PROCESSES = 8
    CAPTURE_LOG_MODE = CaptureLogModes.CAPTURE_LOG_MODE_ADAPTIVE
    CAPTURE_LOG_FILE = 'run.log'



SETTING_PIPELINE_RUNNER_ARGS_BASE = {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'command', 'help': 'command to run (compile, infer, etc.)'},
    # --config is a short alias for --config_path (mirrors lm_eval / vlm_eval convention).
    # SUPPRESS default means the key is absent from kwargs unless --config is explicitly given
    'config':                   {'default': argparse.SUPPRESS, 'type': str, 'metavar': 'value', 'help': 'alias for --config_path'},
    'capture_log':              {'dest': 'common.capture_log', 'default': SettingsBaseDefaults.CAPTURE_LOG_MODE, 'type': utils.str_or_none_or_bool, 'metavar': 'value', 'help': 'capture log mode (True, False, adaptive)'},
    'parallel_processes':       {'dest': 'common.parallel_processes', 'default': SettingsBaseDefaults.NUM_PARALLEL_PROCESSES, 'type': int, 'metavar': 'value', 'help': 'number of parallel processes to use'},
    'parallel_devices':         {'dest': 'common.parallel_devices', 'default': None, 'type': int, 'metavar': 'value', 'help': 'number of parallel gpu devices to use for compilation (used only if gpu based tidl-tools is installed)'},
    'target_machine':           {'dest': 'session.target_machine', 'default': presets.TargetMachineType.TARGET_MACHINE_PC_EMULATION, 'type': str, 'metavar': 'value', 'choices': utils.enum_to_list(enumerations.TargetMachineType), 'help': 'target machine for running the inference (pc, evm)'},
    # don't add choices here as different commands have different choices - eg. report has an additional NONE choice
    'target_device':            {'dest': 'session.target_device', 'default': presets.TargetDeviceType.TARGET_DEVICE_AM62A, 'type': str, 'metavar': 'value', 'help': 'target device for inference (AM62A, AM69A, etc.)'},
}


SETTING_PIPELINE_RUNNER_ARGS_DICT = SETTING_PIPELINE_RUNNER_ARGS_BASE | {
    'log_file':                 {'dest': 'common.log_file', 'default': SettingsBaseDefaults.CAPTURE_LOG_FILE, 'type': str, 'metavar': 'value'},
}


RUNTIME_SETTINGS_DEFAULT = {
    # whether to run the inference on TIDL or on ARM without TIDL
    # True: with TIDL
    # False: No TIDL
    'tidl_offload': True,

    'target_device': presets.TargetDeviceType.TARGET_DEVICE_DEFAULT_,
    'target_machine': presets.TargetMachineType.TARGET_MACHINE_PC_EMULATION,
    'target_device_preset': True,

    'runtime_options': options_default.RUNTIME_OPTIONS_DEFAULT
}


##########################################################################
# this is where the command args are kept in a way argparse understands it
# for more information, see settings_default.py
SETTINGS_DEFAULT = {}
COPY_SETTINGS_DEFAULT = {}

SETTINGS_DEFAULT['common.basic'] = SETTING_PIPELINE_RUNNER_ARGS_DICT | {
    'pipeline_type': {'dest': 'common.pipeline_type', 'default': None, 'type': str, 'metavar': 'value', 'help': 'type of pipeline to run'},
    'verbose':       {'dest': 'common.verbose', 'default': 0, 'type': int, 'metavar': 'value', 'help': 'verbosity level'},
}

COPY_SETTINGS_DEFAULT['common.basic'] = {}
