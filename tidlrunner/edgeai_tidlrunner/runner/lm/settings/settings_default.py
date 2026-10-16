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
from ...common.settings import constants
from ...common.settings.constants import presets
from ...common import utils
from ...common.bases import settings_base
from ...common.settings.settings_help import register_help
from ...common.settings.settings_default import RUNTIME_SETTINGS_DEFAULT, SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT


##########################################################################
# accuracy requires label_path as well
SETTINGS_DEFAULT['commands.lmevaluate'] = SETTINGS_DEFAULT['commands.evaluate'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'lmevaluate', 'help': 'run lmevaluate command'},
}

register_help(
    section='command',
    name='lmevaluate',
    description='Evaluate model accuracy against ground truth labels'
)(SETTINGS_DEFAULT['commands.lmevaluate'])

COPY_SETTINGS_DEFAULT['commands.lmevaluate'] = COPY_SETTINGS_DEFAULT['commands.evaluate'] | {   
}


##########################################################################
# accuracy requires label_path as well
SETTINGS_DEFAULT['commands.lmdemo'] = SETTINGS_DEFAULT['commands.evaluate'] | {
    'command': {'default': None, 'type': str, '_positional':True, 'metavar': 'lmdemo', 'help': 'run lmdemo server'},
}

register_help(
    section='command',
    name='lmdemo',
    description='Run LM Demo with Python Server'
)(SETTINGS_DEFAULT['commands.lmdemo'])

COPY_SETTINGS_DEFAULT['commands.lmdemo'] = COPY_SETTINGS_DEFAULT['commands.evaluate'] | {   
}


