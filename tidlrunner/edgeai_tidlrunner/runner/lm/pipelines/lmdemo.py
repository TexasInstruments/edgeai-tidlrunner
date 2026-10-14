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
import traceback
from pathlib import Path

from edgeai_tidlrunner.runner.common.pipelines.common_.common_base import CommonPipelineBase
from edgeai_tidlrunner.runner.common.settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from edgeai_tidlrunner.runner.common.settings.constants import TaskType

# Directory that contains unified_inference.py and demo_server.py
_LM_BACKENDS_DIR = str(Path(__file__).parent / 'lmdemo_')

_LM_TASK_TYPES = (TaskType.TASK_TYPE_LLM, TaskType.TASK_TYPE_VLM)

# Demo-specific args merged on top of commands.evaluate
_LM_DEMO_ARGS_EXTRA = {
    'lm_type': {
        'dest': 'session.lm_type', 'default': 'llm', 'type': str, 'metavar': 'value',
        'help': "language model type: 'llm' (text only) or 'vlm' (vision-language)",
    },
    'lm_host': {
        'dest': 'session.lm_host', 'default': '0.0.0.0', 'type': str, 'metavar': 'value',
        'help': "server bind address (default: 0.0.0.0 — all interfaces)",
    },
    'lm_port': {
        'dest': 'session.lm_port', 'default': 8080, 'type': int, 'metavar': 'value',
        'help': 'HTTP server port (default: 8080)',
    },
    'lm_infer_config': {
        'dest': 'session.lm_infer_config', 'default': None, 'type': str, 'metavar': 'value',
        'help': (
            'explicit path to infer_config.json for UnifiedInference. '
            'If not set, auto-detected from the session.model_path directory.'
        ),
    },
}

SETTINGS_DEFAULT['commands.lmdemo'] = SETTINGS_DEFAULT['commands.evaluate'] | _LM_DEMO_ARGS_EXTRA
COPY_SETTINGS_DEFAULT['commands.lmdemo'] = COPY_SETTINGS_DEFAULT['commands.evaluate']


class LMDemo(CommonPipelineBase):
    """Pipeline that launches an interactive HTTP demo server for LLM/VLM models.

    Integrates `UnifiedInference` (from `lmdemo_/unified_inference.py`) with a
    lightweight HTTP server so users can chat with a model via a web browser.
    Activated when ``task_type`` is ``'llm'`` or ``'vlm'``.

    The server blocks until Ctrl+C — it is the only pipeline in the ``demo``
    command so nothing runs after it.

    LLM YAML example::

        task_type: llm
        session:
          # Point model_path at the directory that contains infer_config.json,
          # or set lm_infer_config explicitly.
          # Generate infer_config.json with: python .refer_demo/generate_infer_config.py
          model_path: /path/to/llm/model_dir
          lm_type: llm
          lm_port: 8080

    VLM YAML example::

        task_type: vlm
        session:
          model_path: /path/to/vlm/model_dir
          lm_type: vlm
          lm_port: 8001
    """

    ARGS_DICT = SETTINGS_DEFAULT['commands.lmdemo']
    COPY_ARGS  = COPY_SETTINGS_DEFAULT['commands.lmdemo']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._demo_skip = False
        self._infer_config_path = None

    def _prepare(self):
        task_type = self.kwargs.get('common.task_type', None)
        if task_type not in _LM_TASK_TYPES:
            self._demo_skip = True
            return

        session_kwargs = self.settings[self.session_prefix]

        # 1. Explicit lm_infer_config takes priority.
        infer_config = session_kwargs.get('lm_infer_config', None)

        # 2. Auto-detect from model_path directory.
        if not infer_config:
            model_path = str(self.model_source)
            model_dir = Path(model_path)
            if model_dir.is_file():
                model_dir = model_dir.parent

            # Support both flat layout (infer_config.json at root) and
            # split layout used by EdgeLLM (llm/infer_config.json).
            for candidate in (
                model_dir / 'infer_config.json',
                model_dir / 'llm' / 'infer_config.json',
            ):
                if candidate.exists():
                    infer_config = str(candidate)
                    break

        if not infer_config:
            raise FileNotFoundError(
                f"Could not find infer_config.json in {self.model_source}. "
                "Set session.lm_infer_config explicitly, or generate the file with: "
                "python .refer_demo/generate_infer_config.py --model_dir <dir>"
            )

        self._infer_config_path = infer_config
        os.makedirs(self.run_dir, exist_ok=True)

    def _run(self):
        if self._demo_skip:
            return

        # Make lmdemo_ importable
        if _LM_BACKENDS_DIR not in sys.path:
            sys.path.insert(0, _LM_BACKENDS_DIR)

        session_kwargs = self.settings[self.session_prefix]
        lm_type = session_kwargs.get('lm_type', 'llm')
        host    = session_kwargs.get('lm_host', '0.0.0.0')
        port    = int(session_kwargs.get('lm_port', 8080))

        print(f'INFO: starting LM demo server  lm_type={lm_type}  '
              f'config={self._infer_config_path}')

        try:
            from edgeai_tidlrunner.runner.lm.pipelines.lmdemo_.demo_server import DemoServer
        except ImportError:
            # Fallback: import directly from the backends dir on sys.path
            from demo_server import DemoServer  # noqa: PLC0415

        try:
            server = DemoServer(
                host=host,
                port=port,
                infer_config_path=self._infer_config_path,
                lm_type=lm_type,
            )
            server.run()
        except Exception as e:
            print(f'ERROR: LM demo server failed: {e}')
            traceback.print_exc()
