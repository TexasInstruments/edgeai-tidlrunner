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
#   this software without written permission.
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
import json
import datetime
import traceback
from pathlib import Path

from ..settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from edgeai_tidlrunner.runner.common.pipelines.common_.compile_base import CompileModelBase
from edgeai_tidlrunner.runner.common.settings.constants import TaskType
from edgeai_tidlrunner.runner.lm.utils.pipeline_configs import PipelineConfigResolver

# Parent of lmevaluate_/ and lmdemo_/ — add to sys.path so both are importable as packages
_LM_BACKENDS_DIR = str(Path(__file__).parent)
_LM_TASK_TYPES   = (TaskType.TASK_TYPE_LLM, TaskType.TASK_TYPE_VLM)

# ── ARGS_DICT ─────────────────────────────────────────────────────────────────
# lm_pipeline_config: explicit path to pipeline_config.json (overrides auto-resolution)
# lm_tasks / lm_batch_size / lm_limit / lm_num_fewshot: evaluation parameters
# All other lm_* args are kept for backward-compat with existing YAML configs.
_LM_ARGS_EXTRA = {
    'lm_pipeline_config':  {'dest': 'session.lm_pipeline_config', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'explicit path to pipeline_config.json (auto-resolved if null)'},
    'lm_type':             {'dest': 'session.lm_type', 'default': 'llm', 'type': str, 'metavar': 'value',
                             'help': "language model type: 'llm' (text only) or 'vlm' (vision-language)"},
    'lm_max_length':       {'dest': 'session.lm_max_length', 'default': 4096, 'type': int, 'metavar': 'value',
                             'help': 'maximum context length in tokens'},
    'lm_max_gen_toks':     {'dest': 'session.lm_max_gen_toks', 'default': 256, 'type': int, 'metavar': 'value',
                             'help': 'max new tokens for generative tasks (gsm8k, humaneval)'},
    'lm_max_new_tokens':   {'dest': 'session.lm_max_new_tokens', 'default': 512, 'type': int, 'metavar': 'value',
                             'help': 'max new tokens per VLM response'},
    # Evaluation
    'lm_tasks':            {'dest': 'common.lm_tasks', 'default': 'mmlu', 'type': str, 'metavar': 'value',
                             'help': 'comma-separated lm_eval task names (LLM) or lmms_eval task names (VLM)'},
    'lm_num_fewshot':      {'dest': 'common.lm_num_fewshot', 'default': None, 'type': int, 'metavar': 'value',
                             'help': 'few-shot examples (null = task default)'},
    'lm_limit':            {'dest': 'common.lm_limit', 'default': None, 'type': float, 'metavar': 'value',
                             'help': 'sample cap: integer = absolute count, float < 1.0 = fraction'},
    'lm_batch_size':       {'dest': 'common.lm_batch_size', 'default': 16, 'type': int, 'metavar': 'value',
                             'help': 'batch size for lm_eval / lmms_eval'},
    'lm_bootstrap_iters':  {'dest': 'common.lm_bootstrap_iters', 'default': 0, 'type': int, 'metavar': 'value',
                             'help': 'bootstrap iterations for stderr (0 = skip)'},
    'lm_log_samples':      {'dest': 'common.lm_log_samples', 'default': False, 'type': str, 'metavar': 'value',
                             'help': 'save per-sample outputs in results JSON'},
    'lm_allow_code_eval':  {'dest': 'common.lm_allow_code_eval', 'default': False, 'type': str, 'metavar': 'value',
                             'help': 'allow code evaluation tasks (humaneval/mbpp)'},
    'lm_verbosity':        {'dest': 'common.lm_verbosity', 'default': 'INFO', 'type': str, 'metavar': 'value',
                             'help': 'logging verbosity: DEBUG | INFO | WARNING | ERROR'},
}

SETTINGS_DEFAULT['commands.lmevaluate'] = SETTINGS_DEFAULT['commands.lmevaluate'] | _LM_ARGS_EXTRA
COPY_SETTINGS_DEFAULT['commands.lmevaluate'] = COPY_SETTINGS_DEFAULT['commands.lmevaluate']


class LMEvaluate(CompileModelBase):
    """Pipeline for LLM and VLM accuracy evaluation.

    Activated when ``task_type`` is ``'llm'`` or ``'vlm'``.  Uses
    ``UnifiedInference`` (from lmdemo_/) as the inference engine so all model
    loading, KV-cache, and provider selection are handled in one place.

    The pipeline_config.json is resolved via PipelineConfigResolver:
      1. Explicit ``session.lm_pipeline_config`` in YAML
      2. Central store at runner/lm/blocks/pipeline_configs/<model_type>.json
      3. pipeline_config.json in the model directory
      4. Auto-generated from the model's ONNX file structure

    LLM YAML config example::

        task_type: llm
        session:
          model_path: /path/to/llm/model.onnx   # or model dir
          lm_tasks: arc_easy
          lm_batch_size: 64

    VLM YAML config example::

        task_type: vlm
        session:
          model_path: /path/to/vlm/model_dir/
          lm_tasks: mme
          lm_batch_size: 1
    """

    ARGS_DICT = SETTINGS_DEFAULT['commands.lmevaluate']
    COPY_ARGS  = COPY_SETTINGS_DEFAULT['commands.lmevaluate']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lm_skip = False

    def _prepare(self):
        if self.kwargs.get('common.task_type') not in _LM_TASK_TYPES:
            self._lm_skip = True
            return

        common_kwargs = self.settings[self.common_prefix]
        if common_kwargs.get('incremental') and os.path.exists(
            os.path.join(self.run_dir, 'result.yaml')
        ):
            print('INFO: incremental=True AND result.yaml exists — skipping LM evaluation.')
            self._lm_skip = True
            return

        os.makedirs(self.run_dir, exist_ok=True)
        self.result_yaml = os.path.join(self.run_dir, 'result.yaml')

    def _run(self):
        if self._lm_skip:
            return

        task_type = self.kwargs.get('common.task_type')
        if task_type not in _LM_TASK_TYPES:
            return

        # Make lmevaluate_ importable (onnx_lm_eval, ti_llm_benchmark, etc.)
        if _LM_BACKENDS_DIR not in sys.path:
            sys.path.insert(0, _LM_BACKENDS_DIR)

        session_kwargs = self.settings[self.session_prefix]
        common_kwargs  = self.settings[self.common_prefix]

        # ── Step 1: resolve model directory and pipeline config ──────────────
        model_dir = Path(self.model_source)
        if model_dir.is_file():
            model_dir = model_dir.parent

        pipeline_config_path = PipelineConfigResolver.resolve(
            model_dir,
            explicit_path=session_kwargs.get('lm_pipeline_config'),
        )
        print(f'INFO: LM evaluation  task_type={task_type}  '
              f'model={model_dir.name}  config={Path(pipeline_config_path).name}')

        # ── Step 2: parse common evaluation settings ─────────────────────────
        tasks_str       = common_kwargs.get('lm_tasks', 'mmlu')
        task_list       = [t.strip() for t in tasks_str.split(',') if t.strip()]

        # Append _{tasks_name} to run_dir so results are saved in a
        # directory that reflects the evaluated task(s), e.g.
        #   work_dirs/evaluate/llm/llm-487b9104_x_mobius_gemma-2-2b_llm_mmlu
        tasks_name = '_'.join(task_list)
        if tasks_name:
            new_run_dir = f"{self.run_dir.rstrip(os.sep)}_{tasks_name}"
            if new_run_dir != self.run_dir:
                os.makedirs(os.path.dirname(new_run_dir), exist_ok=True)
                if os.path.exists(self.run_dir) and not os.path.exists(new_run_dir):
                    os.rename(self.run_dir, new_run_dir)
                os.makedirs(new_run_dir, exist_ok=True)
                self.run_dir = new_run_dir
                self.result_yaml = os.path.join(self.run_dir, 'result.yaml')
        batch_size      = int(common_kwargs.get('lm_batch_size', 16))
        limit           = common_kwargs.get('lm_limit', None)
        num_fewshot     = common_kwargs.get('lm_num_fewshot', None)
        bootstrap_iters = int(common_kwargs.get('lm_bootstrap_iters', 0))
        log_samples     = bool(common_kwargs.get('lm_log_samples', False))
        allow_code_eval = bool(common_kwargs.get('lm_allow_code_eval', False))
        max_length      = int(session_kwargs.get('lm_max_length', 4096))
        max_gen_toks    = int(session_kwargs.get('lm_max_gen_toks', 256))
        max_new_tokens  = int(session_kwargs.get('lm_max_new_tokens', 512))

        try:
            if task_type == TaskType.TASK_TYPE_VLM:
                result = self._run_vlm(
                    pipeline_config_path=pipeline_config_path,
                    model_dir=str(model_dir),
                    task_list=task_list,
                    batch_size=batch_size,
                    limit=limit,
                    max_new_tokens=max_new_tokens,
                    log_samples=log_samples,
                )
            else:
                result = self._run_llm(
                    pipeline_config_path=pipeline_config_path,
                    model_dir=str(model_dir),
                    task_list=task_list,
                    batch_size=batch_size,
                    limit=limit,
                    num_fewshot=num_fewshot,
                    bootstrap_iters=bootstrap_iters,
                    log_samples=log_samples,
                    allow_code_eval=allow_code_eval,
                    max_length=max_length,
                    max_gen_toks=max_gen_toks,
                )
        except Exception as e:
            print(f'ERROR: LM evaluation failed: {e}')
            traceback.print_exc()
            return

        if result:
            self.settings['result'] = result
            self._write_params(self.settings, self.result_yaml)
            print(f'INFO: results written to {self.result_yaml}')
        return result

    # Override _write_params from CompileModelBase since LMEvaluate doesn't use
    # a traditional session (it uses UnifiedInference/OnnxLMEval instead)
    def _write_params(self, settings, filename, param_template=None, cleanup_paths=False):
        # LMEvaluate doesn't create a session, so skip the session input/output details
        # Just call the grandparent's (CommonPipelineBase) version
        from edgeai_tidlrunner.runner.common.pipelines.common_.common_base import CommonPipelineBase
        CommonPipelineBase._write_params(self, settings, filename, param_template=param_template)

    # ── LLM evaluation via lm-evaluation-harness ─────────────────────────────

    def _run_llm(
        self,
        pipeline_config_path: str,
        model_dir: str,
        task_list: list,
        batch_size: int,
        limit,
        num_fewshot,
        bootstrap_iters: int,
        log_samples: bool,
        allow_code_eval: bool,
        max_length: int,
        max_gen_toks: int,
    ) -> dict:
        try:
            import lm_eval
        except ImportError:
            raise ImportError('lm_eval not found. Install: pip install lm_eval')

        from lmevaluate_.onnx_lm_eval import OnnxLMEval

        # Code eval tasks require HF_ALLOW_CODE_EVAL=1
        _CODE_TASKS = {'humaneval', 'mbpp', 'mbpp_plus', 'humaneval_plus'}
        needs_code = allow_code_eval or any(
            t.lower() in _CODE_TASKS or t.lower().startswith('humaneval')
            for t in task_list
        )
        if needs_code and os.environ.get('HF_ALLOW_CODE_EVAL') != '1':
            os.environ['HF_ALLOW_CODE_EVAL'] = '1'

        lm = OnnxLMEval(
            pipeline_config_path=pipeline_config_path,
            model_dir=model_dir,
            batch_size=batch_size,
            max_length=max_length,
            max_gen_toks=max_gen_toks,
        )

        print(f'INFO: running lm_eval  tasks={task_list}  num_fewshot={num_fewshot}  limit={limit}')
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=task_list,
            num_fewshot=num_fewshot,
            limit=limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=log_samples,
            confirm_run_unsafe_code=needs_code,
        )
        if results is None:
            return {}

        # Save full results JSON
        now_iso = datetime.datetime.utcnow().isoformat() + 'Z'
        results_json = os.path.join(self.run_dir, 'results_lm_eval.json')
        with open(results_json, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        # Flatten accuracy metrics into result dict for result.yaml
        result = {
            'task_type': 'llm',
            'model': model_dir,
            'tasks': ','.join(task_list),
            'num_fewshot': num_fewshot,
            'timestamp_utc': now_iso,
        }
        for task_name, metrics in sorted(results.get('results', {}).items()):
            acc = metrics.get('acc,none') or metrics.get('acc_norm,none') or metrics.get('acc')
            if acc is not None:
                result[f'{task_name}_acc'] = round(float(acc), 6)
                print(f'  {task_name:<50}  acc = {acc:.4f}')
            for k, v in metrics.items():
                if k not in ('acc,none', 'acc_norm,none', 'alias') and isinstance(v, float):
                    result[f'{task_name}_{k.replace(",none", "")}'] = round(v, 6)
        return result

    # ── VLM evaluation via lmms-eval ─────────────────────────────────────────

    def _run_vlm(
        self,
        pipeline_config_path: str,
        model_dir: str,
        task_list: list,
        batch_size: int,
        limit,
        max_new_tokens: int,
        log_samples: bool,
    ) -> dict:
        try:
            from lmms_eval import evaluator
        except ImportError:
            raise ImportError('lmms_eval not found. Install: pip install lmms_eval')

        from lmevaluate_.onnx_lm_eval import OnnxVLMEval

        # Pass the model instance directly — lmms_eval.simple_evaluate() accepts
        # Union[str, LM]; model_args is ignored when an instance is provided.
        lm = OnnxVLMEval(
            pipeline_config_path=pipeline_config_path,
            model_dir=model_dir,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

        print(f'INFO: running lmms_eval  tasks={task_list}  limit={limit}')
        results = evaluator.simple_evaluate(
            model=lm,
            tasks=task_list,
            limit=limit,
            log_samples=log_samples,
        )
        if results is None:
            return {}

        now_iso = datetime.datetime.utcnow().isoformat() + 'Z'
        results_json = os.path.join(self.run_dir, 'results_lmms_eval.json')
        with open(results_json, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        result = {
            'task_type': 'vlm',
            'model': model_dir,
            'tasks': ','.join(task_list),
            'timestamp_utc': now_iso,
        }
        for task_name, metrics in sorted(results.get('results', {}).items()):
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    result[f'{task_name}_{k}'] = round(float(v), 6)
        return result
