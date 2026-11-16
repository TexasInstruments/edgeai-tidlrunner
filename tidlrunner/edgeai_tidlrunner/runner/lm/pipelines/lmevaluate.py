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
import yaml
from pathlib import Path

from ..settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from edgeai_tidlrunner.runner.common.pipelines.common_.compile_base import CompileModelBase
from edgeai_tidlrunner.runner.common.settings.constants import TaskType
from edgeai_tidlrunner.runner.lm.utils.pipeline_configs import PipelineConfigResolver

# Parent of lmevaluate_/ and lmdemo_/ — add to sys.path so both are importable as packages
_LM_BACKENDS_DIR = str(Path(__file__).parent)
_LM_TASK_TYPES   = (TaskType.TASK_TYPE_LLM, TaskType.TASK_TYPE_VLM, TaskType.TASK_TYPE_VLA)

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
    # VLA (vla_eval)
    'lm_vla_config':       {'dest': 'session.lm_vla_config', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'path to a vla_eval config YAML (built from lm_tasks if null)'},
    'lm_vla_ol_dataset':   {'dest': 'session.lm_vla_ol_dataset', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'path to a LeRobot LIBERO dataset: replay its demonstrations (no simulator) '
                                     'and report action MSE/MAE instead of success rate (ignored if lm_vla_config is given)'},
    'lm_send_state':       {'dest': 'session.lm_send_state', 'default': True, 'type': str, 'metavar': 'value',
                             'help': 'send proprioceptive state to the VLA model'},
    'lm_record_video':     {'dest': 'session.lm_record_video', 'default': False, 'type': str, 'metavar': 'value',
                             'help': 'save per-episode mp4 videos (VLA only; ignored if lm_vla_config is given)'},
    'lm_execution_horizon': {'dest': 'session.lm_execution_horizon', 'default': 16, 'type': int, 'metavar': 'value',
                             'help': 'actions executed from each chunk before re-planning (<= chunk_size)'},
    # Evaluation
    'lm_tasks':            {'dest': 'common.lm_tasks', 'default': 'mmlu', 'type': str, 'metavar': 'value',
                             'help': 'comma-separated lm_eval task names (LLM) or lmms_eval task names (VLM)'},
    'lm_num_fewshot':      {'dest': 'common.lm_num_fewshot', 'default': None, 'type': int, 'metavar': 'value',
                             'help': 'few-shot examples (null = task default)'},
    'lm_limit':            {'dest': 'common.lm_limit', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'sample cap: integer = absolute count, float < 1.0 = fraction. '
                                     'VLA: "episodes_per_task" or "episodes_per_task,max_tasks"'},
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

    Result layout (per model)::

        work_dirs/evaluate/{task_type}/                    # {task_type} -> llm/ or vlm/
          {model_run_dir}/                                 # stable per-model dir (no task suffix)
            result.yaml                                    # aggregate: latest non-empty run, metrics only
            run_config.yaml                                # aggregate: latest non-empty run, full settings
            runs/
              run_20261022_153000/                         # one dir per non-empty invocation
                result.yaml                                # per-run flattened metrics (all tasks)
                run_config.yaml                            # per-run full settings (incl. result section)
                results_lm_eval.json                       # raw lm_eval output  (LLM)
                results_lmms_eval.json                     # raw lmms_eval output (VLM)

    Empty runs (no metrics produced) are not saved.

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
        self.run_config_yaml = None

    def _prepare(self):
        if self.kwargs.get('common.task_type') not in _LM_TASK_TYPES:
            self._lm_skip = True
            return

        task_type = self.kwargs.get('common.task_type')

        # CommonPipelineBase does not substitute {task_type}; resolve it here so
        # work_path / run_dir templates like ./work_dirs/.../{task_type}/... resolve
        # to llm/ or vlm/ on disk instead of a literal "{task_type}" directory.
        if self.work_path:
            self.work_path = self.work_path.replace('{task_type}', task_type)
        self.run_dir = self.run_dir.replace('{task_type}', task_type)

        common_kwargs = self.settings[self.common_prefix]
        if common_kwargs.get('incremental') and os.path.exists(
            os.path.join(self.run_dir, 'result.yaml')
        ):
            print('INFO: incremental=True AND result.yaml exists — skipping LM evaluation.')
            self._lm_skip = True
            return

        os.makedirs(self.run_dir, exist_ok=True)
        self.result_yaml = os.path.join(self.run_dir, 'result.yaml')
        self.run_config_yaml = os.path.join(self.run_dir, 'run_config.yaml')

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

        batch_size      = int(common_kwargs.get('lm_batch_size', 16))
        limit           = common_kwargs.get('lm_limit', None)
        if limit is not None and task_type != TaskType.TASK_TYPE_VLA:
            limit = float(limit)
        num_fewshot     = common_kwargs.get('lm_num_fewshot', None)
        bootstrap_iters = int(common_kwargs.get('lm_bootstrap_iters', 0))
        log_samples     = bool(common_kwargs.get('lm_log_samples', False))
        allow_code_eval = bool(common_kwargs.get('lm_allow_code_eval', False))
        max_length      = int(session_kwargs.get('lm_max_length', 4096))
        max_gen_toks    = int(session_kwargs.get('lm_max_gen_toks', 256))
        max_new_tokens  = int(session_kwargs.get('lm_max_new_tokens', 512))

        try:
            if task_type == TaskType.TASK_TYPE_VLA:
                raw_results = self._run_vla(
                    pipeline_config_path=pipeline_config_path,
                    model_dir=str(model_dir),
                    task_list=task_list,
                    limit=limit,
                    vla_config=session_kwargs.get('lm_vla_config'),
                    open_loop_dataset=session_kwargs.get('lm_vla_ol_dataset'),
                    send_state=str(session_kwargs.get('lm_send_state', True)).lower() not in ('false', '0', 'no'),
                    execution_horizon=int(session_kwargs.get('lm_execution_horizon', 16)),
                    record_video=str(session_kwargs.get('lm_record_video', False)).lower() in ('true', '1', 'yes'),
                )
            elif task_type == TaskType.TASK_TYPE_VLM:
                raw_results = self._run_vlm(
                    pipeline_config_path=pipeline_config_path,
                    model_dir=str(model_dir),
                    task_list=task_list,
                    batch_size=batch_size,
                    limit=limit,
                    max_new_tokens=max_new_tokens,
                    log_samples=log_samples,
                )
            else:
                raw_results = self._run_llm(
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

        if not raw_results:
            # Empty run — do not save anything.
            print('INFO: LM evaluation produced no results — nothing to save.')
            return

        # ── Step 3: flatten metrics + save ──────────────────────────────────
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z')
        result = {
            'task_type': task_type,
            'model': str(model_dir),
            'tasks': ','.join(task_list),
            'timestamp_utc': now_iso,
            'run_dir': self.run_dir,
        }
        result.update(self._flatten_metrics(task_type, raw_results))

        self.settings['result'] = result
        self._save_results(result, raw_results, task_type)
        print(f'INFO: results written to {self.result_yaml}')
        return result

    # ── result saving ───────────────────────────────────────────────────────

    def _flatten_metrics(self, task_type, raw_results) -> dict:
        """Flatten the raw lm_eval / lmms_eval results into scalar metrics."""
        flat = {}
        if task_type == TaskType.TASK_TYPE_VLA:
            # raw_results: {'results': [BenchmarkResult, ...]} from vla_eval
            for bench in raw_results['results']:
                for t in bench.get('tasks', []):
                    key = f"{bench.get('benchmark', 'bench')}_{t.get('task')}"
                    if t.get('mean_success') is not None:
                        flat[f'{key}_success_rate'] = round(float(t['mean_success']), 6)
                    if t.get('avg_steps') is not None:
                        flat[f'{key}_mean_steps'] = round(float(t['avg_steps']), 6)
                    # open-loop benchmark: overall and per action group
                    for m in ('mse', 'mae'):
                        for k, v in t.items():
                            if (k == f'mean_{m}' or k.startswith(f'mean_{m}_')) and v is not None:
                                flat[f'{key}_{k[len("mean_"):]}'] = round(float(v), 6)
            return flat
        for task_name, metrics in sorted(raw_results.get('results', {}).items()):
            if task_type == TaskType.TASK_TYPE_VLM:
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        flat[f'{task_name}_{k}'] = round(float(v), 6)
            else:
                acc = metrics.get('acc,none') or metrics.get('acc_norm,none') or metrics.get('acc')
                if acc is not None:
                    flat[f'{task_name}_acc'] = round(float(acc), 6)
                    print(f'  {task_name:<50}  acc = {acc:.4f}')
                for k, v in metrics.items():
                    if k not in ('acc,none', 'acc_norm,none', 'alias') and isinstance(v, float):
                        flat[f'{task_name}_{k.replace(",none", "")}'] = round(v, 6)
        return flat

    def _save_results(self, result, raw_results, task_type) -> None:
        """Save a non-empty run.

        Creates ``runs/run_<utc-datetime>/`` with the per-run files and
        (re)writes the model-level aggregate files:

          - ``result.yaml`` — only the flattened result metrics (the
            ``result`` section).
          - ``run_config.yaml`` — the full settings dict, including the
            ``result`` section (i.e. everything that used to live in
            result.yaml).

        Empty runs are never saved.
        """
        runs_dir = os.path.join(self.run_dir, 'runs')
        run_dt = datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        run_dt_dir = os.path.join(runs_dir, f'run_{run_dt}')
        os.makedirs(run_dt_dir, exist_ok=True)

        # Raw lm_eval / lmms_eval output for this run.
        raw_name = {TaskType.TASK_TYPE_VLM: 'results_lmms_eval.json',
                    TaskType.TASK_TYPE_VLA: 'results_vla_eval.json'}.get(task_type, 'results_lm_eval.json')
        raw_path = os.path.join(run_dt_dir, raw_name)
        with open(raw_path, 'w') as f:
            json.dump(raw_results, f, indent=2, default=str)

        # Per-run result.yaml (only the flattened metrics).
        run_result_yaml = os.path.join(run_dt_dir, 'result.yaml')
        self._write_yaml(result, run_result_yaml)

        # Per-run run_config.yaml (full settings, including the result section).
        run_config_yaml = os.path.join(run_dt_dir, 'run_config.yaml')
        self._write_yaml(self.settings, run_config_yaml)

        # Model-level aggregate result.yaml (latest non-empty run, metrics only).
        self._write_yaml(result, self.result_yaml)

        # Model-level aggregate run_config.yaml (latest non-empty run, full settings).
        self._write_yaml(self.settings, self.run_config_yaml)

        print(f'INFO: run saved to {run_dt_dir}')

    def _write_yaml(self, data, filename) -> None:
        with open(filename, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    # Override _write_params from CompileModelBase since LMEvaluate doesn't use
    # a traditional session (it uses UnifiedInference/OnnxLMEval instead)
    def _write_params(self, settings, filename, param_template=None, cleanup_paths=False):
        # cleanup_paths is not applicable to LM evaluation (no session input/output
        # details to clean up); kept for interface compatibility with the base class.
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
            from lm_eval.tasks import TaskManager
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
        CUSTOM_TASK_DIR  = str(Path(__file__).parent / 'lmevaluate_' / 'tasks')  # custom lm_eval task YAMLs
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=task_list,
            task_manager=TaskManager(include_path=CUSTOM_TASK_DIR),
            num_fewshot=num_fewshot,
            limit=limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=log_samples,
            confirm_run_unsafe_code=needs_code,
        )
        return results if results is not None else {}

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
        return results if results is not None else {}

    # ── VLA evaluation via vla-eval ──────────────────────────────────────────

    def _run_vla(
        self,
        pipeline_config_path: str,
        model_dir: str,
        task_list: list,
        limit,
        vla_config,
        open_loop_dataset,
        send_state: bool,
        execution_horizon: int,
        record_video: bool = False,
    ) -> dict:
        try:
            from vla_eval.api import evaluate
        except ImportError:
            raise ImportError('vla_eval not found. Install: pip install vla-eval')

        from lmevaluate_.onnx_vla_eval import OnnxVLAEval

        if vla_config:
            config = yaml.safe_load(Path(vla_config).read_text())
        else:
            # one LIBERO benchmark entry per suite name in lm_tasks (e.g. libero_spatial)
            if open_loop_dataset:
                config = {'benchmarks': [{
                    'benchmark': 'lmevaluate_.onnx_vla_ol_benchmark:OnnxVLAOpenLoopBenchmark',
                    'mode': 'sync',
                    'subname': t.replace('libero_', ''),
                    'params': {'dataset_path': open_loop_dataset, 'suite': t, 'send_state': send_state,
                               'send_wrist_image': True},
                } for t in task_list]}
            else:
                config = {'benchmarks': [{
                    'benchmark': 'vla_eval.benchmarks.libero:LIBEROBenchmark',
                    'mode': 'sync',
                    'subname': t.replace('libero_', ''),
                    'recording': {'record_video': record_video, 'video_fps': 20},
                    'params': {'suite': t, 'seed': 7, 'send_state': send_state,
                               'send_wrist_image': True, 'quat_no_antipodal': True},
                } for t in task_list]}

        # lm_limit: "episodes_per_task" or "episodes_per_task,max_tasks"
        overrides = {}
        if limit not in (None, ''):
            parts = [p.strip() for p in str(limit).split(',')]
            overrides['episodes_per_task'] = int(float(parts[0]))
            if len(parts) > 1 and parts[1]:
                overrides['max_tasks'] = int(float(parts[1]))
        overrides = overrides or None

        server = OnnxVLAEval(
            pipeline_config_path=pipeline_config_path,
            model_dir=model_dir,
            execution_horizon=execution_horizon,
            send_state=send_state,
        )
        print(f'INFO: running vla_eval  benchmarks={[b.get("subname") for b in config["benchmarks"]]}  '
              f'limit(episodes_per_task[,max_tasks])={limit}')
        if open_loop_dataset:
            # the built-in table prints a success rate, which an open-loop run does not have
            from vla_eval.results.collector import ResultCollector
            print_summary = ResultCollector.print_summary
            ResultCollector.print_summary = lambda self: None
            try:
                results = evaluate(server, config, output_dir=self.run_dir, benchmark_overrides=overrides)
            finally:
                ResultCollector.print_summary = print_summary
            self._print_vla_open_loop_summary(results)
        else:
            results = evaluate(server, config, output_dir=self.run_dir, benchmark_overrides=overrides)
        return {'results': results} if results else {}

    @staticmethod
    def _print_vla_open_loop_summary(results) -> None:
        cols = ('mse', 'mae', 'mae_position', 'mae_rotation', 'mae_gripper')
        w = 14
        for bench in results or []:
            print(f"\n{'=' * 120}\nBenchmark: {bench.get('benchmark')}  (open loop, action error vs recorded demonstrations)")
            print(f"{'=' * 120}\n  {'task':<58}{'eps':>4}" + ''.join(f'{c:>{w}}' for c in cols))
            for t in bench.get('tasks', []):
                vals = ''.join(f"{t.get(f'mean_{c}', float('nan')):>{w}.5f}" for c in cols)
                print(f"  {t.get('task', '')[:56]:<58}{t.get('num_episodes', 0):>4}{vals}")
            print(f"  {'Overall':<58}{'':>4}" + ''.join(f"{bench.get(f'mean_{c}', float('nan')):>{w}.5f}" for c in cols))
            print(f"{'=' * 120}\n")
