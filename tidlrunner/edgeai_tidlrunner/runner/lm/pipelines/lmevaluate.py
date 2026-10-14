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
import json
import datetime
import traceback
from pathlib import Path

from edgeai_tidlrunner.runner.common.pipelines.common_.common_base import CommonPipelineBase
from edgeai_tidlrunner.runner.common.settings.settings_default import SETTINGS_DEFAULT, COPY_SETTINGS_DEFAULT
from edgeai_tidlrunner.runner.common.settings.constants import TaskType

# Path to the directory containing ti_llm_benchmark, ti_vlm_benchmark, ti_benchmark_common
_LM_BACKENDS_DIR = str(Path(__file__).parent / 'lmevaluate_')

_LM_TASK_TYPES = (TaskType.TASK_TYPE_LLM, TaskType.TASK_TYPE_VLM)

# LM-specific ARGS_DICT entries merged onto top of commands.evaluate
_LM_ARGS_EXTRA = {
    'lm_type':              {'dest': 'session.lm_type', 'default': 'llm', 'type': str, 'metavar': 'value',
                             'help': "language model type: 'llm' (text only) or 'vlm' (vision-language)"},
    'lm_tokenizer':         {'dest': 'session.lm_tokenizer', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'HuggingFace tokenizer id or local path (auto-detected from model dir if null)'},
    'lm_max_length':        {'dest': 'session.lm_max_length', 'default': 4096, 'type': int, 'metavar': 'value',
                             'help': 'maximum sequence length in tokens (LLM only)'},
    'lm_max_gen_toks':      {'dest': 'session.lm_max_gen_toks', 'default': 256, 'type': int, 'metavar': 'value',
                             'help': 'max new tokens for generative tasks e.g. gsm8k (LLM only)'},
    'lm_device':            {'dest': 'session.lm_device', 'default': 'cuda', 'type': str, 'metavar': 'value',
                             'help': "execution device for lm_eval: 'cuda', 'cpu', or 'cuda:N' (LLM only)"},
    'lm_providers':         {'dest': 'session.lm_providers', 'default': None, 'type': str, 'nargs': '*', 'metavar': 'value',
                             'help': 'ORT execution providers list e.g. CUDAExecutionProvider CPUExecutionProvider (LLM only)'},
    'lm_add_bos_token':     {'dest': 'session.lm_add_bos_token', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'force-prepend BOS token (auto-detected from tokenizer config if null)'},
    # VLM-specific
    'lm_execution_provider':{'dest': 'session.lm_execution_provider', 'default': 'CUDAExecutionProvider', 'type': str,
                              'metavar': 'value', 'help': 'ORT execution provider for VLM (CUDAExecutionProvider or CPUExecutionProvider)'},
    'lm_device_id':         {'dest': 'session.lm_device_id', 'default': 0, 'type': int, 'metavar': 'value',
                             'help': 'GPU device index for VLM'},
    'lm_temperature':       {'dest': 'session.lm_temperature', 'default': 0.0, 'type': float, 'metavar': 'value',
                             'help': 'sampling temperature for VLM (0.0 = greedy)'},
    'lm_max_new_tokens':    {'dest': 'session.lm_max_new_tokens', 'default': 512, 'type': int, 'metavar': 'value',
                             'help': 'maximum new tokens to generate per VLM response'},
    'lm_min_pixels':        {'dest': 'session.lm_min_pixels', 'default': None, 'type': int, 'metavar': 'value',
                             'help': 'minimum image pixel bound for VLM (null = model default)'},
    'lm_max_pixels':        {'dest': 'session.lm_max_pixels', 'default': None, 'type': int, 'metavar': 'value',
                             'help': 'maximum image pixel bound for VLM (null = model default)'},
    # Evaluation
    'lm_tasks':             {'dest': 'common.lm_tasks', 'default': 'mmlu', 'type': str, 'metavar': 'value',
                             'help': 'comma-separated evaluation task names e.g. mmlu,arc_easy (lm_eval) or mme,mmbench (lmms_eval)'},
    'lm_num_fewshot':       {'dest': 'common.lm_num_fewshot', 'default': None, 'type': int, 'metavar': 'value',
                             'help': 'few-shot examples (null = each task default)'},
    'lm_limit':             {'dest': 'common.lm_limit', 'default': None, 'type': float, 'metavar': 'value',
                             'help': 'cap samples per task: integer = absolute count, float < 1.0 = fraction'},
    'lm_batch_size':        {'dest': 'common.lm_batch_size', 'default': 16, 'type': int, 'metavar': 'value',
                             'help': 'batch size for lm_eval / lmms_eval'},
    'lm_bootstrap_iters':   {'dest': 'common.lm_bootstrap_iters', 'default': 0, 'type': int, 'metavar': 'value',
                             'help': 'bootstrap iterations for stderr (0 = skip)'},
    'lm_log_samples':       {'dest': 'common.lm_log_samples', 'default': False, 'type': str, 'metavar': 'value',
                             'help': 'include per-sample outputs in results JSON'},
    'lm_allow_code_eval':   {'dest': 'common.lm_allow_code_eval', 'default': False, 'type': str, 'metavar': 'value',
                             'help': 'allow code evaluation tasks (humaneval/mbpp)'},
    # Output
    'lm_model_name':        {'dest': 'common.lm_model_name', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'model family name for output directory (auto-detected if null)'},
    'lm_variant':           {'dest': 'common.lm_variant', 'default': None, 'type': str, 'metavar': 'value',
                             'help': 'precision/variant label for output directory e.g. fp16, int8 (auto-detected if null)'},
    'lm_verbosity':         {'dest': 'common.lm_verbosity', 'default': 'INFO', 'type': str, 'metavar': 'value',
                             'help': 'logging verbosity: DEBUG, INFO, WARNING, ERROR'},
}

SETTINGS_DEFAULT['commands.lmevaluate'] = SETTINGS_DEFAULT['commands.evaluate'] | _LM_ARGS_EXTRA
COPY_SETTINGS_DEFAULT['commands.lmevaluate'] = COPY_SETTINGS_DEFAULT['commands.evaluate']


class LMEvaluate(CommonPipelineBase):
    """Pipeline class for LLM and VLM accuracy evaluation via lm_eval / lmms_eval.

    Integrates ti_llm_benchmark (lm-evaluation-harness) for LLMs and
    ti_vlm_benchmark (lmms-eval) for VLMs into the standard tidlrunner
    `evaluate` command.

    Activated when ``task_type`` is ``'llm'`` or ``'vlm'`` in the YAML config
    or on the CLI.  For all other task types this pipeline no-ops and
    ``InferEvaluate`` handles the model as usual.

    LLM YAML config example::

        task_type: llm
        session:
          model_path: models/llm/qwen3-1.7b/model.onnx
          lm_type: llm
          lm_max_length: 4096
          lm_device: cuda
        common:
          lm_tasks: arc_easy
          lm_batch_size: 64

    VLM YAML config example::

        task_type: vlm
        session:
          model_path: models/vlm/qwen3-vl-2b/
          lm_type: vlm
          lm_execution_provider: CUDAExecutionProvider
        common:
          lm_tasks: mme
          lm_batch_size: 1
    """

    ARGS_DICT = SETTINGS_DEFAULT['commands.lmevaluate']
    COPY_ARGS = COPY_SETTINGS_DEFAULT['commands.lmevaluate']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lm_skip = False   # set True in _prepare() to skip _run()

    def _prepare(self):
        task_type = self.kwargs.get('common.task_type', None)
        if task_type not in _LM_TASK_TYPES:
            self._lm_skip = True
            return

        common_kwargs = self.settings[self.common_prefix]
        if common_kwargs.get('incremental') and os.path.exists(
            os.path.join(self.run_dir, 'result.yaml')
        ):
            print(
                f'INFO: incremental={common_kwargs["incremental"]} AND result.yaml exists. '
                f'Skipping LM evaluation. To re-run, delete result.yaml or set incremental=False.'
            )
            self._lm_skip = True
            return

        os.makedirs(self.run_dir, exist_ok=True)
        self.result_yaml = os.path.join(self.run_dir, 'result.yaml')

    def _run(self):
        if self._lm_skip:
            return

        task_type = self.kwargs.get('common.task_type', None)
        if task_type not in _LM_TASK_TYPES:
            return

        print(f'INFO: starting LM evaluation (task_type={task_type})')

        # Make ti_llm_benchmark / ti_vlm_benchmark importable
        if _LM_BACKENDS_DIR not in sys.path:
            sys.path.insert(0, _LM_BACKENDS_DIR)

        lm_type = self.settings[self.session_prefix].get('lm_type', 'llm')

        try:
            if lm_type == 'llm':
                result = self._run_llm()
            elif lm_type == 'vlm':
                result = self._run_vlm()
            else:
                print(f'ERROR: unknown lm_type={lm_type!r}. Must be "llm" or "vlm".')
                return
        except Exception as e:
            print(f'ERROR: LM evaluation failed: {e}')
            traceback.print_exc()
            return

        if result:
            self.settings['result'] = result
            self._write_params(self.settings, self.result_yaml)
            print(f'INFO: LM evaluation results written to: {self.result_yaml}')

        return result

    # ------------------------------------------------------------------
    # LLM evaluation via lm-evaluation-harness
    # ------------------------------------------------------------------

    def _run_llm(self):
        try:
            import lm_eval
        except ImportError:
            raise ImportError(
                'lm_eval not found. Install with: pip install lm_eval'
            )

        # Ensure cuDNN shared libraries are on LD_LIBRARY_PATH before any ORT import.
        # _ensure_cudnn_on_path() is normally called at module level in run_eval.py,
        # but since we import OnnxLM directly we must call it explicitly here.
        # Note: this function may re-exec the process if cuDNN is found in a non-standard
        # location, so it must be called before any ORT session is created.
        from ti_llm_benchmark.run_eval import _ensure_cudnn_on_path
        _ensure_cudnn_on_path()

        from ti_llm_benchmark.backends.onnx_lm import OnnxLM
        from ti_benchmark_common.path_utils import resolve_model_family, resolve_variant, make_run_dir

        # Log available ORT providers so the user can confirm GPU is visible
        try:
            import onnxruntime as _ort
            _available_providers = _ort.get_available_providers()
            print(f'INFO: ORT available providers: {_available_providers}')
            if 'CUDAExecutionProvider' not in _available_providers:
                print('WARNING: CUDAExecutionProvider is NOT available — model will run on CPU. '
                      'nvfp4 models require onnxruntime-gpu and a CUDA-capable GPU.')
        except ImportError:
            pass

        session_kwargs = self.settings[self.session_prefix]
        common_kwargs = self.settings[self.common_prefix]

        model_path = str(self.model_source)
        tokenizer = session_kwargs.get('lm_tokenizer', None)
        max_length = int(session_kwargs.get('lm_max_length', 4096))
        max_gen_toks = int(session_kwargs.get('lm_max_gen_toks', 256))
        batch_size = int(common_kwargs.get('lm_batch_size', 16))
        device = session_kwargs.get('lm_device', 'cuda')
        providers = session_kwargs.get('lm_providers', None)
        add_bos_token = session_kwargs.get('lm_add_bos_token', None)

        tasks_str = common_kwargs.get('lm_tasks', 'mmlu')
        num_fewshot = common_kwargs.get('lm_num_fewshot', None)
        limit = common_kwargs.get('lm_limit', None)
        bootstrap_iters = int(common_kwargs.get('lm_bootstrap_iters', 0))
        log_samples = bool(common_kwargs.get('lm_log_samples', False))
        allow_code_eval = bool(common_kwargs.get('lm_allow_code_eval', False))
        model_name_override = common_kwargs.get('lm_model_name', None)
        variant_override = common_kwargs.get('lm_variant', None)

        print(f'INFO: initialising OnnxLM backend  model={model_path}  device={device}')
        lm = OnnxLM(
            pretrained=model_path,
            tokenizer=tokenizer,
            max_length=max_length,
            max_gen_toks=max_gen_toks,
            batch_size=batch_size,
            device=device,
            providers=providers,
            add_bos_token=add_bos_token,
        )

        # Confirm which providers ORT is actually using for this session
        active_providers = lm.session.get_providers()
        print(f'INFO: ORT session active providers: {active_providers}')
        using_cuda = any('CUDA' in p for p in active_providers)
        if using_cuda:
            print(f'INFO: model is running on GPU (CUDAExecutionProvider active)')
        else:
            print(f'WARNING: model is running on CPU only — CUDAExecutionProvider is NOT active. '
                  f'nvfp4 quantised models require GPU; expect DequantizeLinear errors on CPU.')
        if hasattr(lm, '_use_iobinding'):
            print(f'INFO: EdgeLLM IOBinding (CUDA tensor path): {lm._use_iobinding}')

        task_list = [t.strip() for t in tasks_str.split(',') if t.strip()]

        _TASK_ALIASES = {'ceval': 'ceval-valid', 'mmlu_redux': 'mmlu_redux_generative'}
        task_list = [_TASK_ALIASES.get(t, t) for t in task_list]

        _CODE_EVAL_TASKS = {'humaneval', 'mbpp', 'mbpp_plus', 'humaneval_plus'}
        needs_code_eval = allow_code_eval or any(
            t.lower() in _CODE_EVAL_TASKS or t.lower().startswith('humaneval')
            for t in task_list
        )
        if needs_code_eval and os.environ.get('HF_ALLOW_CODE_EVAL') != '1':
            os.environ['HF_ALLOW_CODE_EVAL'] = '1'

        print(f'INFO: running lm_eval tasks={task_list} num_fewshot={num_fewshot} limit={limit}')
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=task_list,
            num_fewshot=num_fewshot,
            limit=limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=log_samples,
            confirm_run_unsafe_code=needs_code_eval,
        )

        if results is None:
            print('WARNING: lm_eval.simple_evaluate returned None')
            return {}

        # Save full lm_eval JSON to run_dir
        model_dir = Path(model_path).resolve()
        if model_dir.is_file():
            model_dir = model_dir.parent
        family = resolve_model_family(model_dir, model_name_override)
        variant = resolve_variant(model_dir, variant_override)

        now_iso = datetime.datetime.utcnow().isoformat() + 'Z'
        run_config = {
            'model': str(Path(model_path).resolve()),
            'model_family': family,
            'variant': variant,
            'backend': 'onnx',
            'tasks': tasks_str,
            'num_fewshot': num_fewshot,
            'limit': limit,
            'batch_size': batch_size,
            'max_length': max_length,
            'max_gen_toks': max_gen_toks,
            'device': device,
            'providers': providers,
            'bootstrap_iters': bootstrap_iters,
            'log_samples': log_samples,
            'timestamp_utc': now_iso,
        }

        results_json_path = os.path.join(self.run_dir, 'results_lm_eval.json')
        with open(results_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)

        run_config_path = os.path.join(self.run_dir, 'run_config.json')
        with open(run_config_path, 'w', encoding='utf-8') as f:
            json.dump(run_config, f, indent=2)

        print(f'INFO: full results JSON: {results_json_path}')

        # Flatten accuracy metrics into result dict for result.yaml
        result = {
            'task_type': 'llm',
            'lm_type': 'llm',
            'model': str(Path(model_path).resolve()),
            'tasks': tasks_str,
            'num_fewshot': num_fewshot,
            'timestamp_utc': now_iso,
        }
        task_results = results.get('results', {})
        for task_name, metrics in sorted(task_results.items()):
            acc = metrics.get('acc,none') or metrics.get('acc_norm,none') or metrics.get('acc')
            acc_stderr = metrics.get('acc_stderr,none') or metrics.get('acc_norm_stderr,none')
            if acc is not None:
                result[f'{task_name}_acc'] = round(float(acc), 6)
                if isinstance(acc_stderr, float):
                    result[f'{task_name}_acc_stderr'] = round(float(acc_stderr), 6)
                print(f'  {task_name:<50}  acc = {acc:.4f}')

        return result

    # ------------------------------------------------------------------
    # VLM evaluation via lmms-eval
    # ------------------------------------------------------------------

    def _run_vlm(self):
        try:
            from lmms_eval.models import MODEL_REGISTRY_V2
            from lmms_eval.models.registry_v2 import ModelManifest
        except ImportError:
            raise ImportError(
                'lmms_eval not found. Install with: pip install lmms_eval'
            )

        from ti_benchmark_common.path_utils import resolve_model_family, resolve_variant
        from ti_benchmark_common.config_loader import build_vlm_model_args

        session_kwargs = self.settings[self.session_prefix]
        common_kwargs = self.settings[self.common_prefix]

        model_dir = str(self.model_source)
        execution_provider = session_kwargs.get('lm_execution_provider', 'CUDAExecutionProvider')
        device_id = int(session_kwargs.get('lm_device_id', 0))
        temperature = float(session_kwargs.get('lm_temperature', 0.0))
        max_new_tokens = int(session_kwargs.get('lm_max_new_tokens', 512))
        min_pixels = session_kwargs.get('lm_min_pixels', None)
        max_pixels = session_kwargs.get('lm_max_pixels', None)

        tasks_str = common_kwargs.get('lm_tasks', None)
        batch_size = int(common_kwargs.get('lm_batch_size', 1))
        limit = common_kwargs.get('lm_limit', None)
        log_samples = bool(common_kwargs.get('lm_log_samples', False))
        verbosity = common_kwargs.get('lm_verbosity', 'INFO')
        model_name_override = common_kwargs.get('lm_model_name', None)
        variant_override = common_kwargs.get('lm_variant', None)

        if not tasks_str:
            raise ValueError('lm_tasks must be specified for VLM evaluation')

        # Register OnnxVLMModel into lmms_eval registry
        MODEL_REGISTRY_V2.register_manifest(
            ModelManifest(
                model_id='onnx_vlm',
                chat_class_path='ti_vlm_benchmark.backends.onnx_vlm.OnnxVLMModel',
            ),
            overwrite=True,
        )

        # Build output path
        model_dir_path = Path(model_dir).resolve()
        family = resolve_model_family(model_dir_path, model_name_override)
        variant = resolve_variant(model_dir_path, variant_override)

        task_list = [t.strip() for t in tasks_str.split(',') if t.strip()]
        task_dir = task_list[0] if len(task_list) == 1 else 'multi_task'
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = os.path.join(self.run_dir, f'vlm_{family}_{variant}_{task_dir}_{timestamp}')
        os.makedirs(output_path, exist_ok=True)

        # Build model_args string for lmms_eval
        model_cfg = {
            'model_dir': model_dir,
            'temperature': temperature,
            'execution_provider': execution_provider,
            'device_id': device_id,
            'max_new_tokens': max_new_tokens,
        }
        if min_pixels is not None:
            model_cfg['min_pixels'] = min_pixels
        if max_pixels is not None:
            model_cfg['max_pixels'] = max_pixels

        lmms_argv = [
            '--model', 'onnx_vlm',
            '--model_args', build_vlm_model_args(model_cfg),
            '--tasks', tasks_str,
            '--batch_size', str(batch_size),
            '--output_path', output_path,
        ]
        if limit is not None:
            lmms_argv += ['--limit', str(limit)]
        if log_samples:
            lmms_argv.append('--log_samples')
        if verbosity != 'INFO':
            lmms_argv += ['--verbosity', verbosity]

        print(f'INFO: running lmms_eval with args: {lmms_argv}')

        # Inject argv and call lmms_eval dispatcher
        _saved_argv = sys.argv[:]
        sys.argv = [sys.argv[0]] + lmms_argv
        try:
            from lmms_eval.cli.dispatch import main as lmms_main
            lmms_main()
        finally:
            sys.argv = _saved_argv

        # Read results from output_path and flatten into result dict
        now_iso = datetime.datetime.utcnow().isoformat() + 'Z'
        result = {
            'task_type': 'vlm',
            'lm_type': 'vlm',
            'model_dir': str(model_dir_path),
            'tasks': tasks_str,
            'timestamp_utc': now_iso,
            'lmms_eval_output_path': output_path,
        }

        # Try to parse lmms_eval result JSON files
        for json_file in Path(output_path).glob('*_results.json'):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    lmms_results = json.load(f)
                result['results_json'] = str(json_file)
                task_results = lmms_results.get('results', {})
                for task_name, metrics in task_results.items():
                    for metric_key, metric_val in metrics.items():
                        if isinstance(metric_val, (int, float)):
                            result[f'{task_name}_{metric_key}'] = round(float(metric_val), 6)
                break
            except Exception as e:
                print(f'WARNING: could not parse lmms_eval results from {json_file}: {e}')

        return result
