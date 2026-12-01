# LM Pipelines — LLM & VLM Evaluation and Demo

This directory contains the tidlrunner pipelines for Language Models (LLMs), 
Vision-Language Models (VLMs) and Vision-Language Action Models (VLAs) running on ONNX Runtime.

**CAUTION: This LM pipelines support is under development and is not ready for use.**

---

## Directory Layout

```
runner/lm/
├── __init__.py
├── blocks/
│   └── inference/                  # Shared inference engine 
│       ├── __init__.py
│       ├── unified_inference.py    # Core inference engine (LLM + VLM)
│       ├── config.py               # ModelZooConfig (loads pipeline_config.json)
│       ├── loader.py               # OnnxComponentLoader (ORT session creation)
│       └── utils.py                # KVCacheManager, PositionIDsBuilder,
│                                   # TokenSampler, PromptFormatter, ImagePreprocessor
├── models/                         # VLM preprocessor plugins
│   ├── qwen2_vl.py                 # Qwen2-VL / Qwen2.5-VL image preprocessor
│   ├── qwen3_vl.py                 # Qwen3-VL image preprocessor 
│   └── smolvlm.py                  # SmolVLM2 image preprocessor
├── pipelines/
│   ├── lmevaluate.py               # LMEvaluate pipeline class
│   ├── lmevaluate_/
│   │   ├── __init__.py
│   │   └── onnx_lm_eval.py         # OnnxLMEval (lm_eval) + OnnxVLMEval (lmms_eval)
│   ├── lmdemo.py                   # LMDemo pipeline class
│   ├── lmdemo_/
│   │   ├── __init__.py
│   │   ├── demo_server.py          # HTTP server (LLM + VLM chat UI)
│   │   ├── generate_pipeline_config.py  # Config generator (canonical implementation)
│   │   ├── static/                 # Web UI assets
│   │   │   ├── index.html          # LLM chat page
│   │   │   ├── app.js              # LLM chat frontend
│   │   │   ├── styles.css
│   │   │   ├── vlm_index.html      # VLM chat page (image upload + gallery)
│   │   │   ├── vlm_app.js          # VLM chat frontend
│   │   │   └── vlm_styles.css
│   │   ├── config.py               # shim → blocks/inference/config
│   │   ├── loader.py               # shim → blocks/inference/loader
│   │   ├── unified_inference.py    # shim → blocks/inference/unified_inference
│   │   └── utils.py                # shim → blocks/inference/utils
│   └── lminfer.py                  # stub — not yet functional
├── settings/
│   └── settings_default.py         # LM CLI argument definitions and defaults
└── utils/
    ├── __init__.py
    ├── pipeline_configs.py          # PipelineConfigResolver
    └── generate_pipeline_config.py  # entry point for generating pipeline_config.json
```

---

## lmevaluate — Accuracy Evaluation

Runs LLM or VLM accuracy benchmarks using:

- **LLM** → [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) tasks
  (MMLU, ARC, HellaSwag, WinoGrande, GSM8K, …)
- **VLM** → [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) tasks
  (MME, MMBench, MMMU, VQA, …)

Integrated into `tidlrunner-cli` as the `lmevaluate` subcommand. Activated when
`task_type: llm` or `task_type: vlm` is set in the config YAML.

The pipeline uses `UnifiedInference` (from `blocks/inference/`) as the inference
engine so all model loading, KV-cache, and provider selection are handled in one
place.

### Prerequisites

```bash
# Generate a pipeline_config.json for the model (run once per model; see Pipeline Config section)
python tidlrunner/edgeai_tidlrunner/runner/lm/utils/generate_pipeline_config.py \
    -m /path/to/model_dir

# Install evaluation frameworks
pip install lm_eval          # for LLM tasks
pip install lmms_eval        # for VLM tasks
pip install vla-eval         # for VLA tasks

# ONNX Runtime — nvfp4 models require ~1.25 (1.31+ has a DequantizeLinear regression)
pip install onnxruntime-gpu==1.25.0

pip install transformers pillow

# Install cmake (needed to build egl_probe, a LIBERO dependency)
pip install "cmake>=3.18,<4.0"

# Install LIBERO
CMAKE_BIN="$(python -c 'import cmake, os; print(os.path.join(os.path.dirname(cmake.__file__), "data/bin"))')"
PATH="$CMAKE_BIN:$PATH" pip install --no-build-isolation libero==0.1.1
```

```bash
# Proxy network
The vla-eval benchmark connects to the model server over a local WebSocket. The corporate proxy intercepts loopback connections — set these before running:

export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
```

### Usage — LLM

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmevaluate --config_path data/configs/samples/llm_evaluate.yaml

# Quick smoke-test (10 samples)
tidlrunner-cli lmevaluate --config_path data/configs/samples/llm_evaluate.yaml --lm_limit 10

# Override tasks on the fly
tidlrunner-cli lmevaluate --config_path data/configs/samples/llm_evaluate.yaml \
    --lm_tasks arc_easy,arc_challenge

# MMLU with 5-shot
tidlrunner-cli lmevaluate --config_path data/configs/samples/llm_evaluate.yaml \
    --lm_tasks mmlu --lm_num_fewshot 5
```

**LLM YAML config** (`data/configs/samples/llm_evaluate.yaml`):

```yaml
task_type: llm
session:
  model_path: /path/to/llm/model.onnx   # or model dir
  lm_type: llm
  lm_max_length: 4096      # maximum context length in tokens
  lm_max_gen_toks: 256     # max new tokens for generative tasks (gsm8k, humaneval)
common:
  lm_tasks: arc_easy          # comma-separated lm_eval task names
  lm_batch_size: 64
  lm_num_fewshot: 0           # null = use each task's default
  lm_limit: null              # integer = absolute cap, float < 1.0 = fraction
  lm_bootstrap_iters: 0
  lm_log_samples: false
  lm_allow_code_eval: false
  pipeline_type: evaluate
  incremental: false
```

Supported tasks: `arc_easy`, `arc_challenge`, `mmlu`, `hellaswag`, `winogrande`,
`boolq`, `piqa`, `openbookqa`, `gsm8k`, `humaneval`

### Usage — VLM

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmevaluate --config_path data/configs/samples/vlm_evaluate.yaml

# Quick smoke-test
tidlrunner-cli lmevaluate --config_path data/configs/samples/vlm_evaluate.yaml --lm_limit 10

# Override tasks
tidlrunner-cli lmevaluate --config_path data/configs/samples/vlm_evaluate.yaml \
    --lm_tasks mme,mmbench
```

**VLM YAML config** (`data/configs/samples/vlm_evaluate.yaml`):

```yaml
task_type: vlm
session:
  model_path: /path/to/vlm/model_dir/
  lm_type: vlm
  lm_max_new_tokens: 512    # max tokens to generate per response
common:
  lm_tasks: mme               # comma-separated lmms_eval task names
  lm_batch_size: 1            # lmms_eval typically requires batch_size=1
  lm_limit: null
  pipeline_type: evaluate
  incremental: false
```

Supported tasks: `mme`, `mmbench`, `seedbench`, `mmmu`, `pope`, `ai2d`,
`chartqa`, `docvqa`

### Usage — VLA

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmevaluate --config_path data/configs/samples/vla_evaluate.yaml

# Quick smoke-test (2 tasks per episodes, max 5 tasks)
tidlrunner-cli lmevaluate --config_path data/configs/samples/vla_evaluate.yaml --lm_limit '2, 5'
```

**VLA YAML config** (`data/configs/samples/vla_evaluate.yaml`):

```yaml
task_type: vla
session:
  model_path: /path/to/vla/model_dir/
  lm_send_state: true
  lm_execution_horizon: 16
  lm_record_video: true       # per-episode mp4 under the run dir
  # lm_vla_config: /path/to/vla_settings.yaml   # optional: full vla_eval config (overrides lm_tasks)

common:
  work_path: ./work_dirs/{run_label}/{pipeline_type}/{task_type}
  run_dir: '{work_path}/{model_id}_{model_name}'
  pipeline_type: evaluate
  lm_tasks: libero_spatial    # libero_spatial | libero_goal | libero_object | libero_10 | libero_90
  lm_limit: '2,5'             # 'episodes_per_task[,max_tasks]'; e.g. '3' = 3 episodes on all tasks  
```

Supported tasks: `libero_spatial`, `libero_goal`, `libero_object`, `libero_10`, `libero_90`

### Outputs

Results are written per model under
`work_dirs/evaluate/{task_type}/<model_run_dir>/`
(`{task_type}` is substituted to `llm` or `vlm`; `<model_run_dir>` is a stable
per-model directory with no task suffix):

```
work_dirs/evaluate/{task_type}/
  {model_run_dir}/
    result.yaml                    # aggregate: latest non-empty run, metrics only
    run_config.yaml                # aggregate: latest non-empty run, full settings
    runs/
      run_20261022_153000/         # one directory per non-empty invocation
        result.yaml                # per-run flattened metrics (all tasks)
        run_config.yaml            # per-run full settings (incl. result section)
        results_lm_eval.json       # raw lm_eval output  (LLM only)
        results_lmms_eval.json     # raw lmms_eval output (VLM only)
        results_vla_eval.json      # raw vla-eval output (VLA only)
```

- Empty runs (no metrics produced) are not saved at all.
- `incremental: true` skips the whole evaluation when a model-level
  `result.yaml` already exists.
- `result.yaml` contains flattened scalar metrics only; `run_config.yaml`
  contains the full settings dict including the `result` section.

### How it works

```
LMEvaluate._prepare()
  → substitute {task_type} in work_path / run_dir  (→ llm/ or vlm/)
  → incremental skip check  (result.yaml already exists?)
  → os.makedirs(run_dir)

LMEvaluate._run()
  → PipelineConfigResolver.resolve(model_dir)   # find pipeline_config.json
  → OnnxLMEval (LLM) or OnnxVLMEval (VLM)       # wrap UnifiedInference
      → _load_unified_inference()
          → ModelZooConfig                       # reads pipeline_config.json
          → OnnxComponentLoader.load_all()       # creates ORT sessions
          → decoder introspection                # KV-cache shape, input names
          → AutoTokenizer / AutoProcessor load
  → lm_eval.simple_evaluate()  /  lmms_eval.evaluator.simple_evaluate()
      → OnnxLMEval._loglikelihood_tokens()       # scoring (standard or EdgeLLM)
      → OnnxLMEval.generate_until()              # generative tasks
  → _flatten_metrics()  →  _save_results()
      → run_dir/runs/run_<ts>/{result,run_config}.yaml + raw JSON
      → run_dir/result.yaml  (aggregate, metrics only)
      → run_dir/run_config.yaml  (aggregate, full settings)
```

---

## lmdemo — Interactive Chat Demo

Launches a lightweight HTTP server with a web UI for chatting with LLM/VLM models
in real time.

Uses the same `UnifiedInference` engine as `lmevaluate` — no separate model loading
code.

Integrated into `tidlrunner-cli` as the `lmdemo` subcommand. Activated when
`task_type: llm` or `task_type: vlm` is set in the config YAML.

### Prerequisites

```bash
# Generate a pipeline_config.json for the model (run once per model)
python tidlrunner/edgeai_tidlrunner/runner/lm/utils/generate_pipeline_config.py \
    -m /path/to/model_dir

pip install onnxruntime-gpu transformers pillow
```

### Usage — LLM Demo

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmdemo --config_path data/configs/samples/llm_demo.yaml
# Open http://localhost:8080 in a browser
```

**LLM demo YAML** (`data/configs/samples/llm_demo.yaml`):

```yaml
task_type: llm
session:
  model_path: /path/to/llm/model_dir
  lm_type: llm
  lm_pipeline_config: null   # auto-detected from model_path if null
  lm_host: '0.0.0.0'
  lm_port: 8080              # default port
common:
  pipeline_type: demo
```

### Usage — VLM Demo

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmdemo --config_path data/configs/samples/vlm_demo.yaml
# Open http://localhost:8080 in a browser — supports image uploads
```

**VLM demo YAML** (`data/configs/samples/vlm_demo.yaml`):

```yaml
task_type: vlm
session:
  model_path: /path/to/vlm/model_dir
  lm_type: vlm
  lm_pipeline_config: null
  lm_host: '0.0.0.0'
  lm_port: 8080
common:
  pipeline_type: demo
```

### How it works

```
LMDemo._prepare()
  → PipelineConfigResolver.resolve(model_dir)   # find pipeline_config.json

LMDemo._run()
  → DemoServer(host, port, pipeline_config_path, lm_type)
      → ModelManager.ensure_loaded()
          → UnifiedInference(pipeline_config_path)  # loads model once at startup
      → VLM mode: ImageGalleryManager(gallery_dir)  # initialise image gallery
      → ThreadingHTTPServer (blocks until Ctrl+C)
          GET /           → serve index.html (LLM) or vlm_index.html (VLM)
          POST /api/chat  → _stream_generate() → token-by-token streaming response
          POST /api/vlm_chat
                          → resolve image_ids → gallery paths
                          → _stream_generate() with image_path
          POST /api/upload_image
                          → ImageGalleryManager.save_image() + thumbnail
```

Demo server endpoints:

| Endpoint                      | Method | Description                                                       |
| ----------------------------- | ------ | ----------------------------------------------------------------- |
| `/`                         | GET    | LLM chat UI (`index.html`) or VLM chat UI (`vlm_index.html`)  |
| `/static/*`                 | GET    | Static assets (JS, CSS, images)                                   |
| `/api/health`               | GET    | Server status, model loaded, last inference stats                 |
| `/api/models`               | GET    | Currently loaded model name and config path                       |
| `/api/presets`              | GET    | Sampling presets (Math/Code, Factual Q&A, General Chat, …)       |
| `/api/stats`                | GET    | Last inference stats (tokens/sec, token count, elapsed)           |
| `/api/load_model`           | POST   | Load / reload a model from a `pipeline_config.json` path        |
| `/api/chat`                 | POST   | LLM chat — streams text response token by token                  |
| `/api/vlm_chat`             | POST   | VLM chat — streams response; resolves `image_ids` from gallery |
| `/api/upload_image`         | POST   | Upload an image to the VLM gallery (multipart/form-data)          |
| `/api/gallery`              | GET    | List all gallery images (VLM mode)                                |
| `/api/gallery/<file>`       | GET    | Serve a gallery image                                             |
| `/api/gallery/thumb/<file>` | GET    | Serve a gallery thumbnail                                         |

In VLM mode, an image gallery is maintained on disk alongside the model config in
a `gallery/` subdirectory (with auto-generated thumbnails).

---

## Pipeline Config

Both pipelines require a `pipeline_config.json` for each model.

### Generating a config

```bash
python tidlrunner/edgeai_tidlrunner/runner/lm/utils/generate_pipeline_config.py \
    -m /path/to/model_dir
```

This auto-detects the model type, layout (flat vs split `llm/`+`visual/`), ONNX
filenames, and decoder export flags, then saves `pipeline_config.json` directly
into the model directory. All subsequent runs of both `lmevaluate` and `lmdemo`
resolve it automatically.

To save to a custom output directory instead:

```bash
python tidlrunner/edgeai_tidlrunner/runner/lm/utils/generate_pipeline_config.py \
    -m /path/to/model_dir -o /path/to/output_dir
```



## Workflow Explanations

### lmevaluate workflow

**Prepare phase** (`LMEvaluate._prepare()`):

The pipeline first substitutes the `{task_type}` placeholder in `work_path` and
`run_dir` so all output lands under `llm/` or `vlm/` on disk rather than a
literal `{task_type}` directory. If `incremental: true` is set and a
`result.yaml` already exists in the model's run directory, the entire evaluation
is skipped — useful for resuming a batch run without repeating completed models.
Otherwise the output directory is created.

**Run phase** (`LMEvaluate._run()`):

1. **Config resolution** — `PipelineConfigResolver.resolve()` finds the
   `pipeline_config.json` for the model (see *Pipeline Config* section for the
   resolution order).
2. **Model loading** — `_load_unified_inference()` instantiates `UnifiedInference`
   from `blocks/inference/`. It reads the config via `ModelZooConfig`, creates
   ONNX Runtime sessions for every model component (vision encoder, embed_tokens,
   decoder) via `OnnxComponentLoader`, introspects the decoder to discover the
   KV-cache structure and input/output names at runtime, and loads the HF
   tokenizer/processor.
3. **Evaluation harness** — For LLM, `OnnxLMEval` (a `lm_eval.TemplateLM`
   subclass) wraps `UnifiedInference` and is passed to
   `lm_eval.simple_evaluate()`. For VLM, `OnnxVLMEval` (a `lmms_eval.lmms`
   subclass) is passed to `lmms_eval.evaluator.simple_evaluate()`. Both harnesses
   call back into `UnifiedInference.generate()` for generation tasks, or into the
   log-likelihood scoring methods for multiple-choice tasks. For LLM models that
   output only the last token (`last_token_gather` / EdgeLLM), scoring uses a
   prefill + per-step decode loop; standard full-sequence models use a single
   batched ORT pass.
4. **Result saving** — Raw results are flattened into scalar metrics by
   `_flatten_metrics()`, then written by `_save_results()`. A timestamped
   `runs/run_<utc-datetime>/` directory is created with `result.yaml` (metrics
   only), `run_config.yaml` (full settings), and the raw JSON from the harness.
   The model-level aggregate `result.yaml` and `run_config.yaml` are
   (re)written to reflect the latest non-empty run.

---

### lmdemo workflow

**Prepare phase** (`LMDemo._prepare()`):

Resolves the `pipeline_config.json` for the model using `PipelineConfigResolver`
(same resolution order as `lmevaluate`). If the `task_type` is not `llm` or
`vlm`, the pipeline skips itself silently.

**Run phase** (`LMDemo._run()`):

1. **Model loading** — `ModelManager.ensure_loaded()` calls
   `UnifiedInference(pipeline_config_path)` once at server start. The model stays
   resident in memory for the lifetime of the server. A thread lock prevents
   concurrent inference requests from colliding (`is_busy` flag).
2. **HTTP server** — A `ThreadingHTTPServer` (each request in its own thread) is
   started on the configured host/port. In LLM mode it serves `index.html`; in
   VLM mode it serves `vlm_index.html` which includes an image upload panel and
   a persistent gallery.
3. **Inference streaming** — Chat requests (`/api/chat` for LLM,
   `/api/vlm_chat` for VLM) capture the per-token stdout output from
   `UnifiedInference.generate()` via a `_TokenWriter` queue adapter and stream
   each token back to the browser as a plain `text/plain` chunked response. This
   gives a live typing effect without requiring WebSockets.
4. **VLM gallery** — In VLM mode, `ImageGalleryManager` maintains an on-disk
   image gallery (stored in a `gallery/` directory next to the model config) with
   JPEG thumbnails auto-generated on upload. The `/api/vlm_chat` endpoint
   resolves `image_ids` from the gallery to file paths before calling
   `UnifiedInference.generate()`.
5. **Sampling presets** — Five built-in presets (Math/Code, Factual Q&A, General
   Chat, Explanations, Creative Writing) with different temperature/top-k/top-p
   values are exposed via `/api/presets` and selectable from the UI.
