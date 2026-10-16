# LM Pipelines — LLM & VLM Evaluation and Demo

This directory contains the tidlrunner pipelines for Language Models (LLMs) and
Vision-Language Models (VLMs) running on ONNX Runtime.

---

## Directory Layout

```
runner/lm/
├── __init__.py
├── blocks/
│   ├── preprocess/
│   │   └── qwen_vl.py              # QwenVLProcessor + M-RoPE position IDs
│   ├── pipeline_configs/
│   │   ├── __init__.py             # PipelineConfigResolver
│   │   ├── generate_pipeline_config.py  # Config generator (run once per model)
│   │   ├── qwen3.json              # Qwen3 LLM (EdgeLLM nvfp4/fp16)
│   │   ├── qwen3_vl.json           # Qwen3-VL / Qwen3-VL-Text
│   │   └── qwen2_vl.json           # Qwen2-VL / Qwen2.5-VL
│   └── inference/                  # ← shared inference engine (used by all pipelines)
│       ├── __init__.py
│       ├── unified_inference.py    # Core inference engine (LLM + VLM)
│       ├── config.py               # ModelZooConfig (loads pipeline_config.json)
│       ├── loader.py               # OnnxComponentLoader (ORT session creation)
│       └── utils.py                # KVCacheManager, PositionIDsBuilder, TokenSampler
├── pipelines/
│   ├── lmevaluate.py               # LMEvaluate pipeline class
│   ├── lmevaluate_/
│   │   └── onnx_lm_eval.py         # OnnxLMEval (lm_eval) + OnnxVLMEval (lmms_eval)
│   ├── lmdemo.py                   # LMDemo pipeline class
│   └── lmdemo_/
│       ├── demo_server.py          # HTTP server (LLM + VLM chat UI)
│       ├── unified_inference.py    # ← shim → blocks/inference/unified_inference
│       ├── config.py               # ← shim → blocks/inference/config
│       ├── loader.py               # ← shim → blocks/inference/loader
│       └── utils.py                # ← shim → blocks/inference/utils
```

---

## lmevaluate — Accuracy Evaluation

Runs LLM or VLM accuracy benchmarks using:
- **LLM** → [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) tasks
  (MMLU, ARC, HellaSwag, WinoGrande, GSM8K, …)
- **VLM** → [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) tasks
  (MME, MMBench, MMMU, VQA, …)

Integrated into the standard `tidlrunner-cli evaluate` command. Activated when
`task_type: llm` or `task_type: vlm` is set in the config YAML.

### Prerequisites

```bash
# Register the model's pipeline config in the central store (run once per model)
python tidlrunner/edgeai_tidlrunner/runner/lm/blocks/pipeline_configs/generate_pipeline_config.py \
    -m /path/to/model_dir

# Install evaluation frameworks
pip install lm_eval          # for LLM tasks
pip install lmms_eval        # for VLM tasks
pip install onnxruntime-gpu==1.25.0  # nvfp4 models require ~1.25
```

### Usage — LLM

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli evaluate --config data/configs/samples/llm_evaluate.yaml

# Quick smoke-test (10 samples)
tidlrunner-cli evaluate --config data/configs/samples/llm_evaluate.yaml --lm_limit 10

# Override tasks on the fly
tidlrunner-cli evaluate --config data/configs/samples/llm_evaluate.yaml \
    --lm_tasks arc_easy,arc_challenge

# MMLU with 5-shot
tidlrunner-cli evaluate --config data/configs/samples/llm_evaluate.yaml \
    --lm_tasks mmlu --lm_num_fewshot 5
```

**LLM YAML config** (`data/configs/samples/llm_evaluate.yaml`):
```yaml
task_type: llm
session:
  model_path: /path/to/llm/model.onnx   # or model dir
common:
  lm_tasks: arc_easy          # comma-separated lm_eval task names
  lm_batch_size: 64
  lm_limit: null              # integer = absolute cap, float < 1.0 = fraction
  lm_num_fewshot: 0
```

Supported tasks: `arc_easy`, `arc_challenge`, `mmlu`, `hellaswag`, `winogrande`,
`boolq`, `piqa`, `openbookqa`, `gsm8k`, `humaneval`

### Usage — VLM

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli evaluate --config data/configs/samples/vlm_evaluate.yaml

# Quick smoke-test
tidlrunner-cli evaluate --config data/configs/samples/vlm_evaluate.yaml --lm_limit 10

# Override tasks
tidlrunner-cli evaluate --config data/configs/samples/vlm_evaluate.yaml \
    --lm_tasks mme,mmbench
```

**VLM YAML config** (`data/configs/samples/vlm_evaluate.yaml`):
```yaml
task_type: vlm
session:
  model_path: /path/to/vlm/model_dir/
common:
  lm_tasks: mme               # comma-separated lmms_eval task names
  lm_batch_size: 1            # lmms_eval typically requires 1
  lm_limit: null
```

Supported tasks: `mme`, `mmbench`, `seedbench`, `mmmu`, `pope`, `ai2d`,
`chartqa`, `docvqa`

### Outputs

Results are written to `work_dirs/evaluate/{task_type}/<model_id>/`:
```
result.yaml              # accuracy metrics + timestamp (tidlrunner format)
results_lm_eval.json     # full lm_eval results dict (LLM)
results_lmms_eval.json   # full lmms_eval results dict (VLM)
```

### How it works

```
LMEvaluate._prepare()
  → PipelineConfigResolver.resolve(model_dir)   # finds pipeline_config.json
      → central store: pipeline_configs/<model_type>.json
      → raise RuntimeError if not found (run generate_pipeline_config.py)

LMEvaluate._run()
  → OnnxLMEval (LLM) or OnnxVLMEval (VLM)
      → _load_unified_inference()               # loads UnifiedInference engine
          → OnnxComponentLoader.load_all()      # creates ORT sessions
          → ModelZooConfig                      # reads pipeline_config.json
  → lm_eval.simple_evaluate() / lmms_eval.evaluator.simple_evaluate()
```

---

## lmdemo — Interactive Chat Demo

Launches a lightweight HTTP server with a web UI for chatting with LLM/VLM models
in real time. Blocks until Ctrl+C.

Uses the same `UnifiedInference` engine as lmevaluate — no separate model loading code.

### Prerequisites

```bash
# Register the model's pipeline config (run once per model)
python tidlrunner/edgeai_tidlrunner/runner/lm/blocks/pipeline_configs/generate_pipeline_config.py \
    -m /path/to/model_dir

pip install onnxruntime-gpu transformers pillow
```

### Usage — LLM Demo

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmdemo --config_path data/configs/samples/llm_demo.yaml
# Open http://localhost:8003 in a browser
```

**LLM demo YAML** (`data/configs/samples/llm_demo.yaml`):
```yaml
task_type: llm
session:
  model_path: /path/to/llm/model_dir
  lm_host: '0.0.0.0'
  lm_port: 8003
  # Optional: explicit config path (auto-detected from model_path if null)
  lm_pipeline_config: null
common:
  pipeline_type: demo
```

### Usage — VLM Demo

```bash
# Run with sample config (edit model_path first)
tidlrunner-cli lmdemo --config data/configs/samples/vlm_demo.yaml
# Open http://localhost:8002 in a browser — supports image uploads
```

**VLM demo YAML** (`data/configs/samples/vlm_demo.yaml`):
```yaml
task_type: vlm
session:
  model_path: /path/to/vlm/model_dir
  lm_host: '0.0.0.0'
  lm_port: 8002
  lm_pipeline_config: null
common:
  pipeline_type: demo
```

### How it works

```
LMDemo._prepare()
  → PipelineConfigResolver.resolve(model_dir)   # finds pipeline_config.json

LMDemo._run()
  → DemoServer(host, port, pipeline_config_path, lm_type)
      → UnifiedInference(pipeline_config_path)  # loads model once
      → HTTP server (blocks until Ctrl+C)
          LLM: GET /  → text chat UI
          VLM: GET /  → image-upload + chat UI
```

---

## Pipeline Config

Both pipelines require a `pipeline_config.json` registered in the central store
(`runner/lm/blocks/pipeline_configs/`). Generate it once per model family:

```bash
python tidlrunner/edgeai_tidlrunner/runner/lm/blocks/pipeline_configs/generate_pipeline_config.py \
    -m /path/to/model_dir
```

This auto-detects the model type, ONNX filenames, and decoder flags, then saves
e.g. `qwen3.json` or `qwen3_vl.json` to the central store. All subsequent runs
of both lmevaluate and lmdemo will resolve it automatically.

### Adding a new model family

1. Run `generate_pipeline_config.py -m <model_dir>` — it auto-generates the config.
2. If the model type is unknown, add an entry to `MODEL_TYPE_TO_FILENAME` in
   `generate_pipeline_config.py` and to `_MODEL_TYPE_MAP` in
   `pipeline_configs/__init__.py`.
