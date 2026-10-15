# LM Evaluation Benchmark

Accuracy benchmarking for ONNX LLM and VLM models via
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (LLM)
and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (VLM).

---

## Setup

```bash
pip install -r tidlrunner/edgeai_tidlrunner/runner/lm/pipelines/lmevaluate_/requirements.txt
pip install -e tidlrunner/   # install tidlrunner itself
```

> **Note:** Install only `onnxruntime-gpu` **or** `onnxruntime` — not both.
> Having both causes the CPU package to shadow the GPU one.
> For nvfp4 / fp16 quantised models, `onnxruntime-gpu` is required.

---

## LLM Evaluation

### Via tidlrunner CLI (recommended)

```bash
tidlrunner-cli evaluate --config data/configs/samples/llm_evaluate.yaml
```

Edit `data/configs/samples/llm_evaluate.yaml` to set:
- `session.model_path` — path to the ONNX model file
- `common.lm_tasks` — comma-separated task names (e.g. `arc_easy,mmlu`)
- `common.lm_batch_size` — batch size (64 is a good default for LLMs)

### Directly via run_eval.py

```bash
python ti_llm_benchmark/run_eval.py \
    --model /path/to/model.onnx \
    --tasks arc_easy \
    --num_fewshot 0 \
    --batch_size 64

# With a config file
python ti_llm_benchmark/run_eval.py --config llm_settings.yaml

# Limit to first N samples (for quick smoke-test)
python ti_llm_benchmark/run_eval.py --model /path/to/model.onnx \
    --tasks mmlu --limit 10
```

### Common LLM tasks

| Task | Description |
|---|---|
| `arc_easy` / `arc_challenge` | AI2 Reasoning Challenge |
| `mmlu` | Massive Multitask Language Understanding |
| `hellaswag` | Commonsense NLI |
| `winogrande` | Winograd schema |
| `gsm8k` | Grade-school math (generative) |
| `boolq` | Boolean QA |

---

## VLM Evaluation

### Via tidlrunner CLI (recommended)

```bash
tidlrunner-cli evaluate --config data/configs/samples/vlm_evaluate.yaml
```

Edit `data/configs/samples/vlm_evaluate.yaml` to set:
- `session.model_path` — path to the VLM model directory
- `common.lm_tasks` — comma-separated task names (e.g. `mme,mmbench`)
- `common.lm_batch_size` — typically `1` for VLMs

### Directly via run_eval.py

```bash
python ti_vlm_benchmark/run_eval.py \
    --model_dir /path/to/vlm_model_dir \
    --tasks mme \
    --batch_size 1

# With a config file
python ti_vlm_benchmark/run_eval.py --config vlm_settings.yaml

# Limit samples
python ti_vlm_benchmark/run_eval.py --model_dir /path/to/vlm_model_dir \
    --tasks mmbench --limit 100 --log_samples
```

### Common VLM tasks

| Task | Description |
|---|---|
| `mme` | MME perception and cognition benchmark |
| `mmbench` / `mmbench_cn` | MMBench multimodal reasoning |
| `pope` | Polling-based object probing |
| `scienceqa` | Science question answering |
| `textvqa` | Text reading in natural images |
| `chartqa` | Chart understanding |

---

## Output

Results are written to `work_dirs/` (tidlrunner CLI) or `eval_results/` (direct CLI):

```
eval_results/
  llm/<model_family>/onnx/<variant>/<task>/run_YYYYMMDD_HHMMSS/
    results_<N>shot.json    ← full lm-eval results
    run_config.json         ← model path, tasks, hyperparams, timestamp

  vlm/<model_family>/onnx/<variant>/<task>/run_YYYYMMDD_HHMMSS/
    *_results.json
    *_samples_<task>.jsonl  (when --log_samples)
```

---

## Troubleshooting

**`DequantizeLinear` error on GPU with nvfp4 model**
→ Pin `onnxruntime-gpu==1.25.0`. Versions ≥1.31 have a regression with nvfp4.

**`CUDAExecutionProvider` not available despite onnxruntime-gpu being installed**
→ Both `onnxruntime` and `onnxruntime-gpu` are installed; the CPU one shadows the GPU one.
Fix: `pip uninstall onnxruntime`

**`ImportError: lm_eval not found`**
→ `pip install lm_eval>=0.4.3`

**`ImportError: lmms_eval not found`**
→ `pip install lmms-eval`
