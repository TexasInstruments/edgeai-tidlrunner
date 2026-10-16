# LM Demo

Interactive web chat server for LLM and VLM ONNX models.

## Requirements

```bash
pip install onnxruntime-gpu transformers pillow numpy
pip install -e tidlrunner/
```

> Do not install both `onnxruntime` and `onnxruntime-gpu` — the CPU build shadows the GPU one.

## Setup

Generate `pipeline_config.json` for your model if it doesn't already have one:

```bash
python tidlrunner/edgeai_tidlrunner/runner/lm/pipelines/lmdemo_/generate_pipeline_config.py \
    -m /path/to/model_dir
```

## Usage

**LLM:**
```bash
tidlrunner-cli lmdemo --config_path data/configs/samples/llm_demo.yaml
```

**VLM:**
```bash
tidlrunner-cli lmdemo --config_path data/configs/samples/vlm_demo.yaml
```

Open `http://localhost:<lm_port>` in a browser. The model loads at startup — chat is available immediately.

## Config keys

| Key | Default | Description |
|---|---|---|
| `session.model_path` | — | Model directory containing `pipeline_config.json` |
| `session.lm_type` | `llm` | `llm` or `vlm` |
| `session.lm_port` | `8080` | HTTP port |
| `session.lm_host` | `0.0.0.0` | Bind address |
| `session.lm_pipeline_config` | `null` | Explicit path to `pipeline_config.json` (auto-detected if null) |

## SSH tunnel (remote device)

```bash
ssh -L 8080:localhost:8080 user@device
# then open http://localhost:8080
```
