# Audio Models and Datasets (AM62D)

This guide covers how to run audio model pipelines in **edgeai-tidlrunner** on **AM62D** — sound classification and speech enhancement. AM62D compiles through the **TVM runtime** (`session_name: tvmrt`), offloading supported layers to the C7x DSP; these pipelines use the `*_config.yaml` configs.

## Supported Models

| Model    | Task                 | Dataset              | Input Shape        | TIDL                    |
| -------- | -------------------- | -------------------- | ------------------ | ----------------------- |
| VGGish11 | Sound classification | UrbanSound8K         | `(1, 1, 64, 126)`  | Yes (FP32→INT8, TVM rt) |
| YAMNet   | Sound classification | UrbanSound8K         | `(1, 1, 96, 64)`   | Yes (FP32→INT8, TVM rt) |
| GTCRN    | Speech enhancement   | VoiceBank-DEMAND-16k | `(1, 257, T, 2)`   | No (ARM CPU)            |
| GCRN     | Speech enhancement   | VoiceBank-DEMAND-16k | `(1, 2, 401, 161)` | Yes (INT16, AM62D)      |

## Expected Accuracy

Speech-enhancement metrics below are the **ARM CPU FP32 reference** values (`model_info.metric_reference` in each config); GCRN's on-device 16-bit TIDL accuracy is a feasibility trial and may differ.

| Model    | Hardware  | Dataset (samples)               | Metric                 | Value                   |
| -------- | --------- | ------------------------------- | ---------------------- | ----------------------- |
| VGGish11 | TIDL INT8 | UrbanSound8K fold-10 (837)      | top1 / top5 / f1_macro | 77.3% / 94.3% / 78.5%   |
| YAMNet   | TIDL INT8 | UrbanSound8K fold-10 (837)      | top1 / top5 / f1_macro | 54.5% / 89.6% / 54.6%   |
| GTCRN    | CPU FP32  | VoiceBank-DEMAND-16k test (824) | PESQ / STOI / SI-SDR   | 2.508 / 0.915 / 15.7 dB |
| GCRN     | CPU FP32  | VoiceBank-DEMAND-16k test (824) | PESQ / STOI / SI-SDR   | 2.246 / 0.922 / 17.7 dB |

## Prerequisites

The AM62D flow uses a dedicated venv and the TVM toolchain. Complete the [AM62D setup](setup_am62d.md) first — it creates the **`tidlrunner-am62d`** venv and `devices/setup_am62d.sh` installs the public 12.2 TVM wheel (`ti_tvm_am62x-3.0.0`, with bundled AM62D TIDL tools), the C7x CGT `6.2.1.LTS` and ARM GCC `15.2.rel1` cross-toolchains, and `tidlrunner[pc,audio]` (with the audio extras: `librosa`, `soundfile`, `scipy`, `pesq`, `pystoi`, `scikit-learn`).

Then, once per shell, source the toolchain env:

```bash
pyenv activate tidlrunner-am62d
source devices/am62d_env.sh                      # CPU TIDL tools (default)
# AM62D_TIDL_TOOLS=gpu source devices/am62d_env.sh  # GPU TIDL tools: faster host emulation, needs an NVIDIA driver
```

See [GPU TIDL tools](setup_am62d.md#gpu-tidl-tools-faster-host-emulation) for the trade-offs.

## Download Datasets

### UrbanSound8K (~5.6 GB) — sound classification

To download the UrbanSound8K dataset, run the script:

```bash
bash examples/audio/scripts/download_urbansound8k.sh
```

Downloads to: `data/datasets/UrbanSound8K/`

Expected structure:

```
data/datasets/UrbanSound8K/
  audio/
    fold1/ … fold10/
  metadata/
    UrbanSound8K.csv
```

### VoiceBank-DEMAND-16k (~2 GB) — speech enhancement

To download the VoiceBank-DEMAND-16k dataset, run the script:

```bash
python3 examples/audio/scripts/download_voicebank_demand.py
```

Downloads to: `data/datasets/VoiceBank-DEMAND-16k/`

Expected structure:

```
data/datasets/VoiceBank-DEMAND-16k/
  train/
    clean/   # p226_001.wav, …
    noisy/
  test/
    clean/
    noisy/
```

## Download Models

```bash
bash examples/audio/scripts/download_audio_models.sh
```

Downloads VGGish11, YAMNet, GTCRN, and GCRN from the TI model zoo.

> Models also auto-download at compile time via `.link` files — the script is optional.

Target layout:

```
data/configs/samples/models/audio/
  audio_classification/
    urbansound8k/
      vggish11.onnx
      yamnet.onnx
  speech_enhancement/
    voicebank_demand_16k/
      gtcrn_dns3.onnx
      gcrn_fixed_4sec.onnx
      gcrn_g16_fixed_4sec.onnx
      gcrn_g8_fixed_4sec.onnx
      gcrn_mod_g16_fixed_4sec.onnx
      gcrn_mod_g8_fixed_4sec.onnx
```

## Config File Locations

Each model has a single config file used for all pipelines (compile, infer, evaluate). AM62D uses the TVM runtime configs (GTCRN is ARM-only and uses a different runtime):

```
data/configs/samples/models/audio/
  audio_classification/
    urbansound8k/
      vggish11_config.yaml
      yamnet_config.yaml
  speech_enhancement/
    voicebank_demand_16k/
      gtcrn_dns3_config.yaml
      gcrn_fixed_4sec_config.yaml
      gcrn_g16_fixed_4sec_config.yaml
      gcrn_g8_fixed_4sec_config.yaml
      gcrn_mod_g16_fixed_4sec_config.yaml   # enc/dec modified
      gcrn_mod_g8_fixed_4sec_config.yaml    # enc/dec modified
```

## Running Pipelines

All commands are run from the repo root (`edgeai-tidlrunner/`) with the AM62D env sourced (`source devices/am62d_env.sh`; see Prerequisites). Each config sets `target_device: AM62D`, but pass `--target_device AM62D` on the command line too; the CLI default (AM62A) otherwise picks the wrong TIDL environment.

To run `infer` on the AM62D EVM instead of host emulation, activate the EVM venv first (`source ~/venv/tidlrunner/bin/activate`) in each new EVM shell; `am62d_env.sh` is not used there. See [Run inference on the EVM](setup_am62d.md#run-inference-on-the-evm).

### VGGish11 — Sound Classification

```bash
CFG=data/configs/samples/models/audio/audio_classification/urbansound8k/vggish11_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli infer    --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

### YAMNet — Sound Classification

```bash
CFG=data/configs/samples/models/audio/audio_classification/urbansound8k/yamnet_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli infer    --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

### GTCRN — Speech Enhancement (ARM CPU)

```bash
CFG=data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gtcrn_dns3_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli infer    --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

### GCRN — Speech Enhancement

GCRN compile takes much longer than the classifiers (INT16 calibration dominates; see `advanced_options:calibration_frames` and `calibration_iterations` in the config). Use the GPU TIDL tools if you have them. The same commands work for the other GCRN variants (`gcrn_g16`, `gcrn_g8`, `gcrn_mod_g16`, `gcrn_mod_g8`; set `CFG` to the variant's config).

```bash
CFG=data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gcrn_fixed_4sec_config.yaml
tidlrunner-cli compile  --config_path "$CFG" --target_device AM62D
tidlrunner-cli infer    --config_path "$CFG" --target_device AM62D
tidlrunner-cli evaluate --config_path "$CFG" --target_device AM62D
```

## Audio-Specific Settings

The following CLI arguments (and YAML config fields) control audio preprocessing. **All audio models now use explicit config** — the legacy `audio_model_type` dispatch has been removed.

| Argument           | YAML field                  | Default | Description                                                                                                                          |
| ------------------ | --------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `--sample_rate`    | `preprocess.sample_rate`    | `16000` | Audio sample rate in Hz                                                                                                              |
| `--audio_duration` | `preprocess.audio_duration` | `None`  | Clip duration in seconds; pad/crop the waveform to this length (VGGish11 and GCRN set 4.0 in their configs); unset = variable length |

**Explicit config required in YAML**:

### Sound Classification (VGGish11, YAMNet)

```yaml
preprocess:
  sample_rate: 16000
  audio_duration: 4.0 # optional; VGGish11 requires
  stft:
    n_fft: 1024 # or 512 for YAMNet
    hop_length: 512 # or 160 for YAMNet
    win_length: 1024 # or 400 for YAMNet
    window: "hann"
    center: true
    onesided: true
  mel:
    n_mels: 64
    fmin: 0.0 # or 125.0 for YAMNet
    fmax: 8000.0 # or 7500.0 for YAMNet
    htk: true
    power: 2.0 # or 1.0 for YAMNet
    log_offset: 1e-9 # or 0.001 for YAMNet
    normalize: null
  output:
    format: "ch_freq_time" # or "ch_time_freq" for YAMNet
    target_frames: 126 # VGGish11 only
    patch_frames: 96 # YAMNet only
```

### Speech Enhancement (GTCRN, GCRN)

```yaml
preprocess:
  sample_rate: 16000
  audio_duration: 4.0 # GCRN only
  stft:
    n_fft: 512 # or 320 for GCRN
    hop_length: 256 # or 160 for GCRN
    win_length: 512 # or 320 for GCRN
    window: "sqrt_hann" # or "hamming" for GCRN
    center: false # or true for GCRN
    onesided: true
    input_format: "freq_time_ri" # or "ri_time_freq" for GCRN
  output:
    format: "freq_time_ri" # or "ri_time_freq" for GCRN
```

| Model    | STFT window | Center | Output format  | Input format (postprocess) |
| -------- | ----------- | ------ | -------------- | -------------------------- |
| VGGish11 | Hann        | true   | `ch_freq_time` | N/A                        |
| YAMNet   | Hann        | true   | `ch_time_freq` | N/A                        |
| GTCRN    | sqrt-Hann   | false  | `freq_time_ri` | `freq_time_ri`             |
| GCRN     | Hamming     | true   | `ri_time_freq` | `ri_time_freq`             |

## TIDL Support Notes

- **VGGish11**: FP32 model; TIDL quantizes to INT8 via the TVM runtime at compile time (`tidl_offload: true`).
- **YAMNet**: FP32 model; TIDL quantizes to INT8 via the TVM runtime at compile time (`tidl_offload: true`).
- **GCRN**: Offloads to the AM62D C7x at 16-bit (`tensor_bits: 16`, `tidl_offload: true`) — an AM62D feasibility flow via the TVM runtime.
- **GTCRN**: Dynamic time axis (`T`) and unsupported operators; runs on ARM Cortex-A via ONNX Runtime (`tidl_offload: false`), so its config uses `session_name: onnxrt` instead of `tvmrt`.
