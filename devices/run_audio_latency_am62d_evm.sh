#!/usr/bin/env bash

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

##################################################################
# Minimal on-target AM62D audio latency benchmark (process time only:
# no DDR pass, no copy time).
#
# Run ON THE AM62D TARGET from anywhere, with the tidlrunner venv active.
# Models must already be compiled (work_dirs/compile/AM62D/).
#
# Usage:
#   devices/run_audio_latency_am62d_evm.sh                 # all default audio models
#   devices/run_audio_latency_am62d_evm.sh cfg1.yaml ...   # only these configs
# Env: NUM_FRAMES (default 10), GTCRN_BENCH_SECONDS (default 4).
# Output: work_dirs/benchmark_reports/<timestamp>/{<model>.log,summary.md}
##################################################################
set -uo pipefail

# Resolve user-supplied config paths before changing to the repo root.
ARGS=()
for a in "$@"; do ARGS+=("$(realpath "$a")"); done
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DEFAULT=(
  "data/configs/samples/models/audio/audio_classification/urbansound8k/vggish11_config.yaml"
  "data/configs/samples/models/audio/audio_classification/urbansound8k/yamnet_config.yaml"
  "data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gtcrn_dns3_config.yaml"
  "data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gcrn_mod_g16_fixed_4sec_config.yaml"
  "data/configs/samples/models/audio/speech_enhancement/voicebank_demand_16k/gcrn_mod_g8_fixed_4sec_config.yaml"
)
MODELS=("${DEFAULT[@]}")
[ $# -gt 0 ] && MODELS=("${ARGS[@]}")
NUM_FRAMES=${NUM_FRAMES:-10}
GTCRN_SECONDS=${GTCRN_BENCH_SECONDS:-4}   # variable-length model: fix the clip length

OUT="work_dirs/benchmark_reports/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
FAILED=(); RAN=()
for cfg in "${MODELS[@]}"; do
  [ -f "$cfg" ] || { echo "ERROR: config not found: $cfg"; FAILED+=("$cfg"); continue; }
  RAN+=("$cfg")
  name=$(basename "$cfg" _config.yaml)
  extra=(); [ "$name" = gtcrn_dns3 ] && extra=(--audio_duration "$GTCRN_SECONDS")
  echo "== $name =="
  tidlrunner-cli infer --config_path "$cfg" --target_device AM62D --num_frames "$NUM_FRAMES" \
    --display_benchmark ${extra[@]+"${extra[@]}"} 2>&1 | tee "$OUT/$name.log" \
    || { echo "WARNING: $name failed; if the C7x runtime crashed, reboot the EVM before continuing."; FAILED+=("$name"); }
done

GTCRN_SECONDS=$GTCRN_SECONDS python3 - "$OUT" ${RAN[@]+"${RAN[@]}"} <<'EOF'
import os, sys, yaml
from pathlib import Path
out, cfgs = Path(sys.argv[1]), sys.argv[2:]
pfx = 'INFO: model infer done. output is in: '
rows = ['| model | audio_per_call_s | wall_clock_ms | c7x_core_ms | rtf |', '| --- | ---: | ---: | ---: | ---: |']
f = lambda v: 'N/A' if v is None else f'{v:.3f}'
for c in cfgs:
    name = Path(c).stem.removesuffix('_config')
    cfg = yaml.safe_load(Path(c).read_text())
    pre = cfg.get('preprocess') or {}
    offload = bool((cfg.get('session') or {}).get('tidl_offload'))   # False = Arm-only, C7x unused
    dur = pre.get('audio_duration') or (float(os.environ['GTCRN_SECONDS']) if name == 'gtcrn_dns3' else None)
    pf = (pre.get('output') or {}).get('patch_frames')
    if not dur and pf:
        dur = pf * pre['stft']['hop_length'] / pre['sample_rate']
    log = out / f'{name}.log'
    dirs = [l[len(pfx):].strip() for l in log.read_text(errors='replace').splitlines() if l.startswith(pfx)] if log.is_file() else []
    res = {}
    if dirs and (Path(dirs[-1]) / 'result.yaml').is_file():
        res = (yaml.safe_load((Path(dirs[-1]) / 'result.yaml').read_text()) or {}).get('result') or {}
    wall = res.get('infer_time_invoke_ms')
    c7x = res.get('infer_time_core_ms') if offload else None   # Arm-only model: no C7x time
    rtf = f'{wall / 1000 / dur:.3f}' if wall is not None and dur else 'N/A'
    rows.append(f"| {name} | {f'{dur:.2f}' if dur else 'N/A'} | {f(wall)} | {f(c7x)} | {rtf} |")
text = '\n'.join(rows)
(out / 'summary.md').write_text(
    '# AM62D Audio Latency Summary\n\n' + text +
    '\n\n- `audio_per_call_s`: seconds of audio processed by one inference call.\n'
    '- `wall_clock_ms`: end-to-end time of one inference call as seen by Python '
    '(`session.run_inference`), averaged over the frames. Includes Arm-side overhead '
    '(rpmsg, copies, Python). For Arm-only models this is the full processing time.\n'
    '- `c7x_core_ms`: time spent executing the model on the C7x DSP (TIDL subgraphs plus '
    'TVM-generated C7x ops), measured on the device, averaged over the frames. '
    'Excludes Arm-side overhead, so it is a lower bound of `wall_clock_ms`. '
    '`N/A` = model runs entirely on the Arm A53 cores (no C7x offload, e.g. GTCRN), so there is no C7x time.\n'
    '- `rtf`: real-time factor = (`wall_clock_ms` / 1000) / `audio_per_call_s`; below 1 is faster than real time.\n')
print('\n' + text + f'\n\nINFO: summary written to {out}/summary.md')
EOF
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "ERROR: failed: ${FAILED[*]}"
  exit 1
fi
