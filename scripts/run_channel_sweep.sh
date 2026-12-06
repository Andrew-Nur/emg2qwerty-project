#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1

case "${1:-}" in
  tds)  model=tds_conv_ctc_channels; presets="spread8 spread4 spread2 single1" ;;
  lstm) model=lstm_ctc_channels;     presets="all16 spread8 spread4 spread2 single1" ;;
  *) echo "Usage: [PRESETS=\"...\"] $0 <tds|lstm> [hydra overrides]"; exit 1 ;;
esac
shift

for channels in ${PRESETS:-$presets}; do
  dir="logs/channel_ablation/${model%%_*}_${channels}"
  mkdir -p "$dir"
  python -m emg2qwerty.train user=single_user model="$model" \
    transforms=log_spectrogram_channels channels="$channels" trainer.max_epochs=40 \
    hydra.run.dir="$dir" hydra.job.chdir=true "$@" 2>&1 | tee -a "$dir/train.log"
done
