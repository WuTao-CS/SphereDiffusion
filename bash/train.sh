#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec python train.py --save-path checkpoints/paper \
    --num-workers 10 \
    --config-file models/cldm_v15_clip_new_resize_contrastive_dcn3_rotate.yaml \
    --pretrain models/control_sd15_ini_resize_zero_dcn3_constractive.ckpt \
    --bs 4 --rotate --x 10 --y 10 --z 360 "$@"
