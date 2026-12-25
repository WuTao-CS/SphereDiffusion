#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec bash bash/train.sh --resume checkpoints/paper/last.ckpt "$@"
