#!/usr/bin/env bash
# Record one part of the v2 dataset with the cutlery state machine.
#
#   scripts/collection_v2/run_part.sh <preset> <place_offset> <part> <seed> <num_demos>
#
# RECONSTRUCTED: the script that recorded v2 lived only on the collection VM, which no longer exists.
# This version runs the command written in the role-B experiment log (git 991a679, 2026-12-18) and
# prints the same "CMD preset=... part=... " and "EXIT=<code>" lines that check_parts.py and
# merge_when_done.sh look for. It has not been run in this form.
#
# Run each part in its own tmux session and keep its log, for example
#   tmux new -s B-v2-base_a
#   scripts/collection_v2/run_part.sh v1 0.12 base_a 42 105 2>&1 | tee ~/logs/B-v2-base_a.log
# Parallel processes need their own --dataset_file (the HDF5 lock), which is why the part name is in it.
# Stop with Ctrl+C only: a killed recorder leaves a dataset that cannot be loaded.

if [ $# -ne 5 ]; then
  echo "usage: $0 <preset> <place_offset> <part> <seed> <num_demos>" >&2
  exit 2
fi
PRESET=$1 OFFSET=$2 PART=$3 SEED=$4 N=$5
cd "$(dirname "$0")/../.." || exit 1
source scripts/sim_env.sh >/dev/null
HF_USER=${HF_USER:-AIphysicalteam4}

echo "CMD preset=$PRESET part=$PART place_offset=$OFFSET seed=$SEED num_demos=$N" \
  "git=$(git rev-parse --short HEAD) start=$(date -u +%FT%TZ)"
CUTLERY_POSE_PRESET=$PRESET CUTLERY_PLACE_OFFSET=$OFFSET \
python scripts/datagen/generate.py \
  --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_envs 5 --num_demos "$N" \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id "$HF_USER/Cutlery_Arrangement_v2_$PART" \
  --dataset_file "./datasets/dataset_v2_$PART.hdf5" \
  --seed "$SEED"
code=$?
echo "EXIT=$code end=$(date -u +%FT%TZ)"
exit $code
