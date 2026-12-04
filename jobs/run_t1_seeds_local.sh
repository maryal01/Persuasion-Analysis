#!/bin/bash
# T1 vote-pretraining: seeds 43 and 44 of the five prioritised configurations, on the GPUs of one machine
# (no Slurm). Jobs are taken from a queue in priority order, one job per GPU; reuses the pretrained models
# on the Hub (no pretraining is repeated) and does not --push anything. Each run writes outputs/<run>/
# (run names carry -seed<N>, so seed 42's outputs and Hub branches are never overwritten).
#
# Ran at commit 3aa6fb8 (branch vote-pretraining-seeds), with the train_delta.py from before the merge with main.
# On main that script names --init-model --init-from and reads 4,096 tokens unless --max-length 8192 is passed,
# so this file does not run unchanged there: to rerun it, check out 3aa6fb8.
#
# Usage (from the repo root; token in ~/.cache/huggingface/token or HF_TOKEN):
#   bash jobs/run_t1_seeds_local.sh smoke      # 4-step pipeline check of the two-stage config
#   bash jobs/run_t1_seeds_local.sh            # all 10 runs, one per free GPU in GPUS
set -euo pipefail
PY=${PY:-/data/datasets/tezcanb/conda_envs/persuasion_analysis_cu126/bin/python}
GPUS=${GPUS:-"0 1 2 3"}
SEEDS=${SEEDS:-"43 44"}
LOGDIR=${LOGDIR:-/data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/logs}
export HF_HOME=/data/datasets/tezcanb/cache HF_HUB_CACHE=/data/datasets/tezcanb/cache/hf_hub
export HF_DATASETS_CACHE=/data/datasets/tezcanb/cache/hf_datasets XDG_CACHE_HOME=/data/datasets/tezcanb/cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}
mkdir -p "$LOGDIR"

REPO=nlp-final-project11/nlp-project-modernbert
REV_DISC=93294962d28d6570b5f9c863db3c7d03eecd3284        # cmv_discussion (as the seed-42 runs)
LM=cmv_vote_pairs_length_matched-pairwise-rev0de2ac2     # stage 1, length-matched (branch of $REPO)
DISC_TOP=cmv_discussion_pairs_top-pairwise-rev0f996bf-from-$LM   # stage 2 on discussions, label top
OLD=nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise   # first vote model (own repo)

# The settings of the seed-42 runs; batch 1 pair x 32 accumulation = 32 pairs per step (the A40 setting of
# jobs/scholar.sub; the 4 x 8 of the A100 runs does not fit 48 GB at 8,192 tokens). No --early-stopping, as
# every T1-format run. Not --push: the models, metrics and scores stay in outputs/.
COMMON="--pairwise --bf16 --batch-size 1 --save-scores"

# name|dataset config + extra args, in priority order (longest, most important first)
jobs_for_seed() {
  local s=$1
  echo "twostage_disc_top|cmv_discussion --dataset-revision $REV_DISC --init-model $REPO@$DISC_TOP --seed $s"
  echo "modernbert_op_replies|cmv_discussion --dataset-revision $REV_DISC --seed $s"
  echo "lm_vote_t1|cmv --init-model $REPO@$LM --seed $s"
  echo "vote_all_t1|cmv --init-model $OLD --seed $s"
  echo "baseline|cmv --seed $s"
}

if [[ "${1:-}" == "smoke" ]]; then
  CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY -I scripts/train_delta.py --dataset-config cmv_discussion --dataset-revision $REV_DISC \
    --init-model $REPO@$DISC_TOP --seed 43 $COMMON --smoke
  exit 0
fi

# queue: all seeds of a config together, two-stage first
QUEUE=$LOGDIR/queue.txt; : > "$QUEUE"
for name in twostage_disc_top modernbert_op_replies lm_vote_t1 vote_all_t1 baseline; do
  for s in $SEEDS; do jobs_for_seed $s | grep "^$name|" >> "$QUEUE"; done
done
LOCK=$LOGDIR/queue.lock; NEXT=$LOGDIR/next.txt; echo 0 > "$NEXT"
N=$(wc -l < "$QUEUE")

worker() {  # one GPU: pull the next queue line until none is left
  local gpu=$1 i line name args
  while :; do
    i=$(flock "$LOCK" bash -c "i=\$(cat $NEXT); echo \$((i+1)) > $NEXT; echo \$i")
    (( i < N )) || break
    line=$(sed -n "$((i+1))p" "$QUEUE"); name=${line%%|*}; args=${line#*|}
    local tag="${name}_seed$(echo "$args" | grep -o 'seed [0-9]*' | cut -d' ' -f2)"
    echo "[$(date -u +%FT%TZ)] gpu $gpu start $tag: $args" | tee -a "$LOGDIR/progress.log"
    if CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_delta.py --dataset-config $args $COMMON > "$LOGDIR/$tag.log" 2>&1; then
      echo "[$(date -u +%FT%TZ)] gpu $gpu done  $tag" | tee -a "$LOGDIR/progress.log"
    else
      echo "[$(date -u +%FT%TZ)] gpu $gpu FAILED $tag (see $LOGDIR/$tag.log)" | tee -a "$LOGDIR/progress.log"
    fi
  done
}
for g in $GPUS; do worker "$g" & sleep 20; done
wait
echo "all $N runs finished" | tee -a "$LOGDIR/progress.log"
