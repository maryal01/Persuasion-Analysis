#!/bin/bash
# T1 baseline and vote pretraining + T1, seeds 42, 43, 44, all in the setup of the original seed-42 runs
# (Scholar jobs 495819 / 495817): 2 GPUs (DDP), 1 pair per GPU x 16 accumulation = 32 pairs per step,
# gradient checkpointing on, bf16, 8,192 tokens, lr 2e-5, 3 epochs, best validation pairwise accuracy.
# Difference left: the code sets the seed before the model is built (the original code did not).
# Two jobs run at a time (GPU pairs 0,1 and 2,3). Nothing is pushed to the Hub.
#
# Usage (from the repo root, code of commit a783fde; HF token in $HF_TOKEN or the file $HF_TOKEN_FILE):
#   bash jobs/run_t1_original_setup.sh smoke
#   bash jobs/run_t1_original_setup.sh
set -euo pipefail
PY=${PY:-/data/tezcanb/envs/nlp-persuasion/bin/python}
SEEDS=${SEEDS:-"42 43 44"}
GPU_PAIRS=${GPU_PAIRS:-"0,1 2,3"}
LOGDIR=${LOGDIR:-logs_original_setup}
HF_CACHE=${HF_CACHE:-/data/tezcanb/persuasion/hf_cache}
export HF_HOME=$HF_CACHE HF_HUB_CACHE=$HF_CACHE/hub HF_DATASETS_CACHE=$HF_CACHE/datasets TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_TOKEN=${HF_TOKEN:-$(cat "${HF_TOKEN_FILE:-$HF_CACHE/token}")}
mkdir -p "$LOGDIR"
OLD=nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise
COMMON="--pairwise --bf16 --batch-size 1 --gradient-checkpointing --save-scores"

run() {  # run <gpus> <port> <args...>
  local gpus=$1 port=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpus $PY -m torch.distributed.run --nproc_per_node=2 --master_port "$port" scripts/train_delta.py "$@" $COMMON
}

if [[ "${1:-}" == "smoke" ]]; then
  run "${GPU_PAIRS%% *}" 29600 --dataset-config cmv --seed 43 --init-model $OLD --smoke
  exit 0
fi

QUEUE=$LOGDIR/queue.txt; LOCK=$LOGDIR/queue.lock; NEXT=$LOGDIR/next.txt
if [[ "${JOIN:-0}" != 1 ]]; then  # JOIN=1: help an already running queue with more GPU pairs
  : > "$QUEUE"
  for name in vote_all_t1 baseline; do for s in $SEEDS; do
    if [[ $name == vote_all_t1 ]]; then echo "${name}_seed$s|--dataset-config cmv --seed $s --init-model $OLD" >> "$QUEUE"
    else echo "${name}_seed$s|--dataset-config cmv --seed $s" >> "$QUEUE"; fi
  done; done
  echo 0 > "$NEXT"
fi
N=$(wc -l < "$QUEUE")

worker() {  # one GPU pair: pull the next queue line until none is left
  local gpus=$1 port=$2 i line tag args
  while :; do
    i=$(flock "$LOCK" bash -c "i=\$(cat $NEXT); echo \$((i+1)) > $NEXT; echo \$i")
    (( i < N )) || break
    line=$(sed -n "$((i+1))p" "$QUEUE"); tag=${line%%|*}; args=${line#*|}
    echo "[$(date -u +%FT%TZ)] gpus $gpus start $tag: $args" | tee -a "$LOGDIR/progress.log"
    if run "$gpus" "$port" $args > "$LOGDIR/$tag.log" 2>&1; then
      echo "[$(date -u +%FT%TZ)] gpus $gpus done  $tag" | tee -a "$LOGDIR/progress.log"
    else
      echo "[$(date -u +%FT%TZ)] gpus $gpus FAILED $tag (see $LOGDIR/$tag.log)" | tee -a "$LOGDIR/progress.log"
    fi
  done
}
port=${PORT0:-29610}
for pair in $GPU_PAIRS; do worker "$pair" $port & port=$((port+1)); sleep 30; done
wait
[[ "${JOIN:-0}" == 1 ]] || true
echo "queue worker done ($N runs in the queue)" | tee -a "$LOGDIR/progress.log"
