#!/bin/bash
# seed 42 reruns of the two first-experiment configurations (checkpoints not available); same flags as jobs/run_t1_seeds_local.sh
cd /data/datasets/tezcanb/work/vp-seeds
export HF_HOME=/data/datasets/tezcanb/cache HF_HUB_CACHE=/data/datasets/tezcanb/cache/hf_hub HF_DATASETS_CACHE=/data/datasets/tezcanb/cache/hf_datasets XDG_CACHE_HOME=/data/datasets/tezcanb/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
PY=/data/datasets/tezcanb/conda_envs/persuasion_analysis_cu126/bin/python
L=/data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/logs
C="--pairwise --bf16 --batch-size 1 --save-scores"
CUDA_VISIBLE_DEVICES=0 $PY -I scripts/train_delta.py --dataset-config cmv --seed 42 $C > $L/baseline_seed42.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -I scripts/train_delta.py --dataset-config cmv --seed 42 --init-model nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise $C > $L/vote_all_t1_seed42.log 2>&1 &
wait; echo "seed 42 reruns finished" >> $L/progress.log
