#!/bin/bash
# Queue every vote / case / discussion experiment, in dependency order, on Purdue RCAC.
#
# Before running (once):
#   1. Clone the repo on scratch and check out the branch:
#        cd $RCAC_SCRATCH && git clone https://github.com/maryal01/Persuasion-Analysis.git
#        cd Persuasion-Analysis
#   2. Make the Python env (see the header of jobs/scholar.sub or jobs/train.sub):
#        module load conda
#        conda create -y -p $RCAC_SCRATCH/persuasion-env python=3.12
#        $RCAC_SCRATCH/persuasion-env/bin/pip install -r requirements.txt
#   3. Be a member of the Hugging Face org nlp-final-project11 with write access (the datasets are
#      private, and --push-branch writes to the org's model repo), then
#        export HF_TOKEN=<your token>
#   4. Pick the cluster below (SUBMIT), run the smoke test, then run this script from the repo root:
#        bash jobs/run_vote_experiments.sh smoke
#        bash jobs/run_vote_experiments.sh
#
# Every job ends with --push-branch: a training run uploads its final model, metrics and scores, an evaluation
# its metrics and scores, once, to branch <run> of the public
# repo nlp-final-project11/nlp-project-modernbert (load with --init-from <repo>@<run>). Each job's metrics
# are also at the end of persuasion-<jobid>.out, and scores in outputs/<run>/scores-test.jsonl.
# Every run reads 8,192 tokens (--max-length 8192, so run names have -len8192).
#
# The runs in analysis/2026-12-01_vote-pretraining/ were made with this script at commit a783fde, when
# train_delta.py read 8,192 tokens by default and named these options --init-model, --eval-only (with
# --init-model) and --push. Their Hub branches carry the names of that version (e.g.
# cmv-pairwise-from-<model>, cmv-pairwise-eval-from-<model>); this version names the same runs
# cmv-pairwise-len8192-init-<model> and cmv-pairwise-len8192-eval-<model>.
# Training runs are queued as 3 chained 4-hour parts; a part that finds the run finished exits at once.
# If a run needs more parts, its dependents stay pending (DependencyNeverSatisfied): queue more parts with
# the same `train` line and resubmit the dependents.
set -euo pipefail

# --- cluster: keep one line ---
SUBMIT="jobs/scholar.sub"                    # Scholar: 2 x A40 per job
# SUBMIT="-A <account> jobs/train.sub"       # Gilbreth: 1 x A100-80GB per job (standby, 4 h)

# --- dataset revisions on the Hub branch t1-t2 (pinned commits) ---
REV_LM=0de2ac276e48e44172158faeeb0eaa48aad90edc   # cmv_vote_pairs_length_matched
REV_LMD=50e829f80c60f27cc6255e0e56c0b8ed2d277e76  # cmv_vote_pairs_length_matched_delta
REV_CASE=e0e076ab4b3d332e0a3d8bd440d2281de6da04b2 # cmv_case_pairs_top / _max / _relative
REV_DISC=93294962d28d6570b5f9c863db3c7d03eecd3284 # cmv_discussion, cmv_discussion_op_only
REV_DP=0f996bfc5568831d2b4a3d07f45c49f361c01752   # cmv_discussion_pairs_top / _max / _relative

# --- model folders that train_delta.py names (checked with --print-output-dir); later stages read
# --- them from outputs/ on this cluster, and the same names are the branches on the Hub
L="--max-length 8192"
OLD=nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise   # original vote model (own repo)
VOTE=outputs/cmv_vote_pairs_length_matched-pairwise-rev0de2ac2-len8192       # stage 1 (step 3)
disc_model() { echo "outputs/cmv_discussion_pairs_$1-pairwise-rev0f996bf-len8192-init-${VOTE#outputs/}"; }
case_model() { echo "outputs/cmv_case_pairs_$1-pairwise-reve0e076a-len8192-init-${VOTE#outputs/}"; }

: "${HF_TOKEN:?export HF_TOKEN first}"

# train <dependency job id or ""> <config> <args...>: 3 chained parts; prints the last part's job id
train() {
  local dep=$1; shift
  local j
  j=$(sbatch --parsable ${dep:+--dependency=afterok:$dep} $SUBMIT "$@")
  for i in 1 2; do j=$(sbatch --parsable --dependency=afterany:$j $SUBMIT "$@"); done
  echo "$j"
}
# once <dependency job id or ""> <model> <config> <args...>: one evaluation job that scores <model> on
# <config>'s test split; its metrics and scores are pushed to branch <run>-eval-<model name> of the model repo
once() {
  local dep=$1 model=$2; shift 2
  local short=${model%/}
  short=${short##*/}
  sbatch --parsable ${dep:+--dependency=afterok:$dep} $SUBMIT "$@" $L --eval-only "$model" \
    --tag "eval-${short#nlp-project-modernbert-}" --save-scores --push-branch
}

if [[ "${1:-}" == "smoke" ]]; then  # a 30-minute pipeline check; run this first
  sbatch -t 00:30:00 $SUBMIT cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise $L --bf16 --smoke
  exit 0
fi

# 1. Old vote model on the length-matched vote test: did it learn anything beyond length? (no training)
once "" $OLD cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise

# 2. Job A: reply-level delta pairs only (baseline for 3)
train "" cmv_vote_pairs_length_matched_delta --dataset-revision $REV_LMD --pairwise --bf16 --early-stopping 5 $L --save-scores --push-branch

# 3. Job B: reply-level vote + delta pairs = the shared stage 1
B=$(train "" cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise --bf16 --early-stopping 5 $L --save-scores --push-branch)

# 4. Stage-1 model on T1, no T1 training (compare with 58.2%)
once "$B" $VOTE cmv --pairwise

# 5. Stage 2 on challenger cases, one per vote label, each tested on T1 without T1 training
for label in top max relative; do
  C=$(train "$B" cmv_case_pairs_$label --dataset-revision $REV_CASE --pairwise --bf16 --early-stopping 5 $L --save-scores --push-branch --init-from $VOTE)
  once "$C" "$(case_model $label)" cmv --pairwise
done

# 6. T1 with the discussion (OP replies put back), and OP replies only, from ModernBERT-base
train "" cmv_discussion --dataset-revision $REV_DISC --pairwise --bf16 $L --save-scores --push-branch
train "" cmv_discussion_op_only --dataset-revision $REV_DISC --pairwise --bf16 $L --save-scores --push-branch

# 7. Stage 2 on discussion pairs, one per vote label; each is tested without T1 training on T1 with the
#    discussion (challenger + OP) and on plain T1 (challenger only), and fine-tuned on T1 with the discussion
for label in top max relative; do
  D=$(train "$B" cmv_discussion_pairs_$label --dataset-revision $REV_DP --pairwise --bf16 --early-stopping 5 $L --save-scores --push-branch --init-from $VOTE)
  once "$D" "$(disc_model $label)" cmv_discussion --dataset-revision $REV_DISC --pairwise
  once "$D" "$(disc_model $label)" cmv --pairwise
  train "$D" cmv_discussion --dataset-revision $REV_DISC --pairwise --bf16 $L --save-scores --push-branch --init-from "$(disc_model $label)"
done

# 8. Optional: old-style stage 2, the stage-1 model fine-tuned on T1 (compare with 67.6% / 67.9%)
train "$B" cmv --pairwise --bf16 $L --save-scores --push-branch --init-from $VOTE

echo "queued; watch with: squeue -u \$USER"
