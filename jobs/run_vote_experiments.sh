#!/bin/bash
# Queue every vote / case / discussion experiment, in dependency order, on Purdue RCAC.
#
# Before running (once):
#   1. Clone the repo on scratch and check out the branch:
#        cd $RCAC_SCRATCH && git clone https://github.com/maryal01/Persuasion-Analysis.git
#        cd Persuasion-Analysis && git checkout vote-pretraining
#   2. Make the Python env (see the header of jobs/scholar.sub or jobs/train.sub):
#        module load conda
#        conda create -y -p $RCAC_SCRATCH/persuasion-env python=3.12
#        $RCAC_SCRATCH/persuasion-env/bin/pip install -r requirements.txt
#   3. Be a member of the Hugging Face org nlp-final-project11 with write access (the datasets are
#      private, and --push writes to the org's model repo), then
#        export HF_TOKEN=<your token>
#   4. Pick the cluster below (SUBMIT), run the smoke test, then run this script from the repo root:
#        bash jobs/run_vote_experiments.sh smoke
#        bash jobs/run_vote_experiments.sh
#
# Every job ends with --push: a training run uploads its final model, metrics and scores, an evaluation its
# metrics and scores, once, to branch <run> of the public
# repo nlp-final-project11/nlp-project-modernbert (load with --init-model <repo>@<run>). Each job's metrics
# are also at the end of persuasion-<jobid>.out, and scores in outputs/<run>/scores-test.jsonl.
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
OLD=nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise   # original vote model (own repo)
VOTE=outputs/cmv_vote_pairs_length_matched-pairwise-rev0de2ac2               # stage 1 (step 3)
disc_model() { echo "outputs/cmv_discussion_pairs_$1-pairwise-rev0f996bf-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2"; }
case_model() { echo "outputs/cmv_case_pairs_$1-pairwise-reve0e076a-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2"; }

: "${HF_TOKEN:?export HF_TOKEN first}"

# train <dependency job id or ""> <config> <args...>: 3 chained parts; prints the last part's job id
train() {
  local dep=$1; shift
  local j
  j=$(sbatch --parsable ${dep:+--dependency=afterok:$dep} $SUBMIT "$@")
  for i in 1 2; do j=$(sbatch --parsable --dependency=afterany:$j $SUBMIT "$@"); done
  echo "$j"
}
# once <dependency job id or ""> <config> <args...>: one evaluation job; its metrics and scores are pushed
# to branch <run> (ending in -eval...) of the model repo
once() {
  local dep=$1; shift
  sbatch --parsable ${dep:+--dependency=afterok:$dep} $SUBMIT "$@" --save-scores --push
}

if [[ "${1:-}" == "smoke" ]]; then  # a 30-minute pipeline check; run this first
  sbatch -t 00:30:00 $SUBMIT cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise --bf16 --smoke
  exit 0
fi

# 1. Old vote model on the length-matched vote test: did it learn anything beyond length? (no training)
once "" cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise --eval-only --init-model $OLD

# 2. Job A: reply-level delta pairs only (baseline for 3)
train "" cmv_vote_pairs_length_matched_delta --dataset-revision $REV_LMD --pairwise --bf16 --early-stopping 5 --save-scores --push

# 3. Job B: reply-level vote + delta pairs = the shared stage 1
B=$(train "" cmv_vote_pairs_length_matched --dataset-revision $REV_LM --pairwise --bf16 --early-stopping 5 --save-scores --push)

# 4. Stage-1 model on T1, no T1 training (compare with 58.2%)
once "$B" cmv --pairwise --eval-only --init-model $VOTE

# 5. Stage 2 on challenger cases, one per vote label, each tested on T1 without T1 training
for label in top max relative; do
  C=$(train "$B" cmv_case_pairs_$label --dataset-revision $REV_CASE --pairwise --bf16 --early-stopping 5 --save-scores --push --init-model $VOTE)
  once "$C" cmv --pairwise --eval-only --init-model "$(case_model $label)"
done

# 6. T1 with the discussion (OP replies put back), and OP replies only, from ModernBERT-base
train "" cmv_discussion --dataset-revision $REV_DISC --pairwise --bf16 --save-scores --push
train "" cmv_discussion_op_only --dataset-revision $REV_DISC --pairwise --bf16 --save-scores --push

# 7. Stage 2 on discussion pairs, one per vote label; each is tested without T1 training on T1 with the
#    discussion (challenger + OP) and on plain T1 (challenger only), and fine-tuned on T1 with the discussion
for label in top max relative; do
  D=$(train "$B" cmv_discussion_pairs_$label --dataset-revision $REV_DP --pairwise --bf16 --early-stopping 5 --save-scores --push --init-model $VOTE)
  once "$D" cmv_discussion --dataset-revision $REV_DISC --pairwise --eval-only --init-model "$(disc_model $label)"
  once "$D" cmv --pairwise --eval-only --init-model "$(disc_model $label)"
  train "$D" cmv_discussion --dataset-revision $REV_DISC --pairwise --bf16 --save-scores --push --init-model "$(disc_model $label)"
done

# 8. Optional: old-style stage 2, the stage-1 model fine-tuned on T1 (compare with 67.6% / 67.9%)
train "$B" cmv --pairwise --bf16 --save-scores --push --init-model $VOTE

echo "queued; watch with: squeue -u \$USER"
