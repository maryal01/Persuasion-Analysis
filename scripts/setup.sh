#!/usr/bin/env bash
# Set up this repository on a new machine: a Python virtual environment with the pinned packages of
# requirements.txt, then a check of what the machine can run (GPU or not, Hugging Face access), and
# optionally the Webis-CMV-20 files that scripts/create_dataset.py reads.
#
# Usage, from the repository root (Python 3.10 or newer; 3.12 is what the project used):
#   bash scripts/setup.sh                      # creates .venv/ with python3
#   PYTHON=python3.12 bash scripts/setup.sh    # pick the interpreter
#   bash scripts/setup.sh --venv ~/envs/persuasion
#   bash scripts/setup.sh --data               # also downloads Webis-CMV-20 pairs.jsonl into cmv/ (18 MB)
#   bash scripts/setup.sh --data --threads     # and threads.jsonl (661 MB, 3.9 GB unpacked; cmv_thread* configs)
# Then: source .venv/bin/activate
#
# On Purdue's clusters use conda instead, as described in the header of jobs/train.sub.
set -euo pipefail

VENV=.venv
DATA=false
THREADS=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --venv) VENV=$2; shift 2 ;;
        --data) DATA=true; shift ;;
        --threads) THREADS=true; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
done

if [[ ! -f requirements.txt || ! -f scripts/train_delta.py ]]; then
    echo "Run this from the repository root: bash scripts/setup.sh" >&2
    exit 1
fi

PYTHON=${PYTHON:-python3}
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "$PYTHON is missing or older than 3.10; set PYTHON=<path to python3.10+>" >&2
    exit 1
fi

# 1. Environment
if [[ ! -x $VENV/bin/python ]]; then
    echo "== creating $VENV with $("$PYTHON" --version)"
    "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
echo "== installing requirements.txt into $VENV (torch alone is about 1 GB on Linux)"
"$VENV/bin/python" -m pip install --quiet -r requirements.txt

# 2. What this machine can run
echo "== checking the environment"
"$VENV/bin/python" - <<'EOF'
import os
import torch, transformers, datasets
from huggingface_hub import HfApi

print(f"torch {torch.__version__}, transformers {transformers.__version__}, datasets {datasets.__version__}")
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.0f} GB. Full training runs use 4 rows per step at 4,096 "
          "tokens (sized for an 80 GB A100); on a smaller GPU pass --batch-size 1 or 2.")
elif torch.backends.mps.is_available():
    print("No CUDA GPU; Apple MPS is available: inference and --smoke runs work, full training is too slow.")
else:
    print("No GPU: inference (scripts/predict.py) and --smoke runs work on the CPU, full training does not.")

api = HfApi()
model_repo = "nlp-final-project11/nlp-project-modernbert"
try:
    branches = [b.name for b in api.list_repo_refs(model_repo).branches if b.name != "main"]
    print(f"Hub: the public model repo {model_repo} has {len(branches)} model branches (no token needed).")
except Exception as e:
    print(f"Hub: could not reach {model_repo} ({type(e).__name__}); check the internet connection.")

token = os.environ.get("HF_TOKEN")
try:
    api.dataset_info("nlp-final-project11/persuasion-datasets", token=token)
    print("Hub: your Hugging Face token can read the private dataset repo, so loading configs from the Hub works.")
except Exception:
    print("Hub: no access to the private dataset repo nlp-final-project11/persuasion-datasets"
          + (" (HF_TOKEN is not set)." if not token else " with this HF_TOKEN.")
          + " Build the configs locally instead: create_dataset.py --save-dir data, then train_delta.py --dataset-dir data.")
EOF

# 3. Raw data (optional)
download() {  # download <file in the Webis-CMV-20 Zenodo record>: into cmv/, unpacked
    local file=$1 out=cmv/${1%.bz2}
    if [[ -s $out ]]; then
        echo "== $out already exists"
        return
    fi
    mkdir -p cmv
    echo "== downloading $file from Zenodo (Webis-CMV-20, CC BY 4.0)"
    curl -L --fail --progress-bar -o "cmv/$file" "https://zenodo.org/records/3778298/files/$file?download=1"
    bunzip2 -f "cmv/$file"
}
if $DATA; then
    download pairs.jsonl.bz2
    if $THREADS; then download threads.jsonl.bz2; fi
    echo "The DDO configs (ddo_switch, ddo_undecided) need ddo/debates.json from the DDO corpus of"
    echo "Durmus & Cardie (2019), which is not downloaded here."
fi

echo
echo "Done. Activate the environment with:  source $VENV/bin/activate"
echo "Then see 'Quick start' in README.md."
