#!/usr/bin/env bash
# Set up this repository on a new machine: a Python virtual environment with the pinned packages of
# requirements.txt, then a check of what the machine can run (GPU or not, Hugging Face access), and
# optionally the Webis-CMV-20 files that scripts/create_dataset.py reads.
#
# Usage, from the repository root (setup.sh at the top level calls this script from any folder):
#   bash scripts/setup.sh                      # creates .venv/ with uv, or else with the first Python 3.12+ it finds
#   PYTHON=3.13 bash scripts/setup.sh          # with uv: another Python version (default 3.12; 3.12 is the minimum)
#   PYTHON=/path/to/python3.12 bash scripts/setup.sh    # or this interpreter (with or without uv)
#   bash scripts/setup.sh --venv ~/envs/persuasion
#   bash scripts/setup.sh --data               # also downloads Webis-CMV-20 pairs.jsonl into cmv/ (18 MB)
#   bash scripts/setup.sh --data --threads     # and threads.jsonl (661 MB, 3.9 GB unpacked; cmv_thread* configs)
# Then: source .venv/bin/activate
#
# With uv installed (as in the course's grading container) the environment is made by `uv venv` and
# `uv pip install`; uv downloads the Python itself, so the machine needs none. Without uv, it uses PYTHON or
# the first of python3.12, python3.13, python3.14 and python3 that is 3.12 or newer (the pinned numpy needs 3.12),
# with `python -m venv` and pip. The data files are downloaded and unpacked by the environment's Python, so
# neither curl nor bunzip2 is needed. Apart from the uv or pip cache it writes only inside the repository and
# the --venv folder; rerunning it is safe.
set -euo pipefail

VENV=.venv
DATA=false
THREADS=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --venv) VENV=${2:?--venv needs a folder}; shift 2 ;;
        --data) DATA=true; shift ;;
        --threads) THREADS=true; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | grep '^#' | cut -c3-; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
done

if [[ ! -f requirements.txt || ! -f scripts/train_delta.py ]]; then
    echo "Run this from the repository root: bash scripts/setup.sh" >&2
    exit 1
fi

# 1. Environment
if command -v uv >/dev/null; then
    # uv creates the environment and installs into it; it fetches the Python too when the machine has none
    # (the grading container ships uv but no Python)
    if [[ ! -x $VENV/bin/python ]]; then
        python=${PYTHON:-3.12}
        echo "== creating $VENV with uv (Python $python)"
        uv venv --python "$python" "$VENV"
    fi
    echo "== installing requirements.txt into $VENV with uv (torch alone is about 1 GB on Linux)"
    uv pip install --python "$VENV/bin/python" -r requirements.txt
else
    echo "== uv is not installed: using python -m venv and pip"
    new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 12))' >/dev/null 2>&1; }
    if [[ -n ${PYTHON:-} ]]; then
        if ! new_enough "$PYTHON"; then
            echo "PYTHON=$PYTHON is missing or older than 3.12 (the pinned numpy needs 3.12)." >&2
            exit 1
        fi
    else  # python3 itself is older on many systems
        for candidate in python3.12 python3.13 python3.14 python3; do
            if command -v "$candidate" >/dev/null && new_enough "$candidate"; then
                PYTHON=$candidate
                break
            fi
        done
        if [[ -z ${PYTHON:-} ]]; then
            echo "No uv and no Python 3.12 or newer found (python3 is $(python3 --version 2>&1))." >&2
            echo "Install uv (https://docs.astral.sh/uv/) or a Python 3.12+, then rerun, naming the Python if needed:" >&2
            echo "  PYTHON=/path/to/python3.12 bash scripts/setup.sh" >&2
            exit 1
        fi
    fi
    if [[ ! -x $VENV/bin/python ]]; then
        echo "== creating $VENV with $("$PYTHON" --version)"
        "$PYTHON" -m venv "$VENV"
    fi
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    echo "== installing requirements.txt into $VENV (torch alone is about 1 GB on Linux)"
    "$VENV/bin/python" -m pip install --quiet -r requirements.txt
fi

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
    echo "== downloading $file from Zenodo (Webis-CMV-20, CC BY 4.0) and unpacking it into $out"
    # with the environment's Python, not curl and bunzip2: the grading container has no curl
    "$VENV/bin/python" - "https://zenodo.org/records/3778298/files/$file?download=1" "$out" <<'EOF'
import bz2, os, sys, urllib.request

url, out = sys.argv[1], sys.argv[2]
part = out + ".part"  # renamed when complete, so an interrupted download is not taken for the file
megabyte = 1 << 20
done, next_report = 0, 256 * megabyte
with urllib.request.urlopen(url, timeout=120) as response, bz2.open(response) as unpacked, open(part, "wb") as target:
    while chunk := unpacked.read(megabyte):
        target.write(chunk)
        done += len(chunk)
        if done >= next_report:
            print(f"   {done // megabyte} MB unpacked", file=sys.stderr)
            next_report += 256 * megabyte
os.replace(part, out)
print(f"   {out}: {done / megabyte:.0f} MB")
EOF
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
