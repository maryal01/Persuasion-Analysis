#!/usr/bin/env bash
# Sets up the environment with uv: the entry point the course asks for, at the top level of the repository.
# It calls scripts/setup.sh, which does the work and documents the options, and can be run from any folder:
#   bash setup.sh             # .venv/ with the packages of requirements.txt, then a check of GPU and Hub access
#   bash setup.sh --data      # also downloads Webis-CMV-20's pairs.jsonl into cmv/ (18 MB), for the Quick start
#   bash setup.sh --help
# Then: source .venv/bin/activate, and see 'Quick start' in README.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec bash scripts/setup.sh "$@"
