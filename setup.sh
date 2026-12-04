#!/bin/sh
# Sets up the environment with uv (or, where uv is missing, with python -m venv and pip): the entry point the
# course asks for, at the top level of the repository.
# It calls scripts/setup.sh, which does the work and documents the options, and can be run from any folder:
#   bash setup.sh             # .venv/ with the packages of requirements.txt, then a check of GPU and Hub access
#   bash setup.sh --data      # also downloads Webis-CMV-20's pairs.jsonl into cmv/ (18 MB), for the Quick start
#   bash setup.sh --help
# Then: source .venv/bin/activate, and see 'Quick start' in README.md.
# Plain sh on purpose, so that `sh setup.sh` works too (sh is dash on Ubuntu); scripts/setup.sh itself needs bash.
set -eu
cd "$(dirname "$0")"
exec bash scripts/setup.sh "$@"
