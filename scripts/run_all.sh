#!/usr/bin/env bash
# Reproduce every table and figure in results/.  Pass --quick for a short smoke run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
PY=${PYTHON:-python3}
$PY scripts/run_hamiltonians.py "$@"
$PY scripts/run_dissociation.py "$@"
$PY scripts/run_circuits_and_optimizers.py "$@"
$PY scripts/run_noise.py "$@"
