#!/usr/bin/env bash

set -euo pipefail

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

echo
echo "Install complete."
echo "Run: ./.venv/bin/python test_code/baisc_env.py"
echo "Run: ./.venv/bin/python test_code/num_calculation.py"
echo "Run: ./.venv/bin/python test_code/transformer.py"
