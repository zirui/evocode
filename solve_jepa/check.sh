#!/bin/sh
set -eu
cd "$(dirname "$0")"
uv run eval.py v1.py
uv run eval.py solution.py
uv run eval.py solution.py --split test
