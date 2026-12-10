#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5-9B C-Vis experiment. See swift_grpo.sh for the Solver update.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m src.main --backbone qwen35 "$@"
