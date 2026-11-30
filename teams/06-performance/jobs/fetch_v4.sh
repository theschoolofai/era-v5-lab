#!/usr/bin/env bash
# Lab 5 1(b): fetch V4 (The-School-of-AI/LLM) at the pinned commit for models/v4_kas.py. Unpatched: nothing is changed.
#   bash jobs/fetch_v4.sh            # -> ${G6_V4_ROOT:-~/.cache/era-perf/v4-LLM-2c18402e}
# DeltaNet needs flash-linear-attention at V4's pin (requirements/stable-cu128.txt):
#   pip install --no-deps "flash-linear-attention @ git+https://github.com/fla-org/flash-linear-attention@d792da6dd544d28980205817b20535500c3f243e" einops transformers
set -euo pipefail
COMMIT=2c18402e6394de37b7d6b1a1655c7ca878ad377f
ROOT="${G6_V4_ROOT:-$HOME/.cache/era-perf/v4-LLM-${COMMIT:0:8}}"
if [[ ! -d "$ROOT/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/The-School-of-AI/LLM "$ROOT"
fi
git -C "$ROOT" fetch --quiet origin "$COMMIT" || true
git -C "$ROOT" checkout --quiet --detach "$COMMIT"
test "$(git -C "$ROOT" rev-parse HEAD)" = "$COMMIT"
echo "V4 at $ROOT, commit $(git -C "$ROOT" rev-parse HEAD)"
