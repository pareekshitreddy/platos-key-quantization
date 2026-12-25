#!/usr/bin/env bash
# Fetch the Plato's Key code at the commit we tested, then install pinned dependencies into .venv.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=63d7a210085e812b3787649b6773bb67dc847ed8
[ -d upstream/.git ] || git clone -q https://github.com/HazyResearch/platos-key upstream
git -C upstream checkout -q "$COMMIT"
PY=${PYTHON:-python3.12}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(), 'needs Apple Silicon (MPS)'; print('ready')"
