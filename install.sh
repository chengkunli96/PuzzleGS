#!/usr/bin/env bash
# Build project-specific extensions from source in a clean checkout.
set -euo pipefail
cd "$(dirname "$0")"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python - <<'PY'
import importlib.util, sys, torch
print(sys.executable, torch.__version__, torch.version.cuda, flush=True)
for name in ('simple_knn','diff_gauss','diff_puzzle_rasterization','diff_puzzle_multichart'):
    if importlib.util.find_spec(name):
        raise SystemExit(f'{name} already exists. Use an empty project extension environment.')
PY
for package in simple-knn diff-gaussian-rasterization diff-puzzle-rasterization; do
    python -m pip install --no-cache-dir --no-build-isolation --no-deps --no-index -v "./src/submodules/$package"
done
python - <<'PY'
import hashlib, importlib, json, pathlib, sys, torch
for name in ('simple_knn','diff_gauss','diff_puzzle_rasterization','diff_puzzle_multichart'):
    path = pathlib.Path(importlib.import_module(name+'._C').__file__).resolve()
    assert path.is_relative_to(pathlib.Path(sys.prefix).resolve()), path
    print(json.dumps(dict(module=name, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
PY
