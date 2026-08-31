#!/usr/bin/env bash
# Sync this repository to a remote GPU server for testing.
# All connection settings come from environment variables — nothing private is stored here:
#   REMOTE_HOST=user@host REMOTE_PORT=22 REMOTE_DIR=/path/on/remote/PuzzleGS bash scripts/rsync_to_remote.sh
set -euo pipefail

remote_host=${REMOTE_HOST:?set REMOTE_HOST, e.g. user@host}
remote_port=${REMOTE_PORT:-22}
remote_dir=${REMOTE_DIR:?set REMOTE_DIR, e.g. /path/on/remote/PuzzleGS}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${script_dir}"

rsync -az --delete --delete-delay --info=progress2 --human-readable \
    --exclude=".git" \
    --exclude=".venv" \
    --exclude="output" \
    --exclude="__pycache__" \
    --exclude="*.egg-info" \
    --exclude="build" \
    ./ \
    -e "ssh -p ${remote_port}" \
    "${remote_host}:${remote_dir}/"
