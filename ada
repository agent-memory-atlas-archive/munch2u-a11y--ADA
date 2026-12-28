#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1
exec "${STREAM_PYTHON:-python3}" -B -u core/live.py "$@"
