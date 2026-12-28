#!/usr/bin/env bash
# Usage: MODEL=/path/to/checkpoint bash scripts/serve_exact.sh
set -euo pipefail
exec bash "$(dirname "$0")/serve_v4.sh" exact
