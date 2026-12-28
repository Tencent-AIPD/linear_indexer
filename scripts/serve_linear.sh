#!/usr/bin/env bash
# Usage: MODEL=/path/to/checkpoint DSV4_TWOSTAGE_DEFAULT_B=512 bash scripts/serve_linear.sh
set -euo pipefail
exec bash "$(dirname "$0")/serve_v4.sh" linear
