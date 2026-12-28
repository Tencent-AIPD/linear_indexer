#!/bin/bash
# Warm up a freshly started DSv4 service: force all lazy JIT compilations
# (TileLang MHC kernels etc.) to happen BEFORE the eval harness sends
# traffic, so no request ever hits a compile stall.
#
# Usage: bash warmup_service.sh [port] [model_id]
set -euo pipefail
PORT="${1:-8000}"
MODEL_ID="${2:-dsv4-B1024}"
BASE="http://127.0.0.1:${PORT}/v1"
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

echo "Waiting for service on :${PORT} ..."
until curl -sf "${BASE}/models" > /dev/null; do sleep 5; done
echo "Service is up. Sending warmup requests ..."

# Payloads go through files: long prompts exceed the kernel's single-argument
# size limit when passed inline to curl.
make_payload() {  # $1 = word count, $2 = output file
  python3 - "$1" "$2" "$MODEL_ID" << 'PYEOF'
import json, sys
words, out, model = int(sys.argv[1]), sys.argv[2], sys.argv[3]
prompt = "Please summarize the following text. " + "lorem ipsum dolor sit amet " * words
json.dump({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 8,
    "temperature": 0,
}, open(out, "w"))
PYEOF
}

# A spread of prompt lengths to cover kernel specializations seen in traffic.
# Distinct payload files per iteration: background curls must not race the
# next write.
for words in 50 500 2000 6000; do
  make_payload "$words" "$TMPD/long_${words}.json"
  curl -s "${BASE}/chat/completions" -H 'Content-Type: application/json' \
    --data @"$TMPD/long_${words}.json" > /dev/null &
done

# A concurrent burst so mixed-batch code paths compile too.
python3 - "$TMPD/short.json" "$MODEL_ID" << 'PYEOF'
import json, sys
json.dump({
    "model": sys.argv[2],
    "messages": [{"role": "user", "content": "What is 17 plus 25? Answer briefly."}],
    "max_tokens": 8,
    "temperature": 0,
}, open(sys.argv[1], "w"))
PYEOF
for i in 1 2 3 4 5 6 7 8; do
  curl -s "${BASE}/chat/completions" -H 'Content-Type: application/json' \
    --data @"$TMPD/short.json" > /dev/null &
done
wait
echo "Warmup done (all lazy compiles triggered). Service is ready for eval."
