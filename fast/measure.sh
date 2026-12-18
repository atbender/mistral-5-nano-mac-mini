#!/bin/bash
set -euC
cd "$(dirname "$0")/.."
out=${1:-"fast/$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$out"
sky='Explain in two sentences why the sky is blue. Use simple language.'
math='What is 17 times 19? Reply with just the number.'
run_trial() {
  local key=$1 question=$2
  shift 2
  .venv/bin/python -u "$@" --prompt "$question" --tokens 224 --chunk 8 --zero --overlap > "$out/$key.jsonl"
  .venv/bin/python - "$out/$key.jsonl" <<'PY'
import sys,json
d=json.loads(open(sys.argv[1]).readlines()[-1])
print(sys.argv[1], d['tok_s'],d['decode_tokens'],d['finished'],d['text'])
PY
}
run_trial sky_base "$sky" run.py --threads 6
run_trial sky_fast "$sky" fast/run_fast.py --threads 10
run_trial sky_three "$sky" fast/run_fast.py --three --threads 10
run_trial math_base "$math" run.py --threads 6
run_trial math_fast "$math" fast/run_fast.py --threads 10
run_trial math_three "$math" fast/run_fast.py --three --threads 10
run_trial sky_repeat "$sky" fast/run_fast.py --threads 10
