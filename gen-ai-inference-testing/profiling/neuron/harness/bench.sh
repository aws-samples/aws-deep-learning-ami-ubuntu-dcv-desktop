#!/bin/bash
# bench.sh <PORT> <OUTDIR> [CONCURRENCIES] [SHAPES]: the repo's bench/run_vllm_bench.sh and parse_results.py
# against one server; prints one line per (shape, concurrency). SHAPES are in:out pairs.
source "$(dirname "$0")/../config.sh"
PORT=${1:?PORT}; OUT=$(realpath -m "${2:?OUTDIR}"); mkdir -p "$OUT"
docker run --rm --network host -v "$BENCH_DIR":/bench:ro -v "$SNAPSHOTS_DIR":/snapshots:ro -v "$OUT":/results \
 -e BASE_URL=http://127.0.0.1:$PORT -e MODEL="$MODEL" -e TOKENIZER="$TOKENIZER" -e RESULTS_DIR=/results \
 -e SHAPES="${4:-1024:128 4096:256}" -e CONCURRENCIES="${3:-1 2 4 8}" --entrypoint bash "$TOOLS_IMAGE" /bench/run_vllm_bench.sh > "$OUT/bench.log" 2>&1
docker run --rm -v "$BENCH_DIR":/bench:ro -v "$OUT":/results --entrypoint python "$TOOLS_IMAGE" /bench/parse_results.py --results-dir /results > "$OUT/parse.log" 2>&1
python3 -I - "$OUT/slo_table.csv" <<'PY'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r['input_len']+'/'+r['output_len'], 'c'+r['concurrency'], 'tok/s', round(float(r['ss_out_throughput'])), 'TTFT99', round(float(r['ss_ttft_p99_ms'])), 'ITL99', round(float(r['ss_itl_p99_ms']),1), 'ITL50', round(float(r['ss_itl_p50_ms']),1))
PY
