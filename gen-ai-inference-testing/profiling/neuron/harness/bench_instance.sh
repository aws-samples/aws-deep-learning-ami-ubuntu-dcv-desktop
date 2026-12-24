#!/bin/bash
# bench_instance.sh <OUTDIR> <SHAPE in:out> <CONC per replica> <NREP>: one vllm bench client per replica, all
# started at once, against ports BASE_PORT..BASE_PORT+NREP-1 (BASE_PORT default 8000). Prints instance
# throughput (sum) and the worst and median replica p99 TTFT and ITL.
source "$(dirname "$0")/../config.sh"
BASE_PORT=${BASE_PORT:-8000}
OUT=$(realpath -m "$1")/$(echo $2 | tr : _)_c$3; mkdir -p "$OUT"
for i in $(seq 0 $(($4-1))); do
  mkdir -p "$OUT/r$i"
  docker run -d --name bench-r$i --rm --network host -v "$BENCH_DIR":/bench:ro -v "$SNAPSHOTS_DIR":/snapshots:ro -v "$OUT/r$i":/results \
   -e BASE_URL=http://127.0.0.1:$((BASE_PORT+i)) -e MODEL="$MODEL" -e TOKENIZER="$TOKENIZER" -e RESULTS_DIR=/results \
   -e SHAPES="$2" -e CONCURRENCIES="$3" -e SEED_BASE=$((1000*i+$3)) --entrypoint bash "$TOOLS_IMAGE" -c "bash /bench/run_vllm_bench.sh > /results/bench.log 2>&1" >/dev/null
done
while docker ps --format '{{.Names}}' | grep -q '^bench-r'; do sleep 10; done
for i in $(seq 0 $(($4-1))); do docker run --rm -v "$BENCH_DIR":/bench:ro -v "$OUT/r$i":/results --entrypoint python "$TOOLS_IMAGE" /bench/parse_results.py --results-dir /results > "$OUT/r$i/parse.log" 2>&1; done
python3 -I - "$OUT" "$4" <<'PY'
import csv, sys
out, n = sys.argv[1], int(sys.argv[2]); rows = [next(csv.DictReader(open(f"{out}/r{i}/slo_table.csv"))) for i in range(n)]
f = lambda k: [float(r[k]) for r in rows]
tp = f('ss_out_throughput'); ttft = f('ss_ttft_p99_ms'); itl = f('ss_itl_p99_ms')
print(f"{out.split('/')[-1]}: instance {sum(tp):.0f} tok/s ({n} replicas, {min(tp):.0f}-{max(tp):.0f} each); "
      f"p99 TTFT worst {max(ttft):.0f} ms median {sorted(ttft)[n//2]:.0f}; p99 ITL worst {max(itl):.1f} ms median {sorted(itl)[n//2]:.1f}")
PY
