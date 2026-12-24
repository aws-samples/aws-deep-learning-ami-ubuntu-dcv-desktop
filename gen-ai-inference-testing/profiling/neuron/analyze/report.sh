#!/bin/bash
# report.sh <NAME> <DECODE_EXEC> [PREFILL_EXEC]  > analysis_<NAME>.txt
# Builds the per-profile analysis text from the outputs of capture/process_profile.sh:
#   $PROFILES_DIR/analysis/parquet_<NAME>/profiles/global/<NAME>@latest   (device trace tables)
#   $PROFILES_DIR/analysis/system_<NAME>.json                              (host/system trace)
# DECODE_EXEC / PREFILL_EXEC: execution_index of one decode and one prefill graph run; pick them
# from the prof_query.py table (prefill = the long, high-HBM execution; decode = the repeated short one).
# Needs python with duckdb + pandas + pyarrow: PY=/path/to/venv/bin/python (default python3).
N=$1; DEC=$2; PRE=$3; PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd); A=${PROFILES_DIR:-$HOME/profiles}/analysis; D=$A/parquet_$N/profiles/global/$N@latest
echo "## $N: per-execution"; $PY -I $HERE/prof_query.py $D
echo; echo "## decode step (exec $DEC)"; $PY -I $HERE/prof_decode.py $D $DEC | head -20; $PY -I $HERE/prof_layers.py $D $DEC
echo; echo "## kernel families (exec $DEC)"; $PY -I $HERE/prof_kernels.py $D $DEC
if [ -n "$PRE" ]; then echo; echo "## prefill step (exec $PRE)"; $PY -I $HERE/prof_decode.py $D $PRE | head -20; fi
echo; echo "## host timeline"; python3 -I $HERE/sys_timeline.py $A/system_$N.json | grep -v sample
