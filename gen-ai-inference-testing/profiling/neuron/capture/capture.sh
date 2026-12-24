#!/bin/bash
# capture.sh <PORT> <CONTAINER> <CONCURRENCY> <MAX_TOKENS> <NAME> [INFLIGHT_DELAY_S WINDOW_S]
# One profiling session against a running vLLM server started with PROFILE=1 (harness/serve.sh):
#   1. profile_load.py: POST /start_profile, run <CONCURRENCY> parallel requests, POST /stop_profile
#   2. fail fast if the runtime refused to start the profiler (e.g. buffer allocation failure)
#   3. wait for the NTFF to be written, then move the session dir + NEFF copies to $PROFILES_DIR/raw/<NAME>
# The container writes the profile as root, hence the sudo find/chown.
PORT=$1; CONTAINER=$2; C=$3; MT=$4; NAME=$5; DELAY=$6; WINDOW=$7   # DELAY/WINDOW: in-flight mode (profile_load.py)
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../config.sh"; P=$PROFILES_DIR
python3 -I "$HERE/profile_load.py" "$PORT" "$C" "$MT" $DELAY $WINDOW
sleep 3
if docker logs --since 30s "$CONTAINER" 2>&1 | grep -qE "Failed to start profiler|Failed to allocate .*profiler buffers"; then
  echo "PROFILER FAILED for $NAME"; exit 1
fi
for i in $(seq 1 60); do
  f=$(sudo find "$P" -maxdepth 3 -path "*/i-*" -name "*.ntff" 2>/dev/null | head -1)
  [ -n "$f" ] && break; sleep 5
done
sleep 30   # NTFF and protobufs are still being flushed when the first file appears
sudo chown -R "$(id -u):$(id -g)" "$P"
mkdir -p "$P/raw/$NAME"
mv "$P"/i-* "$P/raw/$NAME/"
cp -r "$P/neffs" "$P/raw/$NAME/neffs" 2>/dev/null
find "$P/raw/$NAME" -name "*.ntff" -printf "%s %p\n"
