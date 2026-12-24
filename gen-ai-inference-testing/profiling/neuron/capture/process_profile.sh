#!/bin/bash
# process_profile.sh <raw-name>: neuron-explorer exports for $PROFILES_DIR/raw/<name> into $PROFILES_DIR/analysis:
# system_<name>.json (host/system trace), summary_<name>.json, parquet_<name>/ (device trace tables).
source "$(dirname "$0")/../config.sh"; P=$PROFILES_DIR
N=$1; S=$(ls -d "$P/raw/$N"/i-*/*); cp "$P/raw/$N"/neffs/*/*/*.neff "$S"/ 2>/dev/null
R=${S#$P/}; A=/profiles/analysis; mkdir -p "$P/analysis"
docker run --rm -v "$P":/profiles --entrypoint bash "$TOOLS_IMAGE" -c "
neuron-explorer view -d /profiles/$R --ignore-device-profile --output-format json --output-file $A/system_$N.json --disable-ui >/dev/null 2>&1
neuron-explorer view -d /profiles/$R --output-format summary-json --disable-ui > $A/summary_$N.json 2>/dev/null
neuron-explorer view -d /profiles/$R --ignore-system-profile --ignore-nc-buf-usage --output-format parquet --data-path $A/parquet_$N --ingest-only --disable-ui --display-name $N > $A/parquet_$N.log 2>&1
echo done $N"
sudo chown -R "$(id -u):$(id -g)" "$P"
