#!/bin/bash
# wait_ready.sh <NAME> <PORT>
s=$(date +%s); while true; do
  if curl -sf -m 3 http://127.0.0.1:$2/v1/models >/dev/null; then echo "READY $1 after $(( $(date +%s)-s ))s"; docker logs $1 2>&1 | grep -E "compilation:" | tail -1; exit 0; fi
  if [ "$(docker inspect -f '{{.State.Running}}' $1 2>/dev/null)" != "true" ]; then echo "EXITED $1 after $(( $(date +%s)-s ))s"; docker logs $1 2>&1 | grep -E "Error|error" | grep -vE "Traceback|^\s+File" | tail -12; exit 1; fi
  sleep 15; done
