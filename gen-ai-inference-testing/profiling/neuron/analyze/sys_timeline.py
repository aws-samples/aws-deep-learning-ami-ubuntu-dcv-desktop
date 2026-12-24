# sys_timeline.py <system_<name>.json>: host submit times and submit-to-submit period (nrt_model_submit),
# and device execution durations (nc_exec_running). Host overhead per step is roughly period - device duration.
import json, sys
d = json.load(open(sys.argv[1])); ev = d["trace_event"]
def rows(name): return sorted((e for e in ev if e["name"] == name), key=lambda e: e["timestamp"])
sub = rows("nrt_model_submit"); run = rows("nc_exec_running")
print("nc_exec_running sample:", {k: v for k, v in run[0].items() if k not in ("instance_id",)})
print("nrt_model_submit sample:", {k: v for k, v in sub[0].items() if k not in ("instance_id",)})
t0 = sub[0]["timestamp"]; prev_end = None
print(f"{'#':>2} {'submit_ms':>9} {'submit_dur':>10} {'period_ms':>9}  model")
for i, s in enumerate(sub):
    end = s["timestamp"] + s.get("duration", 0)
    gap = (s["timestamp"] - prev_end) / 1e6 if prev_end else 0
    print(f"{i:2d} {(s['timestamp']-t0)/1e6:9.2f} {s.get('duration',0)/1e6:10.2f} {gap:9.2f}  {s.get('model_name', s.get('nc_model_id', s.get('model_id','')))}")
    prev_end = end
print("\nDevice execution (nc_exec_running) per step:")
pairs = []
for i, r in enumerate(run):
    print(f"{i:2d} start_ms {(r['timestamp']-t0)/1e6:8.2f} dur_ms {r['duration']/1e6:7.2f} core {r.get('device_core_idx')} exec {r.get('exec_id')} {r['model_name'][-8:]}")
