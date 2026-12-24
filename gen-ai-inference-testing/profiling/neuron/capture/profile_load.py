# profile_load.py <port> <concurrency> <max_tokens> [inflight_delay_s] [window_s]
# Default: POST /start_profile, run <concurrency> parallel requests (~100-token prompt), then POST /stop_profile.
# In-flight mode (inflight_delay_s given): start the requests first, wait inflight_delay_s (prefills done, decode
# running), then profile for window_s seconds only. Use it for batch > 1 decode: the device trace holds ~8.39M
# events (2^23) and one 2,048-token prefill alone is ~5-6M, so a capture that includes the prefills has no room left.
# Set max_tokens large enough that decode is still running at the end of the window.
# MODEL env: served model name (required). PROMPT_WORDS env: prompt length in words (default 50, ~100 tokens).
import json, os, sys, threading, urllib.request, time
port, c, mt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
delay = float(sys.argv[4]) if len(sys.argv) > 4 else None
window = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
model = os.environ["MODEL"]
post = lambda path, body=None: urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else b"", {"Content-Type": "application/json"}, method="POST")).read()
prompt = " ".join(["hello world"] * int(os.environ.get("PROMPT_WORDS", "50")))  # short: one cheap prefill, then decode
def req(): post("/v1/completions", {"model": model, "prompt": prompt, "max_tokens": mt, "temperature": 0, "ignore_eos": True})
ths = [threading.Thread(target=req) for _ in range(c)]
t = time.time()
if delay is None:
    post("/start_profile"); [x.start() for x in ths]; [x.join() for x in ths]; post("/stop_profile")
    print(f"c={c} max_tokens={mt} wall {time.time()-t:.2f}s")
else:
    [x.start() for x in ths]; time.sleep(delay)
    t1 = time.time(); post("/start_profile"); time.sleep(window); post("/stop_profile"); t2 = time.time()
    [x.join() for x in ths]
    print(f"c={c} max_tokens={mt} in-flight: profiled {t1-t:.2f}-{t2-t:.2f}s after start; total {time.time()-t:.2f}s")
