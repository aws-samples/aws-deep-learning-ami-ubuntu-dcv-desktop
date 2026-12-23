"""Greedy correctness check against a reference: 4 fixed prompts x 32 tokens, temperature 0, ignore_eos.

  check.py --make-ref REF.json PORT          write the reference token ids from a trusted server
                                             (for example the same model on vLLM for GPU)
  check.py REF.json PORT[,PORT...] OUT.json  compare one or more servers (replicas) with the reference

Prints "<matching prefix>/32" per prompt. OUT.json has one entry per (replica, prompt) with
diverge_at (None when all 32 tokens match) and got_ids; harness/tiegap_cpu.py reads it to tell a
near-tie (harmless) from a real error. MODEL env is the served model name (config.sh / model.env).
"""
import json, os, sys, urllib.request

PROMPTS = ["The capital of France is", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
           "Explain in one sentence why the sky is blue:", "1, 2, 3, 5, 8, 13,"]
N = 32
MODEL = os.environ["MODEL"]


def complete(port, prompt):
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": N, "temperature": 0,
                       "ignore_eos": True, "return_token_ids": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["choices"][0]


if sys.argv[1] == "--make-ref":
    json.dump([complete(sys.argv[3], p)["token_ids"] for p in PROMPTS], open(sys.argv[2], "w"))
    print(f"wrote {sys.argv[2]}")
    sys.exit(0)

ref = json.load(open(sys.argv[1]))
out = []
for replica, port in enumerate(sys.argv[2].split(",")):
    for p, r in zip(PROMPTS, ref):
        c = complete(port, p)
        ids = c["token_ids"]
        m = next((i for i, (a, b) in enumerate(zip(ids, r)) if a != b), len(r))
        out.append({"replica": replica, "port": int(port), "prompt": p, "text": c["text"], "match": m, "of": len(r),
                    "diverge_at": None if m == len(r) else m, "got_ids": ids})
        print(f"{m:2d}/{len(r)}  port {port}  {p[:30]!r:34} {c['text'][:70]!r}")
json.dump(out, open(sys.argv[3], "w"))
