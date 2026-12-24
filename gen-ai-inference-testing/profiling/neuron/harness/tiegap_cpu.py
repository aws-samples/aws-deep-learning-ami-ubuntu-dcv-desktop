"""For each divergent prompt in a harness/check.py output, teacher-force the FP32 Hugging Face model on
prompt + reference prefix and report, at the divergence token, the reference token's probability and
the log-prob gap between the reference token and the server's token.
Verdict: near-tie (gap < 0.5, harmless BF16 rounding), clear error (p_ref > 0.9), otherwise divergent.

  tiegap_cpu.py <checkpoint dir> <check.json> <ref.json>

Runs on the host CPU in FP32 (about 4 bytes per parameter of RAM, e.g. ~122 GB for a 30B model);
any image with torch and transformers works, for example:
  docker run --rm -v $HOME/snapshots:/snapshots:ro -v $PWD:/d --entrypoint python3 openai_server-vllm:neuron \
      /d/tiegap_cpu.py /snapshots/huggingface/<model> /d/check.json /d/ref.json
"""
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, check_path, ref_path = sys.argv[1:4]
check = json.load(open(check_path))
ref = json.load(open(ref_path))
prompts = []
for c in check:  # one entry per distinct (prompt, divergence) across replicas
    if c["diverge_at"] is not None and c["got_ids"][c["diverge_at"]] >= 0:
        key = (c["prompt"], c["diverge_at"], c["got_ids"][c["diverge_at"]])
        if key not in prompts:
            prompts.append(key)
if not prompts:
    print("[]"); sys.exit(0)

tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
PROMPTS = [c["prompt"] for c in check[:len(ref)]]
res = []
for p, k, got in prompts:
    want = ref[PROMPTS.index(p)]
    ids = tok(p, return_tensors="pt").input_ids[0].tolist() + want[:k]
    with torch.no_grad():
        logits = model(torch.tensor([ids], device=model.device)).logits[0, -1].float()
    lp = torch.log_softmax(logits, -1)
    gap = (lp[want[k]] - lp[got]).item()
    res.append({"prompt": p, "diverge_at": k, "ref_token": tok.decode([want[k]]), "server_token": tok.decode([got]),
                "p_ref": lp[want[k]].exp().item(), "p_server": lp[got].exp().item(), "gap": gap,
                "verdict": "near-tie" if gap < 0.5 else ("clear error" if lp[want[k]].exp().item() > 0.9 else "divergent")})
print(json.dumps(res, indent=1))
