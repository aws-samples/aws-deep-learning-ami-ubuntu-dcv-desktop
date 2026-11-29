"""Test a fine-tuned vision-language model: generate answers on the held-out split with vLLM and score them with
BERTScore against the reference answers.

The model is <output_dir>/final as saved by peft_accelerate.py (or cpt_accelerate.py): a LoRA adapter, which is merged
into the base model once and kept as <output_dir>/final.merged, or a full bf16 model, used as is. With --base_only the
base model itself is tested, for comparison.

Each test sample is the first turn of its conversation: the image and the first question, prompted with the
processor's chat template as in training; the reference is the first answer. Predictions are written to
<model dir>/predictions.jsonl. If the training run was tracked with MLflow (--tracking), the score is added to it
as eval_bertscore_f1.

  python multimodal/vision_language/test_checkpoint.py --output_dir results/Qwen/Qwen3-VL-8B-Instruct \\
      --test_path <data_dir>/test.jsonl
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from shared import tracking  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_id", default="Qwen/Qwen3-VL-8B-Instruct", help="base model (LoRA base, processor)")
    p.add_argument("--output_dir", default=None,
                   help="training output directory (default: ~/results/<model_id>); the model is its final/")
    p.add_argument("--model_path", default=None, help="test this model directory instead of <output_dir>/final")
    p.add_argument("--base_only", action="store_true", help="test the base model (no fine-tuning)")
    p.add_argument("--test_path", required=True, help="test.jsonl prepared by the training script")
    p.add_argument("--max_samples", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--tensor_parallel_size", type=int, default=8)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=8192)
    return p.parse_args()


def resolve_model(args):
    """(directory or model id vLLM loads, directory the run's predictions go to)."""
    if args.base_only:
        out = Path(args.output_dir or Path.home() / "results" / args.model_id) / "base_model_test"
        out.mkdir(parents=True, exist_ok=True)
        return args.model_id, out
    final = Path(args.model_path or Path(args.output_dir or Path.home() / "results" / args.model_id) / "final")
    if not final.is_dir():
        raise FileNotFoundError(f"no model directory {final}")
    if not (final / "adapter_config.json").exists():
        return str(final), final
    merged = final.parent / f"{final.name}.merged"
    if (merged / "config.json").exists() and any(merged.glob("*.safetensors")):
        print(f"Using merged model {merged}")
        return str(merged), final
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    print(f"Merging LoRA adapter {final} into {args.model_id} -> {merged}")
    t0 = time.time()
    base = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(final)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoProcessor.from_pretrained(str(final) if (final / "preprocessor_config.json").exists() or
                                  (final / "processor_config.json").exists() else args.model_id).save_pretrained(str(merged))
    del model, base
    gc.collect()
    print(f"Merged in {time.time() - t0:.0f}s")
    return str(merged), final


def first_turn(sample):
    """(chat messages for the first question, reference answer, has image) as format_conversation builds them."""
    conv = sample["conversations"]
    human = next(c for c in conv if c["from"] == "human")
    answer = next(c for c in conv[conv.index(human) + 1:] if c["from"] != "human")["value"]
    text, content = human["value"], []
    if "<image>" in text and sample.get("image"):
        for i, part in enumerate(text.split("<image>")):
            if i > 0:
                content.append({"type": "image"})
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
    else:
        content = [{"type": "text", "text": text.replace("<image>", "").strip()}]
    return [{"role": "user", "content": content}], answer, any(c["type"] == "image" for c in content)


def generate(args, model_dir, out_path):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    processor = AutoProcessor.from_pretrained(model_dir)
    llm = LLM(model=model_dir, tensor_parallel_size=args.tensor_parallel_size, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
              limit_mm_per_prompt={"image": 1}, trust_remote_code=True)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p if args.temperature > 0 else 1.0,
                            max_tokens=args.max_tokens)
    root = Path(args.test_path).parent
    samples = [json.loads(l) for l, _ in zip(open(args.test_path), range(args.max_samples))]
    t0, n_tokens = time.time(), 0
    with open(out_path, "w") as f:
        for i in range(0, len(samples), args.batch_size):
            batch, refs, prompts = samples[i:i + args.batch_size], [], []
            for s in batch:
                messages, ref, has_image = first_turn(s)
                # enable_thinking=False: answer directly, as SFT trained it (Qwen3.5's template otherwise opens a <think>
                # block); templates without thinking ignore it
                prompt = {"prompt": processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                                  enable_thinking=False)}
                if has_image:
                    prompt["multi_modal_data"] = {"image": Image.open(root / s["image"]).convert("RGB")}
                prompts.append(prompt)
                refs.append(ref)
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for s, p, ref, o in zip(batch, prompts, refs, outputs):
                n_tokens += len(o.outputs[0].token_ids)
                f.write(json.dumps({"image": s.get("image"), "question": first_turn(s)[0][0]["content"][-1].get("text", ""),
                                    "label": ref, "prediction": o.outputs[0].text}) + "\n")
            print(f"  {min(i + args.batch_size, len(samples))}/{len(samples)} samples", flush=True)
    dt = time.time() - t0
    print(f"Generated {len(samples)} answers in {dt:.0f}s ({n_tokens / dt:.0f} tokens/s, "
          f"{n_tokens / max(len(samples), 1):.0f} tokens/answer) -> {out_path}")
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def score(out_path):
    import evaluate
    rows = [json.loads(l) for l in open(out_path)]
    for r in rows[:3]:
        print(f"\nQ: {r['question'][:150]}\n  predicted: {r['prediction'][:250]}\n  reference: {r['label'][:250]}")
    f1 = evaluate.load("bertscore").compute(predictions=[r["prediction"] for r in rows],
                                            references=[r["label"] for r in rows], lang="en")["f1"]
    return sum(f1) / len(f1)


def main():
    args = parse_args()
    model_dir, pred_dir = resolve_model(args)
    out_path = Path(pred_dir) / "predictions.jsonl"
    print(f"Testing {model_dir} on {args.test_path} (up to {args.max_samples} samples)")
    generate(args, model_dir, out_path)
    f1 = score(out_path)
    print(f"\nBERTScore F1: {f1:.4f}")
    if not args.base_only:
        tracking.log_eval(pred_dir, {"eval_bertscore_f1": f1},
                          {"eval_test_path": args.test_path, "eval_samples": args.max_samples})


if __name__ == "__main__":
    main()
