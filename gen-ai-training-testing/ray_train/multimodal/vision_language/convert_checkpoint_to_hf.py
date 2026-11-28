"""Convert a Ray Train VLM checkpoint (FSDP SHARDED_STATE_DICT) to Hugging Face format.

ray_train_vlm.py and cpt_ray_train_vlm.py save sharded FSDP checkpoints (<ray checkpoint>/checkpoint/
pytorch_model_fsdp_0), which neither from_pretrained nor shared/convert_checkpoint_to_hf.py (text models, causal LM)
can read. This rebuilds the training model (Qwen3-VL via the adapter registry, plus the same LoRA config for LoRA
runs), fills it from the checkpoint with fsdp_checkpoint.load_fsdp_checkpoint (which raises on any mismatch) and
saves it in bf16:

  LoRA, adapter only (default):  <ckpt>.hf_peft   load with PeftModel.from_pretrained(base, path)
  LoRA, --merge:                 <ckpt>.hf_model  adapter merged into the base weights
  full fine-tune / CPT (--full_ft): <ckpt>.hf_model

Usage:
  python multimodal/vision_language/convert_checkpoint_to_hf.py \\
      --checkpoints_dir results/Qwen-Qwen3-VL-8B-Instruct-vlm-sft [--merge]
  python multimodal/vision_language/convert_checkpoint_to_hf.py --full_ft \\
      --checkpoints_dir results/Qwen-Qwen3-VL-8B-Instruct-vlm-cpt
Pass the same --lora_rank / --lora_alpha / --lora_on_vision as training.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from adapters.registry import get_adapter_for_model  # noqa: E402
from fsdp_checkpoint import load_fsdp_checkpoint  # noqa: E402


def latest_checkpoint(checkpoints_dir: Path) -> Path:
    """Newest <checkpoints_dir>/checkpoint_*/checkpoint holding a sharded model."""
    found = [d / "checkpoint" for d in checkpoints_dir.glob("checkpoint_*")
             if (d / "checkpoint" / "pytorch_model_fsdp_0").is_dir()]
    if not found:
        raise FileNotFoundError(f"no checkpoint_*/checkpoint/pytorch_model_fsdp_0 under {checkpoints_dir}")
    return max(found, key=lambda p: p.stat().st_mtime)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints_dir", required=True, help="Ray run directory containing checkpoint_* dirs")
    ap.add_argument("--checkpoint", default=None, help="a specific <ray checkpoint>/checkpoint dir (default: newest)")
    ap.add_argument("--model_id", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--full_ft", action="store_true", help="the checkpoint is a full fine-tune or CPT (no LoRA)")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_on_vision", action="store_true")
    ap.add_argument("--merge", action="store_true", help="LoRA: merge the adapter into the base weights")
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(Path(args.checkpoints_dir))
    out = Path(args.output_dir or (str(ckpt) + (".hf_model" if (args.full_ft or args.merge) else ".hf_peft")))
    print(f"Checkpoint: {ckpt}\nOutput:     {out}")

    adapter = get_adapter_for_model(args.model_id)
    # the same model class training used (its parameter names are the checkpoint's)
    model = adapter.load_model(args.model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    processor = adapter.load_processor(args.model_id)

    if not args.full_ft:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=adapter.get_lora_target_modules(include_vision=args.lora_on_vision)))

    load_fsdp_checkpoint(model, ckpt / "pytorch_model_fsdp_0", lora=not args.full_ft)
    model = model.to(torch.bfloat16)
    if not args.full_ft and args.merge:
        model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    print(f"✓ Saved {'full model' if (args.full_ft or args.merge) else 'LoRA adapter'} to {out}")


if __name__ == "__main__":
    main()
