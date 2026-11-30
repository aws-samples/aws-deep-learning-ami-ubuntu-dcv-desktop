"""Adapter for the Qwen3.5 family: natively multimodal (image-text-to-text) models with a hybrid decoder.

Qwen3.5 decoders mix two kinds of layers: three of every four are Gated DeltaNet linear attention (projections
in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj) and every fourth is full attention (q/k/v/o_proj). The vision
encoder and the chat format (<|image_pad|> between <|vision_start|> and <|vision_end|>) are Qwen-VL's, so message
formatting, image processing and tokenization are inherited from QwenVLAdapter.

Linear attention runs fast with flash-linear-attention's Triton kernels (installed in Dockerfile.accelerate and
Dockerfile.ray_train); without them transformers falls back to a much slower PyTorch implementation.

The dense models are supported (0.8B to 27B, instruct and -Base). The MoE models (35B-A3B, 122B-A10B, 397B-A17B) are
not: their experts are fused parameter tensors, which LoRA on module names does not reach.
"""
from typing import List

import torch
from transformers import AutoModelForImageTextToText

from .qwen_vl_adapter import QwenVLAdapter


class Qwen35Adapter(QwenVLAdapter):

    @property
    def model_family(self) -> str:
        return "qwen3.5"

    @property
    def supported_models(self) -> List[str]:
        # matched as substrings of the model id, so the -Base variants are included
        return [
            "Qwen/Qwen3.5-0.8B",
            "Qwen/Qwen3.5-2B",
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.5-27B",
        ]

    def load_model(self, model_id: str, **kwargs):
        """Load with AutoModelForImageTextToText (Qwen3_5ForConditionalGeneration). flash_attention_2 applies to the
        full-attention layers; the linear-attention layers use flash-linear-attention when it is installed."""
        default_kwargs = {"dtype": torch.bfloat16, "attn_implementation": "flash_attention_2"}
        default_kwargs.update(kwargs)
        use_cache = default_kwargs.pop("use_cache", None)
        print(f"Loading Qwen3.5 model: {model_id}")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **default_kwargs)
        if use_cache is not None:
            model.config.use_cache = use_cache
            if hasattr(model.config, "text_config"):
                model.config.text_config.use_cache = use_cache
        try:
            import fla  # noqa: F401
        except ImportError:
            print("WARNING: flash-linear-attention is not installed; Qwen3.5's linear-attention layers will use the "
                  "slow PyTorch fallback (pip install flash-linear-attention)")
        return model

    def get_lora_target_modules(self, include_vision: bool = False) -> List[str]:
        """Module-name suffixes for LoRA (peft matches each name against the end of a module path)."""
        language_targets = [
            # full-attention layers
            "q_proj", "k_proj", "v_proj", "o_proj",
            # Gated DeltaNet linear-attention layers (in_proj_a / in_proj_b, one output per head, are left out)
            "in_proj_qkv", "in_proj_z", "out_proj",
            # MLP
            "gate_proj", "up_proj", "down_proj",
        ]
        if include_vision:
            # vision blocks: attn.qkv, attn.proj, mlp.linear_fc1 / linear_fc2 (linear_fc* also matches the merger)
            return language_targets + ["qkv", "proj", "linear_fc1", "linear_fc2"]
        return language_targets
