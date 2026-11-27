"""Load an Accelerate FSDP SHARDED_STATE_DICT checkpoint (``pytorch_model_fsdp_0``) into a model.

``torch.distributed.checkpoint.load`` fills a state dict *in place, only for the keys it is given*: loading into an
empty dict loads nothing, and ``load_state_dict(..., strict=False)`` then silently keeps the base weights. The
checkpoint keys also differ from the model's: Accelerate prefixes them with ``model.``, and PEFT's adapter name
(``default``) is not in the saved LoRA keys::

    checkpoint: model.base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
    PEFT model:       base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight

``load_fsdp_checkpoint`` maps every checkpoint key to a model key, loads them, and raises if any checkpoint tensor
has no counterpart or (LoRA) any adapter weight of the model is not in the checkpoint.
"""
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader

_ADAPTER = "default"


def _candidates(key: str):
    """Model-side names a checkpoint key may correspond to, most specific first."""
    stripped = key[len("model."):] if key.startswith("model.") else key
    for k in (stripped, key):
        yield k
        for part in (".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B."):
            if part in k and f"{part}{_ADAPTER}." not in k:
                yield k.replace(part, f"{part}{_ADAPTER}.", 1)


def load_fsdp_checkpoint(model: torch.nn.Module, fsdp_checkpoint_dir, lora: bool) -> dict:
    """Load the checkpoint into ``model``. Returns counts; raises on any mismatch."""
    fsdp_checkpoint_dir = Path(fsdp_checkpoint_dir)
    if not fsdp_checkpoint_dir.exists():
        raise FileNotFoundError(f"FSDP checkpoint not found: {fsdp_checkpoint_dir}")
    metadata = FileSystemReader(str(fsdp_checkpoint_dir)).read_metadata()
    model_sd = model.state_dict()

    to_load, mapping, unmatched = {}, {}, []
    for ck_key, meta in metadata.state_dict_metadata.items():
        if not hasattr(meta, "size"):  # non-tensor entries (bytes/objects)
            continue
        model_key = next((c for c in _candidates(ck_key) if c in model_sd), None)
        if model_key is None:
            unmatched.append(ck_key)
            continue
        to_load[ck_key] = torch.empty(meta.size, dtype=meta.properties.dtype)
        mapping[ck_key] = model_key
    if unmatched:
        raise RuntimeError(f"{len(unmatched)} checkpoint tensors have no counterpart in the model, e.g. {unmatched[:3]}; "
                           "check --full_ft and the LoRA settings (rank, target modules) against the training run")
    if not to_load:
        raise RuntimeError(f"no tensors found in {fsdp_checkpoint_dir}")

    dcp.load(to_load, checkpoint_id=str(fsdp_checkpoint_dir), no_dist=True)
    result = model.load_state_dict({mapping[k]: v for k, v in to_load.items()}, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected keys after mapping: {result.unexpected_keys[:3]}")

    if lora:
        expected = {k for k in model_sd if ".lora_" in k}
        missing = expected - set(mapping.values())
        if missing:
            raise RuntimeError(f"{len(missing)} LoRA weights of the model are not in the checkpoint, e.g. {sorted(missing)[:3]}")
    else:
        params = {n for n, _ in model.named_parameters()}
        missing = params - set(mapping.values())
        if missing:
            raise RuntimeError(f"{len(missing)} model parameters are not in the checkpoint, e.g. {sorted(missing)[:3]}")

    print(f"✓ Loaded {len(mapping)} tensors from {fsdp_checkpoint_dir}")
    return {"loaded": len(mapping)}
