import dataclasses
import os
import shutil
# Help minimize fragmentation for the dual-engine setup
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_TIMEOUT"] = "3600"  # 1 hour timeout
os.environ["NCCL_BLOCKING_WAIT"] = "1"  # Better error reporting

import argparse
import json
import re
import time
import tempfile
import gc
from dataclasses import dataclass, field, fields, MISSING
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the framework dir, for shared/
from shared import tracking

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed, gather_object, broadcast_object_list
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel
from vllm import LLM, SamplingParams

# Ray for vLLM isolation
import ray
from dataset_module import HFDatasetConfig, prepare_datasets


def save_ppo_policy(accelerator, policy_with_value, state_dict, tokenizer, save_path, config):
    """Write policy (LoRA adapter or full model) + value head + tokenizer; main process only."""
    save_path = Path(save_path)
    accelerator.unwrap_model(policy_with_value).save_pretrained(save_path, state_dict=state_dict)
    tokenizer.save_pretrained(save_path)
    if not config.full_ft:
        # the adapter applies to the SFT model, not to hf_model_id (convention used by is_peft_checkpoint users)
        (save_path / "base_model.txt").write_text(str(config.sft_model_path))


def find_latest_converted_checkpoint(checkpoints_dir: str) -> str:
    """Find the latest converted checkpoint (.hf_model or .hf_peft)."""
    ckpt_dir_path = Path(checkpoints_dir)
    if not ckpt_dir_path.exists():
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")
    
    converted_ckpts = []
    for d in ckpt_dir_path.glob("checkpoint-*"):
        if d.is_dir() and re.search(r'\.(hf_model|hf_peft)$', d.name):
            match = re.match(r'checkpoint-(\d+)', d.name)
            if match:
                converted_ckpts.append((int(match.group(1)), str(d)))
    
    if not converted_ckpts:
        raise FileNotFoundError(
            f"No converted checkpoints found in {checkpoints_dir}. "
            f"Please run convert_checkpoint_to_hf.py first."
        )
    
    converted_ckpts.sort(key=lambda x: x[0])
    return converted_ckpts[-1][1]


def is_peft_checkpoint(checkpoint_path: str) -> bool:
    """Check if checkpoint is a PEFT adapter."""
    return checkpoint_path.endswith('.hf_peft') or Path(checkpoint_path).joinpath('adapter_config.json').exists()


# --- Ray-based vLLM Engine Actor with Tensor Parallelism ---
@ray.remote(num_gpus=8)  # Request all 8 GPUs for tensor parallelism
class VLLMEngineActor:
    """
    Ray actor that wraps a vLLM engine with tensor parallelism.
    Uses all GPUs together for distributed inference.
    Multiple training ranks can call this single actor concurrently.
    """
    
    def __init__(self, model_path: str, base_model_id: str, tensor_parallel_size: int = 8, gpu_memory_utilization: float = 0.3,
                 max_lora_rank: int = 0):
        """Initialize vLLM engine with tensor parallelism."""
        self.temp_dir = None
        
        # CRITICAL: Clear ALL distributed training environment variables
        # These are inherited from the parent Accelerate process
        distributed_vars = [
            'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'GROUP_RANK',
            'MASTER_ADDR', 'MASTER_PORT',
            'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME',
            'TORCHELASTIC_RUN_ID', 'TORCHELASTIC_RESTART_COUNT',
            'TORCHELASTIC_MAX_RESTARTS', 'TORCHELASTIC_USE_AGENT_STORE',
            'LOCAL_WORLD_SIZE', 'NODE_RANK',
        ]
        
        print(f"[vLLM Actor] Cleaning environment variables...")
        for var in distributed_vars:
            if var in os.environ:
                print(f"[vLLM Actor] Removing {var}={os.environ[var]}")
                del os.environ[var]
        
        # Destroy any existing torch distributed state
        if torch.distributed.is_initialized():
            print(f"[vLLM Actor] Destroying existing torch.distributed state...")
            torch.distributed.destroy_process_group()
        
        # Clear torch distributed internal state
        import torch.distributed as dist
        if hasattr(dist, '_default_pg'):
            dist._default_pg = None
        if hasattr(dist, '_world'):
            dist._world = None
        
        # Check if PEFT checkpoint
        is_peft = model_path.endswith('.hf_peft') or Path(model_path).joinpath('adapter_config.json').exists()
        
        if is_peft:
            self.temp_dir = tempfile.mkdtemp(prefix=f"vllm_merged_model_")
            print(f"[vLLM Actor] Merging PEFT adapter for vLLM into {self.temp_dir}...")
            
            base_model_path = base_model_id
            base_model_file = Path(model_path) / "base_model.txt"
            if base_model_file.exists():
                base_model_path = base_model_file.read_text().strip()
                
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_path,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="cpu"
            )
            
            model = PeftModel.from_pretrained(base_model, model_path)
            model = model.merge_and_unload()
            
            model.save_pretrained(self.temp_dir)
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            tokenizer.save_pretrained(self.temp_dir)
            
            load_path = self.temp_dir
            
            del model
            del base_model
            gc.collect()
        else:
            print(f"[vLLM Actor] Loading vLLM directly from {model_path}...")
            load_path = model_path
        
        print(f"[vLLM Actor] Initializing vLLM Engine with TP={tensor_parallel_size}, GPU Util={gpu_memory_utilization}")
        print(f"[vLLM Actor] Current CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
        
        # Initialize vLLM with tensor parallelism across all 8 GPUs
        self.llm = LLM(
            model=load_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype="bfloat16",
            trust_remote_code=True,
            disable_log_stats=True,
            seed=42,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            max_model_len=4096,  # Control memory usage
            # max_lora_rank > 0: generate with the policy's current LoRA adapter (see sync_vllm_every)
            **(dict(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1) if max_lora_rank else {}),
        )
        
        print(f"[vLLM Actor] vLLM Engine initialized successfully with TP={tensor_parallel_size}!")
    
    def generate(self, prompts: List[str], sampling_params_dict: dict, lora_path: str = None, lora_id: int = 0):
        """Generate completions for prompts. Thread-safe for concurrent calls from multiple ranks."""
        sampling_params = SamplingParams(**sampling_params_dict)
        lora_request = None
        if lora_path:
            from vllm.lora.request import LoRARequest
            lora_request = LoRARequest(f"ppo_policy_{lora_id}", lora_id, lora_path)
        # prompts: strings, or lists of token ids (already truncated by the dataset)
        prompts = [p if isinstance(p, str) else {"prompt_token_ids": list(p)} for p in prompts]
        outputs = self.llm.generate(prompts, sampling_params, lora_request=lora_request)
        
        # Extract token IDs from outputs
        results = []
        for output in outputs:
            results.append({
                'prompt_token_ids': output.prompt_token_ids,
                'generated_token_ids': list(output.outputs[0].token_ids)
            })
        
        return results
    
    def cleanup(self):
        """Clean up temporary directories."""
        if self.temp_dir:
            print(f"[vLLM Actor] Cleaning up temp directory: {self.temp_dir}")
            import shutil
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        return True


class ValueHead(nn.Module):
    """
    Value head for computing state values V_ψ(s).
    Takes hidden states from the policy model and outputs a scalar value.
    """
    def __init__(self, hidden_size: int, dtype=torch.bfloat16):
        super().__init__()
        self.value_head = nn.Linear(hidden_size, 1, bias=False, dtype=dtype)
        # Initialize with small weights for stability
        with torch.no_grad():
            self.value_head.weight.normal_(std=0.01)
    
    def forward(self, hidden_states):
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
        Returns:
            values: [batch_size, seq_len]
        """
        values = self.value_head(hidden_states).squeeze(-1)
        return values


class PolicyWithValue(nn.Module):
    """
    Wrapper that combines policy model with value head.
    Shares the backbone for efficiency.
    """
    def __init__(self, policy_model, hidden_size: int, dtype=torch.bfloat16, detach_value_features: bool = True):
        super().__init__()
        self.policy_model = policy_model
        self.detach_value_features = detach_value_features
        self.value_head = ValueHead(hidden_size, dtype=dtype)
        # FSDP's TRANSFORMER_BASED_WRAP finds the layer class to shard by in the model's _no_split_modules. This wrapper
        # had none, so the whole policy became a single FSDP unit: each forward/backward gathered all 8B parameters
        # (15.4 GiB in bf16) on every GPU, ~71 GB per GPU at one prompt per GPU, OOM once the reference and reward
        # models were on GPU too. Expose the wrapped model's (Qwen3DecoderLayer, ...); PeftModel forwards the lookup.
        self._no_split_modules = getattr(policy_model, "_no_split_modules", None)
        
    def forward(self, input_ids, attention_mask, return_values=False):
        """
        Forward pass through both policy and value networks.
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            return_values: Whether to compute and return values
            
        Returns:
            outputs: Model outputs with logits
            values: [batch_size, seq_len] if return_values=True, else None
        """
        outputs = self.policy_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_values
        )
        
        values = None
        if return_values:
            # Get hidden states from the last layer
            hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
            if self.detach_value_features:
                # The value loss (0.1-0.6) is ~100x the clipped policy loss (~1e-3); through the shared LoRA backbone it
                # moved the language model (Qwen3-8B degenerated to repeating "  \n" and the reward fell from -0.1
                # to -2 within 40 PPO steps). With detached features only the value head fits the values.
                hidden_states = hidden_states.detach()
            values = self.value_head(hidden_states)     # [batch_size, seq_len]
        
        return outputs, values
    
    def get_base_model(self):
        """Get the underlying policy model (for saving/loading)."""
        return self.policy_model
    
    def save_pretrained(self, save_path, state_dict=None):
        """Save both policy and value head.

        Under FSDP pass ``state_dict=accelerator.get_state_dict(model)`` (gathered on all ranks): the unwrapped module
        on one rank holds only its shard, so saving it without the gathered state dict wrote unusable weights.
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        policy_sd = value_sd = None
        if state_dict is not None:
            policy_sd = {k[len("policy_model."):]: v for k, v in state_dict.items() if k.startswith("policy_model.")}
            value_sd = {k[len("value_head."):]: v for k, v in state_dict.items() if k.startswith("value_head.")}
        
        # Save policy model
        self.policy_model.save_pretrained(save_path, state_dict=policy_sd, safe_serialization=True)
        
        # Save value head separately
        value_head_path = save_path / "value_head.pt"
        torch.save(value_sd if value_sd is not None else self.value_head.state_dict(), value_head_path)
        print(f"Saved value head to {value_head_path}")


class PromptDataset(Dataset):
    """Dataset of prompts for PPO training."""
    
    def __init__(self, data_path: Path, tokenizer: AutoTokenizer, max_seq_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.prompts = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line)
                self.prompts.append(sample['input'])
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        tokenized = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            return_tensors=None,
            add_special_tokens=True,
        )
        return {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized.get('attention_mask', [1] * len(tokenized['input_ids'])),
            'prompt_text': prompt,
            # the truncated prompt is what vLLM generates from (the text was sent untruncated, so a prompt of up to
            # vLLM's max_model_len came back and every PPO pass built [seq_len, vocab] float32 tensors of that length)
            'prompt_token_ids': tokenized['input_ids'],
        }


def collate_fn(batch, tokenizer, pad_to_multiple_of=8):
    """Collate function for prompt batches."""
    input_ids = [item['input_ids'] for item in batch]
    attention_mask = [item['attention_mask'] for item in batch]
    prompt_texts = [item['prompt_text'] for item in batch]
    prompt_token_ids = [item['prompt_token_ids'] for item in batch]
    
    padded = tokenizer.pad(
        {'input_ids': input_ids, 'attention_mask': attention_mask},
        padding=True,
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors='pt',
    )
    
    return {
        'input_ids': padded['input_ids'],
        'attention_mask': padded['attention_mask'],
        'prompt_texts': prompt_texts,
        'prompt_token_ids': prompt_token_ids,
    }


@dataclass
class PPOConfig:
    """Configuration for PPO training."""
    
    # Model paths
    sft_model_path: str = None
    reward_model_path: str = None
    hf_model_id: str = "Qwen/Qwen3-8B"
    trust_remote_code: bool = True
    
    # LoRA settings
    full_ft: bool = False
    # Reference and reward models: sharded over the GPUs with FSDP (default, ~2 GB per GPU each for an 8B model), or
    # in each rank's CPU memory in float32 (the original layout: ~8.5 min per PPO step for Qwen3-8B on 8x H100, as
    # accelerate launch runs each rank with OMP_NUM_THREADS=1, and ~600 GB of host RAM).
    ref_reward_on_cpu: bool = False
    lora_rank: int = 32
    lora_alpha: int = 32
    # 0 for PPO: the rollout log-probs and values are computed with the policy in train mode, so dropout noise biased
    # them low as the adapter grew (KL to the reference drifted to -0.5 and the reward fell after ~30 PPO steps)
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(default_factory=lambda: [
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj'
    ])
    
    # Dataset configuration
    hf_dataset_config: HFDatasetConfig = field(default_factory=lambda: HFDatasetConfig(
        dataset_name="cognitivecomputations/dolphin",
        dataset_config='flan1m-alpaca-uncensored',
        split="train",
        train_split_ratio=0.9,
        val_test_split_ratio=0.5,
        input_template="### Instruction:\n{instruction}\n ### Input:\n{input}\n",
        output_template="### Response:\n{output}",
        field_mapping={
            "instruction": "instruction",
            "input": "input",
            "output": "output"
        },
        num_proc=8
    ))
    
    # PPO hyperparameters (following the complete RLHF algorithm)
    ppo_epochs: int = 4                    # K = 4: Number of PPO epochs per batch
    # LoRA only: every N PPO steps, hand the policy's current adapter to vLLM so rollouts come from the policy being
    # trained (0: never; then every rollout comes from the SFT model and the rollout reward cannot improve).
    # Each sync gathers the state dict (~40 s for Qwen3-8B on 8x H100).
    sync_vllm_every: int = 5
    # value head on detached policy features (True), or trained through the shared backbone (False)
    value_head_detach: bool = True
    num_rollouts: int = 128
    max_steps: int = 1000
    # prompts per GPU per PPO step (8x H100 80GB; 8x L40S 48GB: 1, see text/README.md). Peak 75.6 GB per GPU at 4,
    # including a rollout padded to max_prompt_length + max_new_tokens = 1,280 tokens.
    per_device_batch_size: int = 4
    # not used: the loop takes one optimizer step per PPO epoch and does not accumulate gradients
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    clip_range: float = 0.2                # ε = 0.2: Clipping threshold
    vf_coef: float = 1.0                   # c_1 = 1.0: Value loss coefficient
    kl_coef: float = 0.02                  # β = 0.02: KL penalty coefficient
    gamma: float = 1.0                     # γ = 1.0: Discount factor
    lam: float = 0.95                      # λ = 0.95: GAE parameter
    # c_2: entropy bonus. 0 by default: at 0.01 the full-vocabulary entropy term (several nats per token) outweighed the
    # clipped policy loss (~1e-3 with normalised advantages); once rollouts came from the trained policy, Qwen3-8B
    # flattened (KL to the reference -0.3) and the reward fell from -0.2 to -2.3 within 36 PPO steps.
    entropy_coef: float = 0.0
    target_kl: float = 0.015               # Early stopping KL threshold
    
    # Generation settings
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    
    # vLLM Settings
    vllm_tensor_parallel_size: int = 8  # Use all 8 GPUs
    vllm_gpu_memory_utilization: float = 0.10  # Lower since distributed across 8 GPUs
    
    # Sequence settings
    max_seq_length: int = 2048
    # prompts are truncated to this many tokens (dolphin flan prompts: median 116, p99 2,218, max 8,305)
    max_prompt_length: int = 1024
    
    # Paths
    data_dir: Optional[str] = None
    output_dir: Optional[str] = None
    
    # Logging
    logging_steps: int = 1                 # in PPO steps (rollout + epochs), ~75 s each on 8x H100
    save_steps: int = 100                  # in PPO steps
    use_wandb: bool = False
    # Experiment tracking: tensorboard | sagemaker | mlflow | mlflow-local | wandb | none (see shared/tracking.py);
    # --use_wandb is an alias for --tracking wandb.
    tracking: str = "tensorboard"
    mlflow_experiment: str = ""
    mlflow_app_name: str = ""
    
    # Other
    seed: int = 42
    num_workers: int = 4
    
    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'PPOConfig':
        """Create PPOConfig from argparse Namespace."""
        hf_config_kwargs = {}
        for key, value in vars(args).items():
            if key.startswith("hfdc_") and value is not None:
                field_name = key[5:]
                if field_name == "field_mapping":
                    hf_config_kwargs[field_name] = json.loads(value)
                else:
                    hf_config_kwargs[field_name] = value
        
        config_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in vars(args).items() 
                  if k in config_fields and not k.startswith("hfdc_") and v is not None}
        
        if hf_config_kwargs:
            # start from this script's default hf_dataset_config and override only the fields given on the command line;
            # building it from the given fields alone dropped every other default (dataset name, templates, ...)
            kwargs['hf_dataset_config'] = dataclasses.replace(cls.__dataclass_fields__['hf_dataset_config'].default_factory(), **hf_config_kwargs)
        
        if 'lora_target_modules' in kwargs and isinstance(kwargs['lora_target_modules'], str):
            kwargs['lora_target_modules'] = [m.strip() for m in kwargs['lora_target_modules'].split(',')]
        
        return cls(**kwargs)
    
    def __post_init__(self):
        if self.sft_model_path is None:
            checkpoints_dir = str(Path.home() / f"results/{self.hf_model_id}")
            self.sft_model_path = find_latest_converted_checkpoint(checkpoints_dir)
            print(f"Using SFT checkpoint: {self.sft_model_path}")
        
        if self.reward_model_path is None:
            reward_checkpoints_dir = str(Path.home() / f"results/reward_{self.hf_model_id}")
            self.reward_model_path = find_latest_converted_checkpoint(reward_checkpoints_dir)
            print(f"Using reward model checkpoint: {self.reward_model_path}")
        
        if self.data_dir is None:
            dataset_name = self.hf_dataset_config.dataset_name.replace('/', '_')
            dataset_config = self.hf_dataset_config.dataset_config or 'default'
            # the split (e.g. "train[:1%]") is part of the cache key, or a slice and the full split share a cache
            split = getattr(self.hf_dataset_config, "split", "train") or "train"
            dataset_config += "" if split == "train" else "_" + "".join(c if c.isalnum() or c in "%.-" else "_" for c in split)
            train_pct = int(self.hf_dataset_config.train_split_ratio * 100)
            remaining_pct = 100 - train_pct
            val_pct = int(remaining_pct * (1 - self.hf_dataset_config.val_test_split_ratio))
            test_pct = remaining_pct - val_pct
            self.data_dir = str(Path.home() / f"datasets/{dataset_name}/{dataset_config}/train={train_pct}%-val={val_pct}%-test={test_pct}%")
        
        if self.output_dir is None:
            self.output_dir = str(Path.home() / f"results/ppo_{self.hf_model_id}")


def compute_advantages_dense(rewards, values, gamma, lam, mask):
    """
    Compute GAE advantages for DENSE rewards (per-token).
    
    Following Algorithm Lines 38-45:
    For each prompt x_i:
        Initialize last_gae ← 0
        For t = T down to 1:
            δ_t ← r_{i,t} + γ·v_{i,t+1} - v_{i,t}
            Â_{i,t} ← δ_t + (γλ)·last_gae
            last_gae ← Â_{i,t}
            R̂_{i,t} ← Â_{i,t} + v_{i,t}
    
    Args:
        rewards: [batch_size, seq_len] - dense per-token rewards
        values: [batch_size, seq_len] - per-token values
        gamma: discount factor
        lam: GAE lambda
        mask: [batch_size, seq_len] - attention mask (1 for real tokens, 0 for padding)
    
    Returns:
        advantages: [batch_size, seq_len]
        returns: [batch_size, seq_len]
    """
    batch_size, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    
    # GAE over the positions where mask is 1, in order: the generated tokens, which follow the prompt. The loop ran over
    # positions 0 .. mask.sum()-1 (the start of the prompt), so the terminal reward on the last generated token was
    # never used and the advantages were value-head noise; PPO then lowered the reward (-0.1 to -2.1 in 60 steps).
    for i in range(batch_size):
        pos = mask[i].nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        r = rewards[i, pos].float().tolist()
        v = values[i, pos].float().tolist()
        adv = [0.0] * len(pos)
        last_gae = 0.0
        for j in reversed(range(len(pos))):
            # terminal state after the last generated token: next value 0
            next_value = v[j + 1] if j + 1 < len(pos) else 0.0
            # TD error: δ_t = r_{i,t} + γ·v_{i,t+1} - v_{i,t}
            delta = r[j] + gamma * next_value - v[j]
            # GAE: Â_{i,t} = δ_t + (γλ)·last_gae
            last_gae = delta + gamma * lam * last_gae
            adv[j] = last_gae
        advantages[i, pos] = torch.tensor(adv, dtype=advantages.dtype, device=advantages.device)
    
    # Returns: R̂_{i,t} = Â_{i,t} + v_{i,t}
    returns = advantages + values
    
    # Mask out padding positions
    advantages = advantages * mask
    returns = returns * mask
    
    return advantages, returns


def train(config: PPOConfig):
    """Main PPO training function following the complete RLHF algorithm with DENSE rewards."""
    
    set_seed(config.seed)
    tracking_mode = tracking.normalize(config.tracking, config.use_wandb)
    config.use_wandb = tracking_mode == "wandb"
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="wandb" if config.use_wandb else None,
    )
    
    if config.use_wandb and accelerator.is_main_process:
        import wandb
        wandb.init(project="ppo-training-dense", config=vars(config))
    mlflow_run = tracking.start_run(
        tracking_mode, config.mlflow_experiment or "accelerate-ppo",
        f"{Path(config.hf_model_id).name}-{'full' if config.full_ft else 'lora'}-{time.strftime('%Y%m%d-%H%M%S')}", config,
        tracking.standard_tags("accelerate", config.hf_model_id, config.rm_dataset_config.dataset_name if hasattr(config, 'rm_dataset_config') else config.hf_dataset_config.dataset_name,
                               config.per_device_batch_size, config.gradient_accumulation_steps, {"mode": 'full' if config.full_ft else 'lora', "sft_model": config.sft_model_path}),
        config.output_dir, config.mlflow_app_name or None) if accelerator.is_main_process else tracking.Run()

    def log_metrics(metrics):
        if config.use_wandb:
            wandb.log(metrics)
        mlflow_run.log_metrics({k: v for k, v in metrics.items() if k != "global_step"}, step=metrics.get("global_step"))
    
    if accelerator.is_main_process:
        print("=" * 80)
        print("PPO-RLHF Training (Complete Algorithm with DENSE Rewards)")
        print("=" * 80)
        print(f"Policy model: {config.sft_model_path or config.hf_model_id}")
        print(f"Reward model: {config.reward_model_path}")
        print(f"Dataset: {config.hf_dataset_config.dataset_name}")
        print(f"Output directory: {config.output_dir}")
        print(f"Number of training GPUs: {accelerator.num_processes}")
        print(f"vLLM tensor parallel size: {config.vllm_tensor_parallel_size}")
        print("=" * 80)
    
    # Use a fixed namespace for all processes
    RAY_NAMESPACE = "ppo_training"
    
    # Initialize Ray with explicit namespace
    if accelerator.is_main_process:
        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                num_gpus=accelerator.num_processes,
                namespace=RAY_NAMESPACE,
                _temp_dir="/tmp/ray",
                include_dashboard=False,
                _metrics_export_port=None,
            )
            print(f"Ray initialized with {accelerator.num_processes} GPUs in namespace '{RAY_NAMESPACE}'")
    
    accelerator.wait_for_everyone()
    
    # All other processes connect to the same namespace
    if not accelerator.is_main_process:
        if not ray.is_initialized():
            ray.init(address='auto', namespace=RAY_NAMESPACE, ignore_reinit_error=True)
            print(f"[Rank {accelerator.process_index}] Connected to Ray namespace '{RAY_NAMESPACE}'")
    
    accelerator.wait_for_everyone()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.sft_model_path or config.hf_model_id,
        trust_remote_code=config.trust_remote_code,
        use_fast=True,
    )
    
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Prepare datasets
    marker_file = Path(config.data_dir) / ".data_ready"
    if accelerator.is_main_process:
        prepare_datasets(config.hf_dataset_config, config.data_dir)
        marker_file.touch()
    
    accelerator.wait_for_everyone()
    
    # Create dataset
    train_dataset = PromptDataset(
        Path(config.data_dir) / "training.jsonl",
        tokenizer,
        config.max_prompt_length,
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.per_device_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=lambda batch: collate_fn(batch, tokenizer),
    )
    
    # =========================================================================
    # STEP 1: INITIALIZE
    # =========================================================================
    
    # 1a. Policy π_θ from SFT model π^SFT
    if accelerator.is_main_process:
        print(f"Loading policy model from: {config.sft_model_path}")
    
    if is_peft_checkpoint(config.sft_model_path):
        base_model_path = config.hf_model_id
        base_model_file = Path(config.sft_model_path) / "base_model.txt"
        if base_model_file.exists():
            base_model_path = base_model_file.read_text().strip()
        
        policy_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=config.trust_remote_code,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            use_cache=False,
        )
        policy_model = PeftModel.from_pretrained(policy_model, config.sft_model_path)
        
        if accelerator.is_main_process:
            print("Merging SFT PEFT adapter into base model for training...")
        policy_model = policy_model.merge_and_unload()
    else:
        policy_model = AutoModelForCausalLM.from_pretrained(
            config.sft_model_path,
            trust_remote_code=config.trust_remote_code,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            use_cache=False,
        )
    
    policy_model.gradient_checkpointing_enable()
    
    # Get hidden size for value head
    hidden_size = policy_model.config.hidden_size
    
    # Apply NEW LoRA for PPO training if not full fine-tuning
    if not config.full_ft:
        if accelerator.is_main_process:
            print("Applying new LoRA to policy model for PPO training...")
        
        peft_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        policy_model = get_peft_model(policy_model, peft_config)
        policy_model = policy_model.to(torch.bfloat16)
        
        if accelerator.is_main_process:
            policy_model.print_trainable_parameters()
    
    # 1b. Wrap policy with value head V_ψ
    if accelerator.is_main_process:
        print(f"Adding value head (hidden_size={hidden_size})...")
    
    policy_with_value = PolicyWithValue(policy_model, hidden_size, dtype=torch.bfloat16,
                                        detach_value_features=config.value_head_detach)
    
    # Ensure the entire model is in bfloat16
    policy_with_value = policy_with_value.to(torch.bfloat16)
    
    # 1c. Fix reference policy π_ref ← π^SFT (ON CPU)
    aux_where = "CPU, float32" if config.ref_reward_on_cpu else "GPU, sharded with FSDP"
    if config.ref_reward_on_cpu:
        aux_load_kwargs = dict(dtype=torch.bfloat16, attn_implementation="eager", use_cache=True, device_map="cpu")
    else:
        aux_load_kwargs = dict(dtype=torch.bfloat16, attn_implementation="flash_attention_2", use_cache=False)
    if accelerator.is_main_process:
        print(f"Loading reference model ({aux_where})...")
    
    if is_peft_checkpoint(config.sft_model_path):
        base_model_path = config.hf_model_id
        base_model_file = Path(config.sft_model_path) / "base_model.txt"
        if base_model_file.exists():
            base_model_path = base_model_file.read_text().strip()
        
        ref_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=config.trust_remote_code,
            **aux_load_kwargs,
        )
        ref_model = PeftModel.from_pretrained(ref_model, config.sft_model_path)
        ref_model = ref_model.merge_and_unload()
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.sft_model_path,
            trust_remote_code=config.trust_remote_code,
            **aux_load_kwargs,
        )
    
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    if config.ref_reward_on_cpu:
        ref_model = ref_model.to('cpu').to(torch.float32)
    
    # 1d. Load trained reward model r_φ (ON CPU)
    if accelerator.is_main_process:
        print(f"Loading reward model from: {config.reward_model_path} ({aux_where})...")
    
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        config.reward_model_path,
        trust_remote_code=config.trust_remote_code,
        num_labels=1,
        **aux_load_kwargs,
    )

    if reward_model.config.pad_token_id is None:
        reward_model.config.pad_token_id = tokenizer.pad_token_id
        if accelerator.is_main_process:
            print(f"Set reward model pad_token_id to {tokenizer.pad_token_id}")
        
    reward_model.eval()
    for param in reward_model.parameters():
        param.requires_grad = False
    if config.ref_reward_on_cpu:
        reward_model = reward_model.to('cpu').to(torch.float32)
    
    if accelerator.is_main_process:
        print("=" * 80)
        print("Memory Configuration:")
        print(f"✓ Reference model: {aux_where}")
        print(f"✓ Reward model: {aux_where}")
        print("✓ Policy model + Value head: GPU (FSDP across all ranks)")
        print(f"✓ vLLM: Distributed across {config.vllm_tensor_parallel_size} GPUs (TP={config.vllm_tensor_parallel_size})")
        print("=" * 80)
    
    # Initialize SINGLE Ray vLLM Engine with TP=8 (Main process only)
    vllm_actor = None
    
    if accelerator.is_main_process:
        print(f"[Main Process] Initializing Ray vLLM actor with TP={config.vllm_tensor_parallel_size}...")
        
        try:
            vllm_actor = VLLMEngineActor.options(
                num_gpus=config.vllm_tensor_parallel_size,
                name="vllm_inference_actor",
                lifetime="detached",
                get_if_exists=False,
            ).remote(
                model_path=config.sft_model_path,
                base_model_id=config.hf_model_id,
                tensor_parallel_size=config.vllm_tensor_parallel_size,
                gpu_memory_utilization=config.vllm_gpu_memory_utilization,
                max_lora_rank=0 if (config.full_ft or not config.sync_vllm_every) else config.lora_rank,
            )
            
            # Test it
            ray.get(vllm_actor.generate.remote(["test"], {"max_tokens": 1, "temperature": 1.0}))
            print(f"[Main Process] Ray vLLM actor initialized successfully!")
            
        except Exception as e:
            print(f"[Main Process] Critical Ray vLLM Error: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    accelerator.wait_for_everyone()
    
    # Other processes get the actor by name
    if not accelerator.is_main_process:
        vllm_actor = ray.get_actor("vllm_inference_actor")
        print(f"[Rank {accelerator.process_index}] Retrieved vLLM actor")
    
    accelerator.wait_for_everyone()
    
    # Sampling parameters as dict for Ray serialization
    sampling_params_dict = {
        'temperature': config.temperature,
        'top_p': config.top_p,
        'max_tokens': config.max_new_tokens,
    }
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        policy_with_value.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    
    num_training_steps = config.max_steps
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=num_training_steps,
    )
    
    # Prepare policy+value model with accelerator
    policy_with_value, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        policy_with_value, optimizer, train_dataloader, lr_scheduler
    )
    if not config.ref_reward_on_cpu:
        # frozen, forward only; every rank calls them on every step, as FSDP requires
        ref_model = accelerator.prepare(ref_model)
        reward_model = accelerator.prepare(reward_model)
        for m in (ref_model, reward_model):
            m.eval()
            for param in m.parameters():
                param.requires_grad = False
    aux_device = torch.device("cpu") if config.ref_reward_on_cpu else accelerator.device
    
    # =========================================================================
    # STEP 2: TRAINING LOOP
    # =========================================================================
    
    global_step = 0
    policy_with_value.train()
    
    if accelerator.is_main_process:
        print("\nStarting PPO-RLHF training with DENSE rewards...")
        print("=" * 80)
    
    dataloader_iterator = iter(train_dataloader)
    
    vllm_lora_path, vllm_lora_id = None, 0
    if config.full_ft and config.sync_vllm_every and accelerator.is_main_process:
        print("Note: sync_vllm_every applies to LoRA only; with --full_ft rollouts always come from the SFT model")
    for step in range(config.max_steps):
        # hand the current policy adapter to vLLM (collective: every rank gathers its shards)
        if (not config.full_ft and config.sync_vllm_every and step > 0 and step % config.sync_vllm_every == 0):
            state_dict = accelerator.get_state_dict(policy_with_value)
            if accelerator.is_main_process:
                vllm_lora_id += 1
                sync_dir = Path(config.output_dir) / "vllm_sync" / f"adapter-{vllm_lora_id}"
                policy_sd = {k[len("policy_model."):]: v for k, v in state_dict.items() if k.startswith("policy_model.")}
                accelerator.unwrap_model(policy_with_value).policy_model.save_pretrained(
                    sync_dir, state_dict=policy_sd, safe_serialization=True)
                if vllm_lora_path:
                    shutil.rmtree(vllm_lora_path, ignore_errors=True)
                vllm_lora_path = str(sync_dir)
                print(f"Synced policy adapter {vllm_lora_id} to vLLM (step {step})")
            del state_dict
            accelerator.wait_for_everyone()
        # Fetch next batch of prompts
        try:
            batch = next(dataloader_iterator)
        except StopIteration:
            dataloader_iterator = iter(train_dataloader)
            batch = next(dataloader_iterator)
        
        prompt_texts = batch['prompt_texts']
        
        # =====================================================================
        # PHASE 1: EXPERIENCE COLLECTION (Algorithm Lines 11-31)
        # =====================================================================
        with torch.no_grad():
            # Step 1: Generate responses y_i ~ π_θ_old(·|x_i) using vLLM
            # One generate call for all ranks' prompts: the actor ran each rank's call in turn (one prompt at a time
            # at the default batch size), while the waiting ranks held the GPUs in NCCL waits.
            # vLLM shares these GPUs: hand back the training processes' cached (unused) memory before it generates.
            # Without this the policy's cached blocks (~71 GB at 4 prompts per GPU) left vLLM's workers too little
            # and one ran out of memory after ~7 PPO steps.
            torch.cuda.empty_cache()
            all_prompts = gather_object([batch['prompt_token_ids']])  # one list per rank, in rank order
            all_results = [None]
            if accelerator.is_main_process:
                flat = ray.get(vllm_actor.generate.remote([p for r in all_prompts for p in r], sampling_params_dict,
                                                          lora_path=vllm_lora_path, lora_id=vllm_lora_id))
                all_results, i = [], 0
                for r in all_prompts:
                    all_results.append(flat[i:i + len(r)]); i += len(r)
                all_results = [all_results]
            broadcast_object_list(all_results, from_process=0)
            generation_results = all_results[0][accelerator.process_index]
            
            # Reconstruct padded tensor from results
            batch_input_ids = []
            prompt_lengths = []
            max_len_in_batch = 0
            
            for result in generation_results:
                prompt_len = len(result['prompt_token_ids'])
                full_seq = result['prompt_token_ids'] + result['generated_token_ids']
                batch_input_ids.append(full_seq)
                prompt_lengths.append(prompt_len)
                max_len_in_batch = max(max_len_in_batch, len(full_seq))
            
            padded_batch = []
            for seq in batch_input_ids:
                pad_len = max_len_in_batch - len(seq)
                padded_seq = seq + [tokenizer.pad_token_id] * pad_len
                padded_batch.append(padded_seq)
            
            generated = torch.tensor(padded_batch, dtype=torch.long, device=accelerator.device)
            attention_mask = (generated != tokenizer.pad_token_id).long()
            
            # Create mask for generated tokens only (exclude prompt)
            generation_mask = torch.zeros_like(attention_mask)
            for i, prompt_len in enumerate(prompt_lengths):
                generation_mask[i, prompt_len:] = attention_mask[i, prompt_len:]
            
            accelerator.wait_for_everyone()
            
            # Step 2: Compute scalar outcome reward R_score = r_φ(x_i, y_i)
            generated_cpu = generated.to(aux_device)
            attention_mask_cpu = attention_mask.to(aux_device)
            
            accelerator.wait_for_everyone()
            
            reward_outputs = reward_model(
                input_ids=generated_cpu,
                attention_mask=attention_mask_cpu
            )
            reward_scores = reward_outputs.logits.squeeze(-1).to(accelerator.device)  # [batch_size]
            # mean over all ranks' rollouts for the log (the printed score was rank 0's few prompts only)
            reward_score_all = accelerator.reduce(reward_scores.float().mean(), reduction="mean").item()
            
            accelerator.wait_for_everyone()
            
            # Step 3-4: Compute old policy log probs and reference log probs for per-token KL
            # Get logits from policy
            policy_outputs, _ = policy_with_value(
                input_ids=generated,
                attention_mask=attention_mask,
                return_values=False
            )
            # log-probs of the distribution vLLM sampled from (temperature-scaled), for the ratio and the KL
            logits = policy_outputs.logits[:, :-1, :] / config.temperature  # [batch_size, seq_len-1, vocab_size]
            labels = generated[:, 1:]  # [batch_size, seq_len-1]
            
            # Compute per-token log probs from policy
            log_probs = F.log_softmax(logits, dim=-1)
            old_log_probs_per_token = torch.gather(
                log_probs, 2, labels.unsqueeze(-1)
            ).squeeze(-1)  # [batch_size, seq_len-1]
            
            # Store old log probs for PPO ratio
            old_log_probs_stored = old_log_probs_per_token.detach()
            
            accelerator.wait_for_everyone()
            
            # Compute reference policy log probs (on CPU)
            labels_cpu = labels.to(aux_device)
            
            ref_outputs = ref_model(
                input_ids=generated_cpu,
                attention_mask=attention_mask_cpu
            )
            ref_logits = ref_outputs.logits[:, :-1, :] / config.temperature
            ref_log_probs_dist = F.log_softmax(ref_logits, dim=-1)
            ref_log_probs_per_token = torch.gather(
                ref_log_probs_dist, 2, labels_cpu.unsqueeze(-1)
            ).squeeze(-1).to(accelerator.device)  # [batch_size, seq_len-1]
            
            accelerator.wait_for_everyone()
            
            # Step 5: Compute per-token dense rewards (Algorithm Lines 18-22)
            # r_{i,t} = -β · log(p_t / p_t^ref) = -β · (log p_t - log p_t^ref)
            kl_per_token = old_log_probs_per_token - ref_log_probs_per_token  # [batch_size, seq_len-1]
            dense_rewards = -config.kl_coef * kl_per_token  # [batch_size, seq_len-1]
            
            # Step 6: Add terminal reward to last non-padding token
            # r_{i,T} ← r_{i,T} + R_score
            for i in range(generated.size(0)):
                # Find last non-padding position in generation
                gen_mask_i = generation_mask[i, 1:]  # Align with labels (seq_len-1)
                if gen_mask_i.sum() > 0:
                    last_gen_idx = gen_mask_i.nonzero(as_tuple=True)[0][-1].item()
                    dense_rewards[i, last_gen_idx] += reward_scores[i]
            
            # Mask out padding and prompt tokens in rewards
            reward_mask = generation_mask[:, 1:]  # Align with labels
            dense_rewards = dense_rewards * reward_mask
            
            accelerator.wait_for_everyone()
            
            # Step 7: Compute values V_ψ(x_i, y_{i,≤t}) (Algorithm Line 30)
            _, values = policy_with_value(
                input_ids=generated,
                attention_mask=attention_mask,
                return_values=True
            )
            values = values[:, :-1]  # Align with labels: [batch_size, seq_len-1]
            
            # Detach values for advantage computation
            values = values.detach()
            
            accelerator.wait_for_everyone()
        
        # =====================================================================
        # PHASE 2: GENERALIZED ADVANTAGE ESTIMATION (Algorithm Lines 37-47)
        # =====================================================================
        with torch.no_grad():
            # Compute GAE advantages using dense rewards
            advantages, returns = compute_advantages_dense(
                dense_rewards,
                values,
                config.gamma,
                config.lam,
                reward_mask
            )
            
            # Normalize advantages across non-padding tokens
            # Calculate mean and std only over valid (non-padding) positions
            valid_advantages = advantages[reward_mask.bool()]
            if len(valid_advantages) > 1:
                adv_mean = valid_advantages.mean()
                adv_std = valid_advantages.std()
                advantages = (advantages - adv_mean) / (adv_std + 1e-8)
                # Re-mask after normalization
                advantages = advantages * reward_mask
            
            # Detach to prevent gradients flowing through advantage estimation
            advantages = advantages.detach()
            returns = returns.detach()
            
            accelerator.wait_for_everyone()
        
        # =====================================================================
        # PHASE 3: POLICY AND VALUE UPDATES (Algorithm Lines 50-59)
        # =====================================================================
        
        # For PPO epoch k = 1 to K:
        for ppo_epoch in range(config.ppo_epochs):
            # Step 1: Compute new action probabilities π_θ(a_t|s_t)
            # NOW WITH GRADIENTS ENABLED
            outputs, new_values = policy_with_value(
                input_ids=generated,
                attention_mask=attention_mask,
                return_values=True
            )
            new_values = new_values[:, :-1]  # [batch_size, seq_len-1]
            
            logits = outputs.logits[:, :-1, :] / config.temperature
            log_probs = F.log_softmax(logits, dim=-1)
            new_log_probs_per_token = torch.gather(
                log_probs, 2, labels.unsqueeze(-1)
            ).squeeze(-1)  # [batch_size, seq_len-1]
            
            # Step 2: Compute ratio r_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
            # old_log_probs_stored is detached, so gradients only flow through new_log_probs_per_token
            ratio = torch.exp(new_log_probs_per_token - old_log_probs_stored)  # [batch_size, seq_len-1]
            
            # Step 3: Compute clipped objective (Algorithm Line 54)
            clipped_ratio = torch.clamp(ratio, 1 - config.clip_range, 1 + config.clip_range)
            policy_loss_unclipped = ratio * advantages
            policy_loss_clipped = clipped_ratio * advantages
            
            # Take minimum and mean over valid tokens only
            policy_loss_per_token = -torch.min(policy_loss_unclipped, policy_loss_clipped)
            policy_loss = (policy_loss_per_token * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            
            # Step 4: Compute value loss (Algorithm Line 55)
            value_loss_per_token = (new_values - returns) ** 2
            value_loss = (value_loss_per_token * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            
            # Step 5: Compute entropy bonus
            entropy_per_token = -(log_probs.exp() * log_probs).sum(dim=-1)
            entropy = (entropy_per_token * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            
            # Step 6: Combined loss (Algorithm Line 56)
            total_loss = policy_loss + config.vf_coef * value_loss - config.entropy_coef * entropy
            
            # Step 7: Update (Algorithm Line 57)
            accelerator.backward(total_loss)
            
            # clip_grad_norm_ is a collective under FSDP and must run on every rank. It was skipped on ranks whose
            # parameter shard has no trainable (LoRA) tensors and so no gradients, and the other ranks then waited in
            # it forever. Check for gradients across ranks only to warn.
            has_gradients = torch.tensor(float(any(
                p.grad is not None for p in policy_with_value.parameters() if p.requires_grad
            )), device=accelerator.device)
            has_gradients = accelerator.reduce(has_gradients, reduction="sum").item() > 0
            
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(policy_with_value.parameters(), config.max_grad_norm)
                if not has_gradients and accelerator.is_main_process:
                    print(f"Warning: No gradients on step {global_step}, epoch {ppo_epoch}")
            
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            # Optional: Early stopping based on KL divergence
            with torch.no_grad():
                approx_kl_per_token = old_log_probs_stored - new_log_probs_per_token
                approx_kl = (approx_kl_per_token * reward_mask).sum() / (reward_mask.sum() + 1e-8)
                # decide on the mean over ranks: a per-rank decision let ranks leave this loop at different epochs,
                # after which they waited in different collectives (clip_grad_norm_ vs the next forward) forever
                approx_kl = accelerator.reduce(approx_kl.detach().float(), reduction="mean")
                
                if approx_kl > config.target_kl:
                    if accelerator.is_main_process and ppo_epoch < config.ppo_epochs - 1:
                        print(f"  Early stopping at PPO epoch {ppo_epoch+1}/{config.ppo_epochs}, KL={approx_kl:.4f}")
                    break
            
            global_step += 1
            
    
        # Logging and checkpoints: per PPO step (after its epochs). Keyed on global_step (PPO epochs), they skipped
        # steps whenever KL early stopping ended a step's epochs early.
        if (step + 1) % config.logging_steps == 0 and accelerator.is_main_process:
            # Compute average metrics over valid tokens
            avg_reward = (dense_rewards * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            avg_kl = (kl_per_token * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            avg_advantage = (advantages * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            avg_ratio = (ratio * reward_mask).sum() / (reward_mask.sum() + 1e-8)
            
            print(f"Step {global_step} (PPO step {step + 1}/{config.max_steps}) | "
                  f"Reward Score: {reward_score_all:.4f} | "
                  f"Avg Dense Reward: {avg_reward.item():.4f} | "
                  f"Avg KL: {avg_kl.item():.4f} | "
                  f"Advantage: {avg_advantage.item():.4f} | "
                  f"Policy Loss: {policy_loss.item():.4f} | "
                  f"Value Loss: {value_loss.item():.4f} | "
                  f"Ratio: {avg_ratio.item():.4f} | "
                  f"Seq len: {generated.size(1)}")
            
            log_metrics({
                    "reward_score": reward_score_all,
                    "avg_dense_reward": avg_reward.item(),
                    "avg_kl_divergence": avg_kl.item(),
                    "avg_advantage": avg_advantage.item(),
                    "policy_loss": policy_loss.item(),
                    "value_loss": value_loss.item(),
                    "entropy": entropy.item(),
                    "avg_ratio": avg_ratio.item(),
                    "approx_kl": approx_kl.item(),
                    "global_step": global_step,
                })
        
        # Save checkpoint
        if (step + 1) % config.save_steps == 0:
            accelerator.wait_for_everyone()
            # gathered on every rank (FSDP collective); see PolicyWithValue.save_pretrained
            state_dict = accelerator.get_state_dict(policy_with_value)
            if accelerator.is_main_process:
                save_path = Path(config.output_dir) / f"checkpoint-{step + 1}"
                save_ppo_policy(accelerator, policy_with_value, state_dict, tokenizer, save_path, config)
                print(f"Saved checkpoint to {save_path}")
            del state_dict
            accelerator.wait_for_everyone()

    # =========================================================================
    # FINAL CLEANUP
    # =========================================================================
    # Ensure all ranks complete training
    accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        print("\n" + "=" * 80)
        print("Training loop completed - starting cleanup")
        print("=" * 80)
    
    # Cleanup vLLM actor
    if accelerator.is_main_process:
        try:
            ray.get(vllm_actor.cleanup.remote())
            print("[Main Process] Ray vLLM actor cleaned up successfully")
        except Exception as e:
            print(f"[Main Process] Error cleaning up Ray actor: {e}")
    
    accelerator.wait_for_everyone()
    
    # Save final model (state dict gathered on every rank; see PolicyWithValue.save_pretrained)
    state_dict = accelerator.get_state_dict(policy_with_value)
    if accelerator.is_main_process:
        print("=" * 80)
        print("Training completed! Saving final model...")
        print("=" * 80)
        
        final_path = Path(config.output_dir) / "final"
        save_ppo_policy(accelerator, policy_with_value, state_dict, tokenizer, final_path, config)
        print(f"Final model saved to {final_path}")
        mlflow_run.set_tags({"final_model": str(final_path)})
        mlflow_run.end()
    del state_dict
    
    accelerator.wait_for_everyone()
    
    # Shutdown Ray: the other ranks disconnect first. Rank 0 started the local Ray cluster, and when it shut it down
    # while they were still connected, Ray ended them with exit code 1, so the job failed after training had finished.
    if not accelerator.is_main_process:
        ray.shutdown()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("Shutting down Ray...")
        try:
            ray.shutdown()
            print("Ray shutdown complete")
        except Exception as e:
            print(f"Error during Ray shutdown: {e}")
    
    # Final barrier before exit
    accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        print("=" * 80)
        print("All cleanup complete - exiting")
        print("=" * 80)


def create_parser_from_dataclass(dataclass_type) -> argparse.ArgumentParser:
    """Generate argparse parser from dataclass fields."""
    parser = argparse.ArgumentParser(description="Train Policy Model with PPO (Dense Rewards)")
    
    for f in fields(dataclass_type):
        if f.name == 'hf_dataset_config':
            for hf_field in fields(HFDatasetConfig):
                if hf_field.name in ['custom_converter', 'load_kwargs']:
                    continue
                arg_name = f'hfdc_{hf_field.name}'
                field_type = hf_field.type
                default_value = hf_field.default if hf_field.default is not MISSING else None
                
                if field_type == bool:
                    parser.add_argument(f'--{arg_name}', action='store_true' if not default_value else 'store_false', default=None)
                elif field_type in [int, float, str]:
                    parser.add_argument(f'--{arg_name}', type=field_type, default=None)
                else:
                    parser.add_argument(f'--{arg_name}', type=str, default=None)
        elif f.name == 'lora_target_modules':
            parser.add_argument(f'--{f.name}', type=str, default=None, help='Comma-separated list of target modules for LoRA')
        else:
            field_type = f.type
            default_value = f.default if f.default is not MISSING else (f.default_factory() if f.default_factory is not MISSING else None)
            
            if field_type == bool:
                parser.add_argument(f'--{f.name}', action='store_true' if not default_value else 'store_false', default=None)
            elif field_type in [int, float, str]:
                parser.add_argument(f'--{f.name}', type=field_type, default=None)
            elif hasattr(field_type, '__origin__') and field_type.__origin__ is type(None) or str(field_type).startswith('typing.Optional'):
                inner_type = field_type.__args__[0] if hasattr(field_type, '__args__') else str
                parser.add_argument(f'--{f.name}', type=inner_type, default=None)
            else:
                parser.add_argument(f'--{f.name}', type=str, default=None)
    
    return parser


def parse_args():
    """Parse command line arguments."""
    parser = create_parser_from_dataclass(PPOConfig)
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    config = PPOConfig.from_args(args)
    train(config)


if __name__ == "__main__":
    main()