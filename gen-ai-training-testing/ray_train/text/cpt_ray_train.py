"""Text continual pre-training with Ray Train.

All tokens are training targets (no label masking). Epoch-based training
with regular checkpoint saving and resume support. No LoRA — full model
parameters are trained.
"""

import dataclasses
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import json
import time
from dataclasses import dataclass, field, asdict, fields, MISSING
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'shared'))
from device_preflight import detected_gpu_count, check_capacity
from typing import Dict, Optional
from pathlib import Path

_TRACKING_DIR = str(Path(__file__).resolve().parents[1] / "shared")  # shared/tracking.py
sys.path.insert(0, _TRACKING_DIR)
import tracking

import torch
import ray
from ray import train
from ray.train import ScalingConfig, RunConfig, CheckpointConfig, FailureConfig
from ray.train.torch import TorchTrainer
from transformers import (
    TrainerCallback,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from ray.train.huggingface.transformers import RayTrainReportCallback

from dataset_module import HFDatasetConfig, CPTDataset, prepare_datasets



class RankZeroCheckpointReportCallback(TrainerCallback):
    """Report Trainer checkpoints to Ray Train from rank 0 only, without copying them first.

    ray.train.huggingface.transformers.RayTrainReportCallback copies the newest checkpoint to a temporary directory
    on every worker and reports it from every worker, so Ray persisted it once per worker: for an 8B full fine-tune
    on shared storage (EFS) that was 8 x 130 GB per save and training stalled for hours. Here every worker reports
    the metrics (ray.train.report must be called by all workers), and only rank 0 attaches the checkpoint, built from
    hard links to the Trainer's checkpoint (same layout as before: <ray checkpoint>/checkpoint/).
    """

    CHECKPOINT_NAME = "checkpoint"

    def __init__(self):
        self.metrics = {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.metrics.update({k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))})

    def on_save(self, args, state, control, **kwargs):
        import os
        import shutil
        import ray.train
        from ray.train import Checkpoint
        metrics = dict(self.metrics, step=state.global_step)
        source = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if ray.train.get_context().get_world_rank() != 0 or not source.is_dir():
            ray.train.report(metrics)
            return
        staging = Path(args.output_dir) / f".ray_report-{state.global_step}"
        shutil.rmtree(staging, ignore_errors=True)
        target = staging / self.CHECKPOINT_NAME
        for root, _, files in os.walk(source):
            dest = target / Path(root).relative_to(source)
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                try:
                    os.link(Path(root) / f, dest / f)
                except OSError:
                    shutil.copy2(Path(root) / f, dest / f)
        ray.train.report(metrics, checkpoint=Checkpoint.from_directory(str(staging)))
        shutil.rmtree(staging, ignore_errors=True)

@dataclass
class CPTConfig:
    """Configuration for Continual Pre-Training with Ray Train."""

    # Model
    hf_model_id: str = "Qwen/Qwen3-8B"
    trust_remote_code: bool = True

    # Dataset configuration
    hf_dataset_config: HFDatasetConfig = field(default_factory=lambda: HFDatasetConfig(
        dataset_name="wikimedia/wikipedia",
        dataset_config='20231101.en',
        split="train",
        train_split_ratio=0.995,
        val_test_split_ratio=0.5,
        input_template="",
        output_template="{text}",
        field_mapping=None,
        num_proc=8
    ))

    # Training hyperparameters (CPT-specific: epoch-based, no LoRA)
    num_train_epochs: int = 3
    max_steps: int = -1  # > 0 overrides num_train_epochs (quick validation runs)
    # Batch defaults are tuned for 8x H100 80GB; for 8x L40S 48GB see the table in text/README.md
    # (per-GPU batch x grad accumulation x 8 GPUs = 64 sequences per step on both).
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"

    # Sequence
    max_seq_length: int = 4096

    # Paths
    data_dir: str = None
    results_dir: str = "results"
    resume_from_checkpoint: Optional[str] = None

    # Checkpointing
    save_steps: int = 1000
    save_total_limit: int = 2

    # Logging and evaluation
    logging_steps: int = 10
    eval_steps: int = 1000
    max_eval_samples: Optional[int] = None
    use_wandb: bool = False
    # Experiment tracking: tensorboard | sagemaker | mlflow | mlflow-local | wandb | none (see shared/tracking.py);
    # --use_wandb is an alias for --tracking wandb.
    tracking: str = "tensorboard"
    mlflow_experiment: str = ""
    mlflow_app_name: str = ""

    # Other
    seed: int = 42
    num_workers: int = 4
    use_liger_kernel: bool = False

    def to_dict(self):
        """Convert to dictionary for Ray Train."""
        config_dict = asdict(self)
        config_dict['hf_dataset_config'] = asdict(self.hf_dataset_config)
        return config_dict

    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'CPTConfig':
        """Reconstruct CPTConfig from dictionary."""
        hf_config_dict = config_dict.pop('hf_dataset_config', {})
        hf_config = HFDatasetConfig(**hf_config_dict)
        return cls(hf_dataset_config=hf_config, **config_dict)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'CPTConfig':
        """Create CPTConfig from argparse Namespace."""
        hf_config_kwargs = {}
        for key, value in vars(args).items():
            if key.startswith("hfdc_") and value is not None:
                field_name = key[5:]
                if field_name == "field_mapping":
                    hf_config_kwargs[field_name] = json.loads(value) if value else None
                else:
                    hf_config_kwargs[field_name] = value

        config_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in vars(args).items()
                  if k in config_fields and not k.startswith("hfdc_") and v is not None}

        if hf_config_kwargs:
            # start from this script's default hf_dataset_config and override only the fields given on the command line;
            # building it from the given fields alone dropped every other default (dataset name, templates, ...)
            kwargs['hf_dataset_config'] = dataclasses.replace(cls.__dataclass_fields__['hf_dataset_config'].default_factory(), **hf_config_kwargs)

        return cls(**kwargs)

    def __post_init__(self):
        if self.data_dir is None:
            dataset_name = self.hf_dataset_config.dataset_name.replace('/', '_')
            dataset_config = self.hf_dataset_config.dataset_config or 'default'
            # the split (e.g. "train[:1%]") is part of the cache key, or a slice and the full split share a cache
            split = getattr(self.hf_dataset_config, "split", "train") or "train"
            dataset_config += "" if split == "train" else "_" + "".join(c if c.isalnum() or c in "%.-" else "_" for c in split)
            train_pct = self.hf_dataset_config.train_split_ratio * 100
            remaining_pct = 100 - train_pct
            val_pct = remaining_pct * (1 - self.hf_dataset_config.val_test_split_ratio)
            test_pct = remaining_pct - val_pct
            self.data_dir = str(
                Path.home() / f"datasets/{dataset_name}/{dataset_config}/train={train_pct:.2f}%-val={val_pct:.2f}%-test={test_pct:.2f}%"
            )

        self.results_dir = str(Path.home() / self.results_dir)


def train_func(config_dict: Dict):
    """Training function executed on each Ray Train worker."""

    config = CPTConfig.from_dict(config_dict)

    rank = train.get_context().get_world_rank()
    sys.path.insert(0, _TRACKING_DIR)  # Ray workers do not inherit the driver's sys.path
    import tracking
    tracking_mode = tracking.normalize(config.tracking, config.use_wandb)
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    if rank == 0:
        print(f"CPT configuration: {config_dict}")
        print(f"World size: {world_size}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.hf_model_id,
        trust_remote_code=config.trust_remote_code,
        use_fast=True,
    )

    tokenizer.padding_side = "right"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Prepare datasets (rank 0 only, others poll for marker file)
    marker_file = Path(config.data_dir) / ".data_ready"

    if rank == 0:
        if not marker_file.exists():
            prepare_datasets(config.hf_dataset_config, config.data_dir)
    else:
        while not marker_file.exists():
            print(f"Rank {rank}: waiting for dataset preparation on rank 0...")
            time.sleep(10)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Create datasets (CPTDataset: all tokens are training targets, no label masking)
    train_dataset = CPTDataset(
        Path(config.data_dir) / "training.jsonl",
        tokenizer,
        config.max_seq_length,
        is_test=False,
    )

    eval_dataset = CPTDataset(
        Path(config.data_dir) / "validation.jsonl",
        tokenizer,
        config.max_seq_length,
        is_test=True,
    )

    if rank == 0:
        print(f"Training samples: {len(train_dataset):,}")
        print(f"Validation samples: {len(eval_dataset):,}")

    if config.max_eval_samples is not None:
        eval_dataset = torch.utils.data.Subset(
            eval_dataset,
            range(min(config.max_eval_samples, len(eval_dataset)))
        )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.hf_model_id,
        trust_remote_code=config.trust_remote_code,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        use_cache=False,
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100
    )

    # FSDP configuration
    fsdp_config = {
        "fsdp_sharding_strategy": "FULL_SHARD",
        "fsdp_state_dict_type": "FULL_STATE_DICT",
        "fsdp_offload_params": False,
        "fsdp_backward_prefetch": "BACKWARD_PRE",
        "fsdp_forward_prefetch": False,
        "fsdp_use_orig_params": True,
        "fsdp_cpu_ram_efficient_loading": True,
        "fsdp_sync_module_states": True,
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "fsdp_activation_checkpointing": True,
        "fsdp_activation_checkpointing_reentrant": False,
    }

    report_to, mlflow_run = tracking.hf_report_to(
        tracking_mode, config.mlflow_experiment or "ray-cpt",
        f"{Path(config.hf_model_id).name}-{'cpt'}-{time.strftime('%Y%m%d-%H%M%S')}", config,
        tracking.standard_tags("ray_train", config.hf_model_id, config.hf_dataset_config.dataset_name,
                               config.per_device_train_batch_size, config.gradient_accumulation_steps, {"mode": 'cpt'}),
        config.results_dir, config.mlflow_app_name or None, rank=rank)

    training_args = TrainingArguments(
        output_dir=config.results_dir,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        lr_scheduler_type=config.lr_scheduler_type,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        bf16=True,
        dataloader_num_workers=config.num_workers,
        remove_unused_columns=False,
        report_to=report_to,
        seed=config.seed,
        dataloader_drop_last=False,
        optim="adamw_torch_fused",
        ddp_find_unused_parameters=False,
        ddp_timeout=7200,
        save_on_each_node=False,
        fsdp=["full_shard", "auto_wrap"],
        fsdp_config=fsdp_config,
        use_liger_kernel=config.use_liger_kernel,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=[RankZeroCheckpointReportCallback()],
    )

    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    metrics = trainer.state.log_history[-1] if trainer.state.log_history else {}

    if rank == 0:
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)

    train.report(metrics)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def create_parser_from_dataclass(dataclass_type) -> argparse.ArgumentParser:
    """Generate argparse parser from dataclass fields."""
    parser = argparse.ArgumentParser(
        description="Continual Pre-Training with Ray Train",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python cpt_ray_train.py \\
    --hf_model_id Qwen/Qwen2.5-32B \\
    --hfdc_dataset_name wikimedia/wikipedia \\
    --hfdc_dataset_config 20231101.en \\
    --num_train_epochs 3 \\
    --per_device_train_batch_size 2 \\
    --gradient_accumulation_steps 4 \\
    --learning_rate 2e-5 \\
    --max_seq_length 4096
        """
    )

    for f in fields(dataclass_type):
        if f.name == 'hf_dataset_config':
            for hf_field in fields(HFDatasetConfig):
                if hf_field.name in ['custom_converter', 'load_kwargs']:
                    continue
                arg_name = f'hfdc_{hf_field.name}'
                field_type = hf_field.type
                default_value = hf_field.default if hf_field.default is not MISSING else None

                if field_type == bool:
                    parser.add_argument(
                        f'--{arg_name}',
                        action='store_true' if not default_value else 'store_false',
                        default=None,
                    )
                elif field_type in [int, float, str]:
                    parser.add_argument(f'--{arg_name}', type=field_type, default=None)
                else:
                    parser.add_argument(f'--{arg_name}', type=str, default=None)
        else:
            field_type = f.type
            default_value = f.default if f.default is not MISSING else (
                f.default_factory() if f.default_factory is not MISSING else None
            )

            if field_type == bool:
                parser.add_argument(
                    f'--{f.name}',
                    action='store_true' if not default_value else 'store_false',
                    default=None,
                )
            elif field_type in [int, float, str]:
                parser.add_argument(
                    f'--{f.name}',
                    type=field_type,
                    default=None,
                )
            elif hasattr(field_type, '__origin__') and (
                field_type.__origin__ is type(None) or
                str(field_type).startswith('typing.Optional')
            ):
                inner_type = field_type.__args__[0] if hasattr(field_type, '__args__') else str
                parser.add_argument(
                    f'--{f.name}',
                    type=inner_type,
                    default=None,
                )
            else:
                parser.add_argument(
                    f'--{f.name}',
                    type=str,
                    default=None,
                )

    return parser


def parse_args():
    """Parse command line arguments."""
    parser = create_parser_from_dataclass(CPTConfig)
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    config = CPTConfig.from_args(args)

    gpu_count = detected_gpu_count()
    print(f"Detected {gpu_count} GPU(s)")
    # CPT here is a full fine-tune: no PEFT/LoRA is applied anywhere in this script
    check_capacity(config.hf_model_id, gpu_count,
                   full_finetune=True, label="ray_train CPT")

    if not ray.is_initialized():
        ray.init()

    Path(config.results_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Ray Train Continual Pre-Training")
    print("=" * 80)
    print(f"Model: {config.hf_model_id}")
    print(f"Dataset: {config.hf_dataset_config.dataset_name}")
    print(f"Data directory: {config.data_dir}")
    print(f"Epochs: {config.num_train_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Checkpoint every: {config.save_steps} steps")
    print(f"Resume from: {config.resume_from_checkpoint or 'None (fresh start)'}")
    print("=" * 80)

    available_gpus = int(ray.available_resources().get("GPU", 0))
    print(f"Available GPUs: {available_gpus}")

    scaling_config = ScalingConfig(
        num_workers=available_gpus,
        use_gpu=True,
        resources_per_worker={"CPU": 4, "GPU": 1},
        placement_strategy="SPREAD",
    )

    tracking_mode = tracking.normalize(config.tracking, config.use_wandb)
    if tracking.is_mlflow(tracking_mode):
        # find or create the MLflow App on the driver, before the GPU workers start
        tracking.resolve_uri(tracking_mode, config.mlflow_app_name or None)

    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config=config.to_dict(),
        scaling_config=scaling_config,
        torch_config=train.torch.TorchConfig(backend="nccl", timeout_s=7200),
        run_config=RunConfig(
            name=f"{config.hf_model_id.replace('/', '-')}-cpt",
            storage_path=str(Path(config.results_dir).absolute()),
            checkpoint_config=CheckpointConfig(num_to_keep=2),
            failure_config=FailureConfig(max_failures=2),
        ),
    )

    result = trainer.fit()

    print("\n" + "=" * 80)
    print("CPT completed!")
    print(f"Results: {result}")
    if result.metrics:
        print(f"Final metrics: {result.metrics}")
    print("=" * 80)


if __name__ == "__main__":
    main()
