# Vision-Language Model Training

> **Note**: For installation instructions, see the [parent README](../../README.md).

Train and continually pre-train Qwen3-VL and Qwen3.5 vision-language models using Hugging Face Trainer and Accelerate with the adapter pattern for extensibility.

## Supported Models

**Qwen3-VL:**
- **Qwen/Qwen3-VL-8B-Instruct** ⭐ Recommended

**Qwen3.5** (natively multimodal; dense models, instruct and `-Base`):
- **Qwen/Qwen3.5-9B** (tested), Qwen/Qwen3.5-0.8B, -2B, -4B, -27B

Qwen3.5 decoders are hybrid: three of every four layers are Gated DeltaNet linear attention, the fourth full attention.
The `qwen3.5` adapter (`adapters/qwen3_5_adapter.py`) puts LoRA on both kinds of layers (`q/k/v/o_proj`,
`in_proj_qkv`, `in_proj_z`, `out_proj`) and the MLP. The linear-attention layers run with flash-linear-attention's
Triton kernels, installed in the container: a Qwen3.5-9B forward and backward pass (2 × 4,096 tokens, one H100) takes
1.34 s with them and 3.9 s with transformers' PyTorch fallback. The MoE models (35B-A3B, 122B-A10B, 397B-A17B) are
not supported: their experts are fused parameter tensors that LoRA on module names does not reach.

## Quick Start

After building and running the Docker container (see [parent README](../../README.md)), navigate to the accelerate directory:

```bash
cd /app
```

### List Supported Models

```bash
python multimodal/vision_language/peft_accelerate.py --list_models
```

### Train with HuggingFace Dataset (Recommended)

The simplest way to get started - automatically downloads and prepares the dataset:

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data"
```

The `data_dir` and `output_dir` are automatically derived:
- `data_dir`: `datasets/lmms-lab_LLaVA-NeXT-Data/default/train=90%-val=5%-test=5%`
- `output_dir`: `results/Qwen/Qwen3-VL-8B-Instruct`

### Train with Custom Dataset

If you have pre-prepared JSONL files:

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --data_dir "datasets/my_custom_dataset"
```

### Continual Pre-Training (Image+Text)

```bash
accelerate launch --config_file cpt_accelerate_config.yaml multimodal/vision_language/cpt_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data"
```

### Test a Fine-Tuned Model

`test_checkpoint.py` answers the first question about each held-out image with vLLM and scores the answers against the
references with BERTScore. It tests `<output_dir>/final`: a LoRA adapter is merged into the base model once (kept as
`final.merged`), a full model is used as is. `--base_only` tests the base model for comparison. Predictions go to
`predictions.jsonl` next to the model. If training ran with MLflow (`--tracking`), the score is added to that run as
`eval_bertscore_f1`.

```bash
python multimodal/vision_language/test_checkpoint.py \
  --output_dir results/Qwen/Qwen3-VL-8B-Instruct \
  --test_path "datasets/lmms-lab_LLaVA-NeXT-Data/default_n40000/train=90%-val=5%-test=5%/test.jsonl"
```

On 8× H100 with 256 test samples from LLaVA-NeXT-Data (40k-sample subset), 300 training steps (128 samples per step):

| Model | Base | LoRA SFT | Full SFT |
|---|---|---|---|
| Qwen3-VL-8B-Instruct | 0.902 | 0.956 | 0.966 |
| Qwen3.5-9B | 0.828 | 0.957 | 0.967 |

With assistant-turn label masking (see [How Adapters Work](#how-adapters-work)); with the earlier approximation the
same runs scored 0.953 (Qwen3.5-9B LoRA), 0.966 (Qwen3.5-9B full) and 0.966 (Qwen3-VL-8B full).

Pass `--model_id` for Qwen3.5 (it is the LoRA base and supplies the processor). The test prompts use the non-thinking
form of the chat template (`enable_thinking=False`), as SFT trains it. Qwen3.5's base answers are long (105 tokens on
average, against 22 after LoRA SFT and 16 after full SFT), which is most of its lower base score against the dataset's
short reference answers.

### Test Adapters

```bash
python multimodal/vision_language/test_adapters.py
```

## Using HuggingFace Datasets

The training script can automatically download and prepare HuggingFace vision-language datasets.

### Supported Datasets

- **lmms-lab/LLaVA-NeXT-Data** (recommended) - 779K high-quality vision-language instruction samples
- **HuggingFaceM4/VQAv2** - Visual question answering
- Custom datasets in JSONL format

### Basic Usage

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data"
```

Images are automatically saved to disk during dataset preparation. With `--hf_max_samples N` only the first N samples
of the split are streamed from the Hub: the same samples as taking the first N of the full split, without downloading
all of it (LLaVA-NeXT-Data: 86 GiB in 250 files; a 40,000-sample subset is about 2 GiB).

### Advanced Options

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data" \
  --hf_train_split_ratio 0.95 \
  --hf_val_test_split_ratio 0.5
```

Note: Images are automatically saved to disk by default. The dataset contains PIL Image objects that are converted to JPEG files during preparation.

### Custom Data Directory

Override the auto-generated data directory:

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data" \
  --data_dir "datasets/my_llava_data"
```

## Dataset Format

The dataset format is model-agnostic. The same dataset works for all vision-language models because adapters handle model-specific formatting automatically.

### Directory Structure

```
datasets/your_dataset/
├── training.jsonl       # Training data
├── validation.jsonl     # Validation data
└── test.jsonl          # Test data (optional)
```

### JSONL Format

Each line is a JSON object representing one sample.

**Single-Turn Example:**

```json
{
  "image": "path/to/image.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nWhat is in this image?"},
    {"from": "gpt", "value": "This image shows a cat sitting on a couch."}
  ]
}
```

**Multi-Turn Example:**

```json
{
  "image": "path/to/image.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nWhat animal is this?"},
    {"from": "gpt", "value": "This is a cat."},
    {"from": "human", "value": "What color is it?"},
    {"from": "gpt", "value": "The cat is orange and white."}
  ]
}
```

### Field Specifications

**`image` (required)** - Supports three formats:

1. Local path: `"images/cat.jpg"`
2. URL: `"https://example.com/images/cat.jpg"`
3. Base64: `"data:image/jpeg;base64,/9j/4AAQSkZJRg..."`

**`conversations` (required)** - Array of conversation turns with:
- `from`: `"human"` or `"gpt"`
- `value`: Text content with `<image>` token

### Image Token Placement

Place `<image>` in the first human turn:

```json
{"from": "human", "value": "<image>\nWhat is this?"}
```

### How Adapters Work

The adapter converts the universal format to Qwen-VL's specific format automatically:

**Universal Format:**
```json
{
  "image": "cat.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nWhat animal is this?"},
    {"from": "gpt", "value": "This is a cat."}
  ]
}
```

**Qwen-VL Output (automatic):**
```
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>What animal is this?<|im_end|>
<|im_start|>assistant
This is a cat.<|im_end|>
```

**Training targets.** SFT trains on the assistant turns only: every label is masked except the tokens after each
`<|im_start|>assistant\n` up to and including its `<|im_end|>` (so the model learns to stop). In a multi-turn
conversation every answer is a target; the system prompt, the user turns and the image tokens are not. An adapter
gives these markers with `get_response_markers()`; one without them falls back to masking the first 60% of each
sample. (Until this change every adapter used that approximation, which trained on image tokens and user turns and
skipped each conversation's first answer.)

### Creating Custom Datasets

**Step 1: Prepare Images**

```
datasets/my_dataset/
├── images/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
```

**Step 2: Create JSONL Files**

Create `training.jsonl`:
```json
{"image": "images/img_001.jpg", "conversations": [{"from": "human", "value": "<image>\nWhat is this?"}, {"from": "gpt", "value": "A cat."}]}
{"image": "images/img_002.jpg", "conversations": [{"from": "human", "value": "<image>\nDescribe this."}, {"from": "gpt", "value": "A dog playing."}]}
```

Create `validation.jsonl`:
```json
{"image": "images/img_003.jpg", "conversations": [{"from": "human", "value": "<image>\nWhat do you see?"}, {"from": "gpt", "value": "A bird."}]}
```

**Step 3: Train**

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --data_dir "datasets/my_dataset" \
  --output_dir "results/my_model"
```

### Best Practices

1. Use relative paths from dataset directory
2. Start with human, alternate speakers
3. Place `<image>` in first human turn
4. Be specific and descriptive in responses
5. Recommended sizes:
   - Training: 10K - 1M samples
   - Validation: 500 - 10K samples (1-10% of training)

### Dataset Troubleshooting

**"Image not found"** - Use relative paths from dataset directory:
```json
"image": "images/cat.jpg"  // Relative to data_dir
```

**"Invalid conversation format"** - Ensure each sample has required fields:
```json
{
  "image": "...",
  "conversations": [
    {"from": "human", "value": "..."},
    {"from": "gpt", "value": "..."}
  ]
}
```

## Continual Pre-Training (CPT)

VLM CPT extends a vision-language model's knowledge by training on domain-specific image+text data using the full causal LM objective (all tokens are training targets, no label masking). This is useful for adapting a VLM to a new visual domain (e.g., medical imaging, satellite imagery, technical diagrams) before doing SFT.

For text-only CPT on a VLM backbone (no images), use `text/cpt_accelerate.py` instead.

### CPT Quick Start

```bash
accelerate launch --config_file cpt_accelerate_config.yaml multimodal/vision_language/cpt_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data" \
  --num_train_epochs 3 \
  --save_steps 1000
```

### CPT with Custom Domain Data

```bash
accelerate launch --config_file cpt_accelerate_config.yaml multimodal/vision_language/cpt_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --data_dir "datasets/medical_images" \
  --num_train_epochs 5 \
  --learning_rate 2e-5 \
  --save_steps 500
```

### Resuming from Checkpoint

```bash
accelerate launch --config_file cpt_accelerate_config.yaml multimodal/vision_language/cpt_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --data_dir "datasets/medical_images" \
  --resume_from_checkpoint "results/Qwen/Qwen3-VL-8B-Instruct-cpt/checkpoint-2000"
```

### CPT vs SFT for VLMs

| Aspect | CPT (`cpt_accelerate.py`) | SFT (`peft_accelerate.py`) |
|--------|---------------------------|----------------------------|
| Objective | Causal LM on all tokens | Causal LM on assistant tokens only |
| Label masking | None | Human/instruction tokens masked |
| Fine-tuning | Full model weights | LoRA or full |
| Vision encoder | Typically unfrozen | Typically frozen |
| Training schedule | Epoch-based | Step-based |
| Checkpointing | Regular interval (`save_steps`) | Best metric only |
| Typical data | Domain image+text corpora | Instruction/response pairs |

### CPT Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_id` | Qwen/Qwen3-VL-8B-Instruct | Model to train |
| `--num_train_epochs` | 3 | Number of training epochs |
| `--freeze_vision_encoder` | False | Freeze vision encoder |
| `--learning_rate` | 2e-5 | Learning rate |
| `--warmup_steps` | 1000 | Warmup steps (longer for CPT) |
| `--save_steps` | 1000 | Checkpoint save frequency |
| `--save_total_limit` | 2 | Max checkpoints to keep |
| `--resume_from_checkpoint` | None | Path to resume from |
| `--hf_dataset_name` | None | HuggingFace dataset name |
| `--data_dir` | Auto-derived | Dataset directory |
| `--output_dir` | Auto-derived | Output directory (appends `-cpt`) |

## SFT Training Configuration

### Basic Training

```bash
accelerate launch --config_file peft_accelerate_config.yaml multimodal/vision_language/peft_accelerate.py \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --hf_dataset_name "lmms-lab/LLaVA-NeXT-Data"
```

### SFT Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_id` | Qwen/Qwen3-VL-8B-Instruct | Model to train |
| `--hf_dataset_name` | None | HuggingFace dataset name |
| `--data_dir` | Auto-derived | Dataset directory |
| `--output_dir` | Auto-derived | Output directory |
| `--freeze_vision_encoder` | True | Freeze vision encoder (saves memory) |
| `--lora_rank` | 64 | LoRA rank |
| `--lora_alpha` | 16 | LoRA alpha |
| `--max_steps` | 10000 | Training steps |
| `--per_device_train_batch_size` | 8 | Batch size per GPU (8× L40S: 1; see [Tested machines](#tested-machines-and-batch-defaults)) |
| `--gradient_accumulation_steps` | 2 | Gradient accumulation (8× L40S: 16) |
| `--learning_rate` | 2e-5 | Learning rate |

### Tested machines and batch defaults

These scripts have been tested on **8× NVIDIA L40S 48 GB** and **8× NVIDIA H100 80 GB** (p5.48xlarge). The defaults are
tuned for 8× H100; both machines use the same effective batch of 128 samples per step (per-GPU batch × gradient
accumulation × 8 GPUs). Per-GPU batches above 1 are padded by `VLMDataCollator` (`base/base_dataset.py`); before it,
only a batch size of 1 worked.

| Script | 8× L40S 48 GB: per-GPU batch × accum | 8× H100 80 GB (default) | H100 s/step, 1 × 16 → 8 × 2 | H100 peak GPU memory |
|---|---|---|---|---|
| `peft_accelerate.py` (LoRA) | 1 × 16 | **8 × 2** | 29.8 → 4.2 | 32 GB |
| `peft_accelerate.py --full_ft` | 1 × 16 | **8 × 2** | 9.7 → 2.9 | 62 GB |
| `cpt_accelerate.py` (4,096 tokens) | 1 × 16 | **8 × 2** | — → 3.1 | 62 GB |

Qwen3-VL-8B-Instruct, LLaVA-NeXT-Data (40,000-sample subset), FSDP over 8 GPUs, vision encoder frozen, 20-step
measurements on p5.48xlarge. Qwen3.5-9B on 8× H100: LoRA at the 8 × 2 default 4.2 s/step, 48 GB; full fine-tuning
needs `--per_device_train_batch_size 4 --per_device_eval_batch_size 4 --gradient_accumulation_steps 4` (at 8 × 2 the
GPUs fill to 80 GB and the first checkpoint save fails in NCCL): 6.9 s/step, 69 GB. LoRA at 16 × 1 is faster still (3.1 s/step, 56 GB) but leaves less room for long samples
(`--max_seq_length` 8,192). On 8× L40S pass `--per_device_train_batch_size 1 --per_device_eval_batch_size 1
--gradient_accumulation_steps 16`.

### Advanced Options

```bash
# With LoRA on vision encoder
--lora_on_vision

# Full fine-tuning (not recommended)
--full_ft

# Custom LoRA configuration
--lora_rank 128 --lora_alpha 32

# Adjust for memory
--per_device_train_batch_size 1 --gradient_accumulation_steps 16
```

## GPU Requirements

### Qwen3-VL-8B (Recommended)
- **GPUs**: tested on 8× H100 80GB and 8× L40S 48GB (see [Tested machines](#tested-machines-and-batch-defaults))
- **Batch**: 128 samples per step on both (H100: 8 per device × 2 accumulation; L40S: 1 × 16)
- **Memory (H100, frozen vision encoder)**: 32 GB per GPU with LoRA, 62 GB with full fine-tuning

### Qwen3.5-9B
- **GPUs**: tested on 8× H100 80GB
- **Batch**: 128 samples per step (LoRA: 8 × 2; full fine-tuning: 4 × 4)
- **Memory (H100, frozen vision encoder)**: 48 GB per GPU with LoRA, 69 GB with full fine-tuning

### Qwen3.5-27B
- **LoRA**: tested on 8× H100 80GB at `--per_device_train_batch_size 4 --per_device_eval_batch_size 4
  --gradient_accumulation_steps 4` (128 samples per step): 15 s/step, 39 GB per GPU. After 300 steps at the 9B's
  settings its answers stay much shorter than the dataset's (10 words on average, against 16 in the references and 18
  from Qwen3.5-9B after the same training), which BERTScore penalises (0.928); the larger model needs more steps or a
  higher learning rate to take on the dataset's answer style.
- **Full fine-tuning** needs FSDP CPU offload on 8× H100 80GB: with the default config, 72.6 GB per GPU is in use
  before the first backward pass completes, at 2 × 8 and at 1 × 16 alike (model and gradient state, not
  activations). With `--config_file peft_accelerate_offload_config.yaml` (parameters, gradients and optimizer state on
  the CPU) it trains at 2 × 8: 58 s/step (about 100 s/step after the first checkpoint save, with the GPUs near full),
  about 740 GB of host RAM. After only 20 steps it scores BERTScore 0.965, with answers in the dataset's style (18
  tokens on average).

## Key Features

### Dynamic Resolution
Qwen-VL supports any image resolution and aspect ratio (no padding/cropping required).

### Adapter Pattern
Extensible architecture - easy to add other model families later:
- Base adapter interface defines the contract
- Qwen adapter implements Qwen-specific logic
- Registry auto-detects model from ID

### LoRA Support
Parameter-efficient fine-tuning:
- Language model LoRA (default)
- Optional vision encoder LoRA
- Significant memory savings

### Automatic Dataset Preparation
- Downloads HuggingFace datasets automatically
- Converts to universal JSONL format
- Handles images (PIL, URLs, local paths)
- Pre-built converters for common datasets

## Architecture

The adapter pattern allows supporting multiple VLM families with a single training codebase by abstracting model-specific differences.

### Directory Structure

```
vision_language/
├── base/
│   ├── base_adapter.py      # Abstract adapter interface
│   └── base_dataset.py      # VLMDataset (SFT) and VLMCPTDataset (CPT)
│
├── adapters/
│   ├── qwen_vl_adapter.py   # Qwen-VL implementation
│   ├── qwen3_5_adapter.py   # Qwen3.5 (hybrid linear/full attention)
│   └── registry.py          # Adapter registry & auto-detection
│
├── dataset_module.py         # VLM dataset preparation & converters
├── peft_accelerate.py        # SFT training script
├── cpt_accelerate.py         # Continual pre-training script
├── test_checkpoint.py        # vLLM generation + BERTScore on the test split
└── test_adapters.py          # Adapter tests
```

### Core Components

**1. Base Adapter Interface**

Defines the contract that all model-specific adapters must implement:

```python
class BaseVLMAdapter(ABC):
    """Abstract base class for vision-language model adapters."""
    
    @abstractmethod
    def model_family(self) -> str:
        """Return model family name (e.g., 'qwen-vl')."""
        pass
    
    @abstractmethod
    def load_model(self, model_id: str, **kwargs):
        """Load the vision-language model."""
        pass
    
    @abstractmethod
    def load_processor(self, model_id: str, **kwargs):
        """Load the processor (handles both image and text)."""
        pass
    
    @abstractmethod
    def format_conversation(self, conversations, processor, tokenizer) -> str:
        """Format conversation into model-specific format."""
        pass
    
    @abstractmethod
    def get_lora_target_modules(self, include_vision: bool = False) -> List[str]:
        """Get LoRA target modules for this model."""
        pass
```

**2. Qwen-VL Adapter**

Implements the interface for Qwen-VL models:

```python
class QwenVLAdapter(BaseVLMAdapter):
    """Adapter for Qwen-VL model family."""
    
    @property
    def model_family(self) -> str:
        return "qwen-vl"
    
    @property
    def supported_models(self) -> List[str]:
        return [
            "Qwen/Qwen3-VL-8B-Instruct",
        ]
    
    def load_model(self, model_id: str, **kwargs):
        """Load Qwen-VL model."""
        return AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            **kwargs
        )
    
    def format_conversation(self, conversations, processor, tokenizer) -> str:
        """Format conversation for Qwen-VL."""
        # Converts universal format to Qwen-VL's structured message format
        # Handles <image> tokens and special formatting
        ...
```

**3. Adapter Registry**

Automatically detects and returns the appropriate adapter:

```python
ADAPTER_REGISTRY = {
    "qwen-vl": QwenVLAdapter,
}

def get_adapter_for_model(model_id: str) -> BaseVLMAdapter:
    """Automatically detect and return the appropriate adapter."""
    for adapter_class in ADAPTER_REGISTRY.values():
        adapter = adapter_class()
        if adapter.validate_model_id(model_id):
            return adapter
    raise ValueError(f"No adapter found for model: {model_id}")
```

**4. Model-Agnostic Training Script**

Single training script works for all models:

```python
def train(args):
    # Get appropriate adapter automatically
    adapter = get_adapter_for_model(args.model_id)
    
    # Load model using adapter
    model = adapter.load_model(args.model_id)
    processor = adapter.load_processor(args.model_id)
    
    # Apply LoRA using adapter-specific targets
    lora_target_modules = adapter.get_lora_target_modules()
    
    # Create dataset using adapter
    train_dataset = VLMDataset(
        adapter=adapter,
        processor=processor,
        ...
    )
    
    # Train (same for all models)
    trainer.train()
```

### Architecture Benefits

1. Single training script for all models
2. Easy to add new model families
3. Model-specific optimizations handled automatically
4. Testable and maintainable
5. No code duplication

### Adding New Model Families

To add support for a new model family:

1. Create new adapter file in `adapters/`
2. Inherit from `BaseVLMAdapter`
3. Implement all abstract methods
4. Register in `adapters/registry.py`
5. Training script works automatically

Example:
```python
# adapters/new_model_adapter.py
class NewModelAdapter(BaseVLMAdapter):
    @property
    def model_family(self) -> str:
        return "new-model"
    
    # Implement other methods...

# adapters/registry.py
ADAPTER_REGISTRY = {
    "qwen-vl": QwenVLAdapter,
    "new-model": NewModelAdapter,  # Add this line
}
```

## Checkpoint Conversion and Testing

After training, convert FSDP checkpoints to HuggingFace format and test them using the shared utilities:

### Convert Checkpoint

```bash
python shared/convert_checkpoint_to_hf.py \
  --base_model "Qwen/Qwen3-VL-8B-Instruct"
```

### Test Checkpoint

```bash
python shared/test_checkpoint.py \
  --base_model "Qwen/Qwen3-VL-8B-Instruct" \
  --max_samples 1024
```

## Troubleshooting

### Out of Memory
```bash
# Reduce batch size
--per_device_train_batch_size 1

# Increase gradient accumulation
--gradient_accumulation_steps 16

# Ensure vision encoder is frozen
--freeze_vision_encoder
```

### Slow Training
- Check dataset loading (images should be accessible)
- Reduce `--max_seq_length` if sequences are very long

### Image Loading Errors
- Verify image paths are relative to `data_dir`
- Check images are accessible (local paths or URLs)
- Ensure sufficient disk space

## Resources

- [Qwen-VL GitHub](https://github.com/QwenLM/Qwen-VL)
- [Qwen-VL Paper](https://arxiv.org/abs/2308.12966)
- [HuggingFace Models](https://huggingface.co/Qwen)
