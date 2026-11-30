# Gen AI Inference Testing

A comprehensive testing framework for evaluating generative AI inference performance across multiple inference servers, engines, and hardware accelerators. This project provides automated testing capabilities for both decoder (text generation) and encoder (embeddings, classification) models using Locust load testing and LiteLLM proxy integration.

## Overview

This framework supports testing of Large Language Models (LLMs) and encoder models on both NVIDIA GPUs and AWS AI chips (Neuron) using containerized inference servers. The main entry points are Jupyter notebooks that guide you through the complete testing workflow.

## Key Features

- **Multiple Inference Servers**: Triton Inference Server, OpenAI Server (vLLM), NVIDIA Dynamo (vLLM, CUDA), and DJL Serving
- **Multiple Engines**: vLLM, TensorRT-LLM, and Python backends
- **Hardware Support**: NVIDIA CUDA GPUs and AWS Neuron chips
- **Testing Frameworks**: Locust load testing and LiteLLM proxy testing
- **Model Types**: Text generation, multimodal, code generation, embeddings, classification, and reranking
- **Automated Containerization**: Docker-based deployment with automated container building
- **Amazon SageMaker endpoints**: deploy a server as a SageMaker real-time endpoint and test it with the same tools, through an OpenAI-compatible proxy ([sagemaker/](./sagemaker/))

## Project Structure

```
gen-ai-inference-testing/
├── litellm.ipynb              # LiteLLM testing notebook (main entry point)
├── locust_decoder.ipynb       # Locust testing for decoder models
├── locust_encoder.ipynb       # Locust testing for encoder models
├── launch.sh                  # Main launcher script for inference servers
├── run_locust.sh             # Locust test execution script
├── endpoint_user.py          # Locust user implementation
├── custom_endpoint_handler.py # LiteLLM custom endpoint handler
├── config/                   # Configuration files
│   ├── decoder/             # Decoder model configurations
│   │   ├── text_only/       # Text-only model configs
│   │   ├── text_image/      # Multimodal model configs
│   │   └── code_gen/        # Code generation model configs
│   ├── encoder/             # Encoder model configurations
│   │   ├── embeddings/      # Text embedding configs
│   │   ├── reranker/        # Reranking model configs
│   │   ├── sequence_classification/
│   │   ├── token_classification/
│   │   └── masked_lm/       # Masked language model configs
│   └── litellm/             # LiteLLM proxy configuration
├── modules/                  # Test prompt generators
│   ├── inst-semeval2017/    # Text generation prompts
│   ├── ms-marco/            # Reranking prompts
│   ├── squad-context/       # Context-based prompts
│   ├── sahil2801-codealpca20k/ # Code generation prompts
│   └── [other datasets]/   # Various specialized prompt generators
├── scripts/                 # Container build scripts
├── containers/              # Docker container definitions
├── compose/                 # Docker Compose files
├── triton_inference_server/ # Triton server configurations
├── openai_server/           # OpenAI server configurations
├── dynamo/                  # NVIDIA Dynamo (vLLM engine, CUDA) run script
├── djl_serving/             # DJL serving configurations
├── bench/                   # SLO tooling: vllm bench serve sweeps, streaming Locust cross-check, analysis
├── sagemaker/               # Deploy the servers as SageMaker endpoints; OpenAI-compatible proxy for the test tools
├── .claude/skills/slo-bench/ # Claude Code skill that runs bench/ and reports SLOs
└── docs/neuron/             # vLLM on Neuron: design of the native TorchNeuron stack (trn2/trn3)
```

## Supported Configurations

### Inference Servers
- **Triton Inference Server**: NVIDIA's inference server with multiple backend support
- **OpenAI Server**: vLLM's OpenAI-compatible API server
- **NVIDIA Dynamo** (CUDA only): [Dynamo](https://github.com/ai-dynamo/dynamo)'s OpenAI-compatible frontend in front of
  vLLM workers (`INFERENCE_SERVER=dynamo`, `INFERENCE_ENGINE=vllm`). The image is built from NVIDIA's public NGC image
  `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0` (Dynamo 1.7.0, vLLM 0.33.0; no NGC login needed). It runs on a single
  node with file-based discovery, so no etcd or NATS. `dynamo/vllm/run.sh` starts one vLLM worker per
  `TENSOR_PARALLEL_SIZE` group of GPUs, a frontend per worker on 8000+8*i and the main frontend on 8080, with the same vLLM
  settings as `openai_server/vllm/run.sh`. Two settings, also set in the notebooks' parameter cell:
  - `DYNAMO_ROUTER_MODE`: `round-robin` (default), `random`, `least-loaded` or `kv`;
  - `DYNAMO_PREFILL_WORKERS`: `0` (default, aggregated) or the number of TP groups that only prefill; the rest decode,
    and the KV cache moves from prefill to decode workers over NIXL (disaggregated serving).
  Tested with text-only decoder models; the `text_image` and `code_gen` configs are provided but untested with Dynamo,
  and encoder models are not supported.
- **DJL Serving**: Deep Java Library serving framework

### Inference Engines
- **vLLM**: High-performance LLM inference engine. On AWS Neuron, `scripts/openai_server-vllm-neuron.sh`
  builds the OpenAI server image (`openai_server-vllm:neuron`) with one of two stacks, chosen by instance type:
  - **native** on **trn2 / trn3**: vLLM with the `vllm-neuron` plugin on the native TorchNeuron backend
    (Neuron's documented support for this stack is trn2/trn3 only).
  - **legacy** on **inf2 / trn1** and anything else: the torch-neuronx / XLA stack, unchanged.

  Set `NEURON_VLLM_STACK=native|legacy` to override the default. Native-stack settings (prefix caching,
  replica count, bucket profile) are set in the notebooks' Neuron parameter cell, which writes
  `$HOME/scripts/neuron_native.env` for `openai_server/vllm/neuron_native.sh`.
- **TensorRT-LLM**: NVIDIA's optimized inference engine
- **Python**: Custom Python backend for specialized models

### Model Types

#### Decoder Models
- **Text Only**: Standard text generation models (Llama, Mistral, etc.)
- **Text + Image**: Multimodal models supporting both text and image inputs
- **Code Generation**: Specialized code generation models

#### Encoder Models
- **Embeddings**: Text embedding models for semantic search
- **Reranker**: Document reranking models
- **Sequence Classification**: Text classification models
- **Token Classification**: Named entity recognition models
- **Masked Language Models**: BERT-style models

## Running on Amazon SageMaker

[sagemaker/](./sagemaker/) deploys the `openai_server` vLLM image (CUDA) as an Amazon SageMaker real-time endpoint
and puts the endpoint behind an OpenAI-compatible proxy on localhost, so `bench/`, the `slo-bench` skill, the Locust
notebooks and LiteLLM test it unchanged:

```bash
cd sagemaker
python endpoint.py deploy examples/openai_server-vllm/qwen3-8b.yaml       # image to ECR, model from S3, endpoint
python endpoint.py bench my-sweep -e SHAPES="1024:128" -e CONCURRENCIES="1 4 16"
python endpoint.py delete
```

The model comes from S3, shared with the training pipelines' snapshots; `--model` serves a model fine-tuned by a
SageMaker training pipeline. See [sagemaker/README.md](./sagemaker/README.md).

## Configuration System

The project uses YAML configuration files that specify:
- API endpoints and request templates
- Prompt generator modules and classes
- Template keys for dynamic content injection

Example configuration:
```yaml
endpoint_url: "http://localhost:8080/v1/chat/completions"
module_name: "llama3_prompt_generator"
module_dir: "modules/inst-semeval2017"
prompt_generator: "PromptGenerator"
template:
  model: ""
  max_tokens: 2048
  messages:
    - role: "user"
      content:
        - type: "text"
          text: ""
template_keys: ["model", "messages.[0].content.[0].text"]
```

## Testing Frameworks

### Locust Testing
- Concurrent load testing with configurable users and workers
- Real-time performance metrics
- CSV output for analysis
- Customizable test duration and spawn rates

### LiteLLM Testing
- OpenAI-compatible API standardization
- Custom endpoint handler for non-standard APIs
- Proxy-based testing architecture
- Integration with existing OpenAI tooling

## Prompt Generators

The `modules/` directory contains specialized prompt generators for different datasets and use cases:

- **inst-semeval2017**: Technical writing and keyphrase generation
- **ms-marco**: Document reranking pairs
- **squad-context**: Question-answering contexts
- **sahil2801-codealpca20k**: Code generation prompts
- **thudm-longbench**: Long context evaluation
- **mminstruction-m3it**: Multimodal instruction following

Each module provides dataset-specific prompt generation with appropriate formatting for different model types.

## Container Management

The framework automatically builds and manages Docker containers for different inference configurations:

```bash
# Build containers for detected hardware
bash scripts/build-containers.sh

# Launch inference server
bash launch.sh up

# Stop inference server
bash launch.sh down
```

## Performance Optimization

- **Tensor Parallelism**: Automatic configuration based on available hardware
- **Dynamic Batching**: Configurable batch sizes for optimal throughput
- **Model Caching**: EFS-based model storage for faster startup
- **Hardware Detection**: Automatic CUDA/Neuron detection and configuration

## Output and Analysis

Test results are saved in structured formats:
- **Locust**: CSV files with detailed performance metrics
- **LiteLLM**: JSON responses with timing information
- **Logs**: Comprehensive logging for debugging and analysis

## Advanced Usage

### Custom Prompt Generators
Create custom prompt generators by implementing the generator interface. The generator must return a list of items that map 1:1 to the template keys defined in your configuration file (excluding "model"). These items are injected into the template in the order specified by `template_keys`.

```python
class CustomPromptGenerator:
    def __init__(self):
        # Initialize your dataset or prompt source
        pass
    
    def __call__(self):
        # Yield lists of values that correspond to template_keys
        # Example: if template_keys = ["messages.[0].content.[0].text"]
        # then yield a single-item list with the prompt text
        for prompt in your_prompts:
            yield [prompt]  # Single item for single template key
            
        # For multiple template keys (excluding "model"):
        # if template_keys = ["messages.[0].content.[0].text", "max_tokens"]
        # then yield [prompt_text, max_tokens_value]
```

**Important Notes**:
- The number of items in the returned list must match the number of `template_keys` (excluding "model")
- Each item will be injected into the corresponding template key position
- **Model injection is handled automatically**: If "model" appears in `template_keys`, it is injected externally from the `MODEL` environment variable. Your prompt generator should NOT return a model value.

### Custom Configurations
Add new model configurations by creating YAML files in the appropriate `config/` subdirectory following the existing template structure.

### Environment Variables
Key environment variables for customization:
- `HF_TOKEN`: Hugging Face access token
- `MAX_MODEL_LEN`: Maximum model context length
- `TENSOR_PARALLEL_SIZE`: Tensor parallelism configuration
- `MAX_NUM_SEQS`: Maximum batch size

## Troubleshooting

### Common Issues

- **Container Build Failures**: Check `/tmp/build-<container>.log` (one log per container) for detailed error messages
- **Model Download Issues**: Verify HF_TOKEN and model access permissions
- **Memory Issues**: Adjust tensor parallel size or use smaller models
- **Network Timeouts**: Increase timeout values in configuration files

### Models with Custom Code (trust-remote-code Error)

**Error Symptoms**:
When launching certain models (e.g., Phi-3-Vision, some multimodal models), the server fails to start with:
```
pydantic_core._pydantic_core.ValidationError for ModelConfig
Value error, The repository [...] contains custom code which must be executed to correctly
load the model. Please pass the argument `trust_remote_code=True` to allow custom code to be run.
```

**Cause**:
Some models (particularly newer multimodal models) include custom modeling code in their HuggingFace repositories. vLLM requires explicit permission to execute this code for security reasons.

**Security Consideration**:
Enabling `trust-remote-code` allows the model repository to execute arbitrary Python code during model loading. Only enable this for models from trusted sources (official HuggingFace repositories from verified organizations like Microsoft, Meta, Mistral, etc.).

**Solution**:
To enable support for models with custom code, modify the vLLM configuration:

**File**: `openai_server/vllm/run.sh` (or `triton_inference_server/vllm/run.sh` for Triton)

**Location**: In the config generation section

**Add this line**:
```bash
# Generate config
cat > /tmp/config.yaml <<EOF
tokenizer: $MODEL_ID
model-impl: auto
tensor-parallel-size: $TENSOR_PARALLEL_SIZE
max-num-seqs: $MAX_NUM_SEQS
dtype: auto
max-model-len: $MAX_MODEL_LEN
max-num-batched-tokens: $MAX_MODEL_LEN
trust-remote-code: true    # Add this line
EOF
```

**After making the change**:
```bash
bash launch.sh down
bash launch.sh up
```

**Note**: This flag is safe for standard models (Llama, Mistral text-only, etc.) and will be ignored if the model doesn't contain custom code. However, it should only be enabled when needed and with trusted model sources due to the security implications of executing remote code.

## AI-Assisted Testing with Claude

This framework supports AI-assisted testing using the Claude AI agent on the AWS Deep Learning Desktop. Instead of manually stepping through notebooks, you can provide Claude with a prompt describing the model you want to test, and the agent will autonomously execute the full testing workflow.

See [CLAUDE-AI-PROMPT.md](./CLAUDE-AI-PROMPT.md) for ready-to-use prompt templates covering encoder models (embeddings, rerankers) and decoder models (text generation). The prompts are designed for use with the Claude AI agent running on the Deep Learning Desktop with the `gen-ai-inference-testing` folder open as its workspace. The agent analyzes the notebooks, configures infrastructure for your hardware, launches inference servers, runs Locust load tests, and reports results.

## Contributing

When adding new inference servers, engines, or model types:
1. Add appropriate configuration files in `config/`
2. Create container definitions in `containers/`
3. Add build scripts in `scripts/`
4. Update documentation and examples

This framework provides a comprehensive foundation for evaluating generative AI inference performance across diverse hardware and software configurations.