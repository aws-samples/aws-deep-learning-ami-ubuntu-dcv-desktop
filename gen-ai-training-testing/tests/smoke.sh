#!/usr/bin/env bash
# Smoke test of the training scripts: each runs for a few steps in its framework's container (built as the framework
# README says: accelerate:latest, ray_train:latest, ptl:latest, nemo2:latest), followed by the checkpoint conversion
# and test where the framework has them. Catches breakage from image, library or code changes; it does not measure
# quality. Needs one machine with 8 GPUs (tested on 8x H100); about 2 hours, most of it model loading and data
# preparation (cached after the first run).
#
#   tests/smoke.sh                 # every test, in order (later tests use earlier outputs, e.g. DPO the SFT model)
#   tests/smoke.sh --list          # test names
#   tests/smoke.sh --only acc-sft,acc-sft-convert      # these tests only
#   tests/smoke.sh --from acc-dpo  # this test and the ones after it
#
# SMOKE_HOME  HOME inside the containers: prepared datasets (datasets/) and outputs (results/); default ~/smoke-home
# HF_CACHE    Hugging Face cache, shared across runs (models and raw datasets); default ~/.cache/huggingface
# HF_TOKEN    passed to the containers if set, else read from ~/.hf_token if it exists (for gated models)
# Logs: $SMOKE_HOME/logs/<timestamp>/<test>.log and summary.txt. Exit status: number of failed tests (0 = all passed).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_HOME="${SMOKE_HOME:-$HOME/smoke-home}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
[[ -z "${HF_TOKEN:-}" && -f "$HOME/.hf_token" ]] && HF_TOKEN="$(cat "$HOME/.hf_token")"
export HF_TOKEN="${HF_TOKEN:-}"

D_TEXT=/smoke/datasets/cognitivecomputations_dolphin   # where the text SFT scripts prepare dolphin
D_VLM="--hf_dataset_name lmms-lab/LLaVA-NeXT-Data --hf_max_samples 2000"
SHORT="--max_steps 10 --eval_steps 10 --logging_steps 5 --max_eval_samples 32"
ACC="accelerate launch --config_file peft_accelerate_config.yaml"
# NeMo (Megatron-Bridge) takes a local Hugging Face snapshot directory, not a Hub id
NEMO_MODEL="\$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download(\"Qwen/Qwen3-8B\"))')"
VLM_TEST="python multimodal/vision_language/test_checkpoint.py --max_samples 32 --test_path \$(find /smoke/datasets/lmms-lab_LLaVA-NeXT-Data -name test.jsonl | head -1)"

# name | image | framework directory | command (run in /app = the framework directory, HOME=/smoke)
TESTS=(
  "acc-sft|accelerate:latest|accelerate|$ACC text/peft_accelerate.py --hfdc_split 'train[:2%]' $SHORT"
  "acc-sft-convert|accelerate:latest|accelerate|python shared/convert_checkpoint_to_hf.py --base_model Qwen/Qwen3-8B"
  "acc-sft-test|accelerate:latest|accelerate|python shared/test_checkpoint.py --base_model Qwen/Qwen3-8B --max_samples 32 --test_path \$(find $D_TEXT -name test.jsonl | head -1)"
  "acc-cpt|accelerate:latest|accelerate|accelerate launch --config_file cpt_accelerate_config.yaml text/cpt_accelerate.py --hfdc_split 'train[:1%]' --max_steps 10 --warmup_steps 2 --eval_steps 10 --save_steps 10 --max_eval_samples 32 --output_dir /smoke/results/cpt"
  "acc-dpo|accelerate:latest|accelerate|bash text/run_dpo_pipeline.sh --skip-sft --skip-convert-sft --max_steps 10 --logging_steps 5 --eval_steps 10 --save_steps 1000"
  "acc-rm|accelerate:latest|accelerate|$ACC text/reward_model_accelerate.py $SHORT"
  "acc-rm-convert|accelerate:latest|accelerate|python shared/convert_checkpoint_to_hf.py --base_model Qwen/Qwen3-8B --checkpoints_dir /smoke/results/reward_Qwen/Qwen3-8B --full_ft --sequence_classification"
  "acc-ppo|accelerate:latest|accelerate|$ACC text/ppo_accelerate.py --max_steps 2 --save_steps 100000"
  "acc-vlm|accelerate:latest|accelerate|$ACC multimodal/vision_language/peft_accelerate.py $D_VLM $SHORT --output_dir /smoke/results/vlm-qwen3-vl"
  "acc-vlm-test|accelerate:latest|accelerate|$VLM_TEST --output_dir /smoke/results/vlm-qwen3-vl"
  "acc-vlm-qwen3.5|accelerate:latest|accelerate|$ACC multimodal/vision_language/peft_accelerate.py --model_id Qwen/Qwen3.5-9B $D_VLM $SHORT --output_dir /smoke/results/vlm-qwen3.5"
  "acc-vlm-qwen3.5-test|accelerate:latest|accelerate|$VLM_TEST --model_id Qwen/Qwen3.5-9B --output_dir /smoke/results/vlm-qwen3.5"
  "acc-vlm-cpt|accelerate:latest|accelerate|accelerate launch --config_file cpt_accelerate_config.yaml multimodal/vision_language/cpt_accelerate.py $D_VLM --max_steps 10 --warmup_steps 2 --eval_steps 10 --save_steps 10 --max_eval_samples 32 --output_dir /smoke/results/vlm-cpt"
  "ray-sft|ray_train:latest|ray_train|python text/ray_train_sft.py --hfdc_split 'train[:2%]' $SHORT --results_dir results/ray-sft"
  "ray-sft-convert|ray_train:latest|ray_train|python shared/convert_checkpoint_to_hf.py --base_model Qwen/Qwen3-8B --checkpoints_dir /smoke/results/ray-sft/Qwen-Qwen3-8B"
  "ray-vlm|ray_train:latest|ray_train|python multimodal/vision_language/ray_train_vlm.py $D_VLM --max_steps 10 --eval_steps 10 --save_steps 10 --results_dir results/ray-vlm"
  "ray-vlm-convert|ray_train:latest|ray_train|python multimodal/vision_language/convert_checkpoint_to_hf.py --checkpoints_dir /smoke/results/ray-vlm/Qwen-Qwen3-VL-8B-Instruct-vlm-sft --output_dir /smoke/results/ray-vlm/converted.hf_peft"
  "ray-vlm-qwen3.5|ray_train:latest|ray_train|python multimodal/vision_language/ray_train_vlm.py --model_id Qwen/Qwen3.5-9B $D_VLM --max_steps 10 --eval_steps 10 --save_steps 10 --results_dir results/ray-vlm-qwen3.5"
  "ptl-sft|ptl:latest|ptl|python peft_hf.py --hfdc_split 'train[:2%]' --max_steps 10 --val_check_interval 10 --log_every_n_steps 5 --limit_val_batches 5 --results_dir results/ptl"
  "ptl-sft-convert|ptl:latest|ptl|python convert_checkpoint_to_hf.py --base_model Qwen/Qwen3-8B --checkpoints_dir results/ptl/checkpoints"
  "nemo-sft|nemo2:latest|nemo2|torchrun --nproc_per_node=8 peft_megatron.py --hf_model_id $NEMO_MODEL --max_steps 10 --val_check_interval 10 --limit_val_batches 5 --log_every_n_steps 5 --output_dir /smoke/results/nemo"
  "nemo-sft-convert|nemo2:latest|nemo2|python convert_checkpoint_to_hf.py --megatron_checkpoint /smoke/results/nemo/checkpoints --base_model $NEMO_MODEL"
)

ONLY=""; FROM=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --list) for t in "${TESTS[@]}"; do echo "${t%%|*}"; done; exit 0 ;;
    --only) ONLY=",$2,"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    *) echo "usage: $0 [--list] [--only a,b] [--from name]" >&2; exit 2 ;;
  esac
done

LOGS="$SMOKE_HOME/logs/$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$LOGS" "$HF_CACHE"
SUMMARY="$LOGS/summary.txt"
echo "smoke test $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null) on $(nvidia-smi -L | wc -l)x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); logs $LOGS" | tee "$SUMMARY"
failed=0; started=${FROM:+0}; started=${started:-1}
for t in "${TESTS[@]}"; do
  IFS='|' read -r name image fw cmd <<< "$t"
  [[ "$name" == "$FROM" ]] && started=1
  [[ $started == 1 ]] || continue
  [[ -n "$ONLY" && "$ONLY" != *",$name,"* ]] && continue
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    printf "%-24s FAIL  image %s not built (see %s/README.md)\n" "$name" "$image" "$fw" | tee -a "$SUMMARY"; failed=$((failed + 1)); continue
  fi
  t0=$(date +%s)
  docker run --rm --name "smoke-$name" --gpus all --shm-size=32g --ulimit memlock=-1 \
    -v "$REPO/$fw:/app" -w /app -e HOME=/smoke -v "$SMOKE_HOME:/smoke" -v "$HF_CACHE:/hf" -e HF_HOME=/hf \
    -e HF_TOKEN -e TOKENIZERS_PARALLELISM=false "$image" bash -lc "$cmd" > "$LOGS/$name.log" 2>&1
  rc=$?; dt=$(( $(date +%s) - t0 ))
  if [[ $rc == 0 ]]; then
    printf "%-24s PASS  %4d s\n" "$name" "$dt" | tee -a "$SUMMARY"
  else
    printf "%-24s FAIL  %4d s  exit %d: %s\n" "$name" "$dt" "$rc" "$(grep -E 'Error|error:' "$LOGS/$name.log" | tail -1 | cut -c1-160)" | tee -a "$SUMMARY"
    failed=$((failed + 1))
  fi
done
echo "$failed failed; summary $SUMMARY" | tee -a "$SUMMARY"
exit $failed
