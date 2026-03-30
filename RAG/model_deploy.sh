#!/usr/bin/env bash
set -euo pipefail

# Example: local vLLM OpenAI-compatible endpoint for Qwen3-VL-8B.
# Update --model to your local path if weights are downloaded offline.
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code
