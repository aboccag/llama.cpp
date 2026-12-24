#!/usr/bin/env bash
# Qwen4 sur la RTX 5000 Ada avec le fork modifie (kernels fusionnes, brouillons DFlash2 + n-grammes, cache de graphes).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# bin/ (llama-server et ses bibliotheques), le brouillon df2-*.gguf et le script llama-server-*
inst="${QWEN4_INST:-$HOME/llama-cpp-ada-20261224h}"
export LLAMA_SERVER="$inst/llama-server-ada" LD_LIBRARY_PATH="$inst/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LLAMA_CKPT_DEVICE_MAX=${LLAMA_CKPT_DEVICE_MAX:-12}
# deux suites de calculs independantes en meme temps sur la carte, si chacune dure au moins 6 us (0 = arret)
export GGML_CUDA_FORK=${GGML_CUDA_FORK:-60}
export LLAMA_SHARE_COMPUTE_BUFFERS=0 LLAMA_GRAPH_SLOTS=16 LLAMA_SPEC_CUM_MIN=0.25 LLAMA_SPEC_CUM_STEP=2
export LLAMA_ARG_SPEC_DRAFT_MODEL="$inst/df2-Q8_0-head-q3_k.gguf" LLAMA_ARG_N_GPU_LAYERS_DRAFT=99
export SC117_GPU=${SC117_GPU:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | grep -m1 "RTX 5000 Ada" | cut -d, -f1)}
export SC117_QUANT=UD-Q4_K_M SC117_CONTEXT=262144 SC117_PORT=8186
export SC117_ALIAS=qwen4-sc117-long SC117_FIT=off SC117_GPU_LAYERS=99
export SC117_LOAD_MODE=none SC117_CACHE_RAM=16384 LLAMA_ARG_UBATCH=1024
export LLAMA_ARG_SPEC_DRAFT_N_UBATCH=512 LLAMA_ARG_BACKEND_SAMPLING=1
export LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K=q8_0 LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V=q8_0
exec bash "$here/run-sc117.sh" run
