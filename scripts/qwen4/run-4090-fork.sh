#!/usr/bin/env bash
# Qwen4 IQ4_XS sur la RTX 4090 avec le fork modifie, poids et cache en VRAM (table de n-grammes et table des tokens en RAM).
# 204 800 tokens. Moins de contexte : SC117_CONTEXT=98304 scripts/qwen4/run-4090-fork.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# bin/ (llama-server et ses bibliotheques), le brouillon df2-*.gguf et le script llama-server-*
inst="${QWEN4_INST:-$HOME/llama-cpp-ada-20261224i}"
export LLAMA_SERVER="$inst/llama-server-4090" LD_LIBRARY_PATH="$inst/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# PCIe x16 : les points de reprise passent vite par la RAM, ils ne prennent pas de VRAM
export LLAMA_CKPT_DEVICE_MAX=0
# les plans CUDA captures prennent de la VRAM : pres de la limite, un nouveau remplace le plus ancien
export GGML_CUDA_GRAPH_MEM_RESERVE_MIB=${GGML_CUDA_GRAPH_MEM_RESERVE_MIB:-320}
export GGML_CUDA_FORK=${GGML_CUDA_FORK:-60}
export LLAMA_SHARE_COMPUTE_BUFFERS=1 LLAMA_GRAPH_SLOTS=${LLAMA_GRAPH_SLOTS:-16} LLAMA_SPEC_CUM_MIN=0.25 LLAMA_SPEC_CUM_STEP=1
export LLAMA_ARG_SPEC_DRAFT_MODEL="$inst/df2-Q4_K_M-head-q3_k.gguf" LLAMA_ARG_N_GPU_LAYERS_DRAFT=99
export SC117_GPU=${SC117_GPU:-$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | grep -m1 "RTX 4090" | cut -d, -f1)}
export SC117_QUANT=UD-IQ4_XS SC117_CONTEXT=${SC117_CONTEXT:-204800} SC117_PORT=8185
export SC117_ALIAS=qwen4-sc117-iq4-4090 SC117_FIT=off SC117_GPU_LAYERS=99
export SC117_LOAD_MODE=none SC117_CACHE_RAM=8192 LLAMA_ARG_UBATCH=${LLAMA_ARG_UBATCH:-512}
export LLAMA_ARG_SPEC_DRAFT_N_UBATCH=${LLAMA_ARG_SPEC_DRAFT_N_UBATCH:-512} LLAMA_ARG_BACKEND_SAMPLING=1
export LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K=q8_0 LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V=q8_0
exec bash "$here/run-sc117.sh" run
