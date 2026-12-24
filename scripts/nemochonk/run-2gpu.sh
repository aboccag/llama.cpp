#!/usr/bin/env bash
# NemoChonk Nano 95B (UD-Q4_K_XL, experts en MXFP4 comme l original) sur les deux cartes, 204 800 tokens, brouillon MTP.
# Les deux Qwen doivent etre arretes. L Ada prend les premieres couches ; la 4090 les dernieres, la sortie et le brouillon.
# Cet ordre (CUDA1,CUDA0) permet au brouillon de partager le tampon de calcul du modele.
set -euo pipefail
inst="${NEMO_INST:-$HOME/llama-cpp-ada-20261224j}"
M="$HOME/models/nemochonk-nano-95b-a7b-preview/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
D="${NEMO_DRAFT:-$HOME/models/nemochonk-mtp-leger/mtp-q3_k.gguf}"
export LD_LIBRARY_PATH="$inst/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gpu() { nvidia-smi --query-gpu=uuid,name --format=csv,noheader | grep -m1 "$1" | cut -d, -f1; }
export CUDA_VISIBLE_DEVICES=${NEMO_GPUS:-$(gpu "RTX 4090"),$(gpu "RTX 5000 Ada")}
export LLAMA_GRAPH_SLOTS=${LLAMA_GRAPH_SLOTS:-16} GGML_CUDA_FORK=${GGML_CUDA_FORK:-60} LLAMA_SHARE_COMPUTE_BUFFERS=1
# la 4090 est presque pleine : pres de la limite, un nouveau plan CUDA remplace le plus ancien
export GGML_CUDA_GRAPH_MEM_RESERVE_MIB=${GGML_CUDA_GRAPH_MEM_RESERVE_MIB:-320} LLAMA_CKPT_DEVICE_MAX=0
exec "$inst/bin/llama-server" -m "$M" -ngl 99 -fa on -np 1 --jinja --host 127.0.0.1 --port "${NEMO_PORT:-8187}" \
  --alias nemochonk-95b --load-mode none --cache-ram "${NEMO_CACHE_RAM:-8192}" --fit off --backend-sampling \
  --device CUDA1,CUDA0 -sm layer -ts "${NEMO_TS:-24,17}" -ot token_embd=CPU \
  -c "${NEMO_CONTEXT:-204800}" -ub "${NEMO_UB:-256}" -ctk q8_0 -ctv q8_0 \
  -md "$D" -ngld 99 -otd token_embd=CPU --spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 24 --spec-draft-n-max "${NEMO_NMAX:-2}" \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 "$@"
