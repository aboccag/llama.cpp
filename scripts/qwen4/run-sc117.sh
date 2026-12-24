#!/usr/bin/env bash
set -euo pipefail

mode=${1:-run}
repo=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF
rev=7eeffa3
quant=${SC117_QUANT:-UD-Q4_K_M}
case "$quant" in
  UD-Q4_K_M|UD-IQ4_XS) ;;
  *) printf 'Quantification inconnue : %s\n' "$quant" >&2; exit 2 ;;
esac
dir=${SC117_DIR:-"$HOME/models/qwen4-35b-a3b-sc117"}
base="Qwen4-35B-A3B-abliterated-$quant"
first="$quant/$base-00001-of-00002.gguf"
second="$quant/$base-00002-of-00002.gguf"

if [[ "$mode" == download ]]; then
  hf=${HF_CLI:-"$HOME/.local/bin/hf"}
  if [[ ! -x "$hf" ]]; then hf=hf; fi
  exec "$hf" download "$repo" "$first" "$second" --revision "$rev" --local-dir "$dir"
fi

if [[ "$mode" != run && "$mode" != mtp ]]; then
  printf 'Usage: %s [download|run|mtp]\n' "$0" >&2
  exit 2
fi

server=${LLAMA_SERVER:-"$HOME/llama-qwen4/build/bin/llama-server"}
gpu=${SC117_GPU:-0}
if [[ ! -x "$server" ]]; then
  printf 'Binaire manquant : %s (llama.cpp b13077 ou plus récent recommandé).\n' "$server" >&2
  exit 1
fi
if [[ ! -s "$dir/$first" || ! -s "$dir/$second" ]]; then
  printf 'Les deux shards GGUF sont requis. Lance %s download.\n' "$0" >&2
  exit 1
fi

opts=()
if [[ "$mode" == mtp ]]; then
  opts+=(--spec-type draft-mtp --spec-draft-n-max "${SC117_DRAFT_MAX:-2}")
fi
if [[ -n "${LLAMA_API_KEY:-}" ]]; then
  opts+=(--api-key "$LLAMA_API_KEY")
fi
if [[ -n "${SC117_GPU_LAYERS:-}" ]]; then
  opts+=(-ngl "$SC117_GPU_LAYERS")
fi
if [[ -n "${SC117_CACHE_RAM:-}" ]]; then
  opts+=(--cache-ram "$SC117_CACHE_RAM")
fi

export CUDA_VISIBLE_DEVICES="$gpu"
exec "$server" -m "$dir/$first" --device CUDA0 --jinja -fa on \
  -ot per_layer_token_embd=CPU --fit "${SC117_FIT:-on}" -c "${SC117_CONTEXT:-16384}" \
  -ctk q8_0 -ctv q8_0 -np 1 --alias "${SC117_ALIAS:-qwen4-sc117}" \
  --host 127.0.0.1 --port "${SC117_PORT:-8185}" ${SC117_LOAD_MODE:+--load-mode "$SC117_LOAD_MODE"} "${opts[@]}"
