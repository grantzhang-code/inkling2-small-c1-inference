#!/bin/bash
# Inkling-2-Small, best concurrency-1 configuration on one 8 x B300 node (measured 488 tok/s, 2026-12-01):
#   official SGLang runtime (lmsysorg/sglang:dev-inkling-2-small, nightly-dev-20261115-7b5fb39b)
#   + TP8 / EP8 + DSpark speculative decoding (draft head = the checkpoint's mtp.safetensors, 7 draft tokens / step)
#   + block verification of the drafts (--speculative-use-block-verification; output distribution unchanged)
#   + MegaMoE (--moe-a2a-backend megamoe; the image's own deep_gemm)
# Weights / precision unchanged: NVFP4 + MXFP8 experts, BF16 KV cache, fa4 attention, page 128, context 65,536.
# Settings come from config/c1_best.env (environment variables override it).
#
#   bash serve/serve_c1_best.sh          # foreground; OpenAI-compatible API on :$PORT  (run.sh serve = background)
#   bash serve/serve_c1_best.sh stop
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/config/c1_best.env"
if [ "${1:-}" = stop ]; then
  pkill -f '[s]glang.launch_server' || true
  for _ in $(seq 60); do ps -eo stat=,cmd= | awk '$1 !~ /^Z/' | grep -qE '[s]glang::|[s]glang.launch_server' || break; sleep 2; done
  pkill -9 -f '[s]glang::' || true; pkill -9 -f '[s]glang.launch_server' || true
  echo STOPPED; exit 0
fi
# Runtime unpacked by env/install_official_runtime.py (pods that cannot run the image): use it. Inside the official image
# itself there is no $OFFICIAL_ROOT/official.env and nothing is sourced.
if [ -e "$OFFICIAL_ROOT/official.env" ]; then
  L=${SGLANG_LINK:-/opt/sglang}
  [ "$(readlink "$L")" = "$OFFICIAL_ROOT/rootfs$L" ] || { echo "run: bash env/switch_runtime.sh official"; exit 1; }
  source "$OFFICIAL_ROOT/official.env"
fi
# Coyote hold pods export EFA / OFI-NCCL settings for multi-node jobs; a single-node server must not load them, and the
# unpacked rootfs' own library directories are not put on LD_LIBRARY_PATH (exactly as measured).
unset FI_PROVIDER FI_EFA_USE_DEVICE_RDMA FI_EFA_FORK_SAFE NCCL_NET_PLUGIN
LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v -E 'ofi-nccl|miles-runtime/rootfs|sglang-official/rootfs' | paste -sd: -)
export LD_LIBRARY_PATH SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES=$GPUS
export HF_HOME=${HF_HOME:-$(dirname "$MODEL")/hf-home}
[ -e "$MODEL/config.json" ] || { echo "no checkpoint in $MODEL: bash run.sh model"; exit 1; }
grep -q quantization_config "$MODEL/config.json" && { echo "config.json still has quantization_config: bash env/prepare_model.sh serve"; exit 1; }
echo "[serve_c1_best $(date -u +%H:%M:%SZ)] python=$(command -v python) sglang=$(python -c 'import sglang; print(sglang.__version__)' 2>/dev/null) model=$MODEL gpus=$GPUS port=$PORT"
# shellcheck disable=SC2086
exec python -m sglang.launch_server --model-path "$MODEL" --host 0.0.0.0 --port "$PORT" \
  --tp-size "$TP" --ep-size "$EP" --attention-backend fa4 --bf16-gemm-backend torch --page-size 128 \
  --mem-fraction-static "$MEMFRAC" --context-length "$CONTEXT" --enable-multimodal \
  --served-model-name "$SERVED_NAME" --trust-remote-code \
  --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --speculative-use-block-verification \
  --max-running-requests "$MAX_RUNNING" --cuda-graph-max-bs-decode "$MAX_RUNNING" $EXTRA
