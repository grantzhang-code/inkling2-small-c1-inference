#!/bin/bash
# One entry point for the Inkling-2-Small concurrency-1 best configuration. Settings: config/c1_best.env (any variable
# can be overridden from the environment, e.g. MODEL=/data/Inkling2 PORT=31000 bash run.sh serve).
#
#   bash run.sh install          pod that cannot run the official image: unpack it into $OFFICIAL_ROOT (~3.5 min) and
#                                point /opt/sglang, /opt/python, /sgl-workspace at it. Skip inside the official image.
#   bash run.sh model            download the checkpoint into $MODEL if incomplete (367 GB) + serving config.json
#   bash run.sh serve            start the server in the background ($LOG_DIR/serve.log) and wait until it is healthy
#   bash run.sh smoke [N]        one synthetic request with N generated images (default 1); prints timings
#   bash run.sh bench <dir> [n]  concurrency-1 tok/s over the first n (24) captured requests listed in <dir>/order.txt
#   bash run.sh status           health + runtime links
#   bash run.sh stop             stop the server (then POST_STOP_HOOK)
#   bash run.sh restore          put back the /opt links and the original config.json
#   bash run.sh up [MODEL_DIR]   ONE-CLICK (= start.sh): official runtime if needed (auto-detected) + model + serve +
#                                smoke, then prints how to run inference
#   bash run.sh down             = stop.sh: stop + restore
set -euo pipefail
cd "$(dirname "$0")"
source config/c1_best.env
URL=http://127.0.0.1:$PORT
SGLANG_LINK=${SGLANG_LINK:-/opt/sglang}     # what env/switch_runtime.sh repoints (overridable only for tests)
log() { echo "[run.sh $(date -u +%H:%M:%SZ)] $*"; }
healthy() { curl -sf -m 5 "$URL/health" >/dev/null 2>&1; }

gpus_free() {
  for _ in $(seq 60); do
    used=$(nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "$used" -lt "$GPU_FREE_MIB" ] && return 0
    sleep 5
  done
  log "GPUs $GPUS still use ${used} MiB (> $GPU_FREE_MIB): something else is running there"; return 1
}

cmd_install() {
  python3 env/install_official_runtime.py --root "$OFFICIAL_ROOT" --digest "$SGLANG_IMAGE_DIGEST"
  bash env/switch_runtime.sh official
}

cmd_runtime() {
  # official runtime already unpacked and active / running inside the official image itself / otherwise install it
  if [ "$(readlink "$SGLANG_LINK" 2>/dev/null)" = "$OFFICIAL_ROOT/rootfs$SGLANG_LINK" ]; then
    log "runtime: official, unpacked in $OFFICIAL_ROOT"
  elif [ "${SGLANG_BUILD_COMMIT:-}" = "$OFFICIAL_SGLANG_COMMIT" ] && [ ! -L "$SGLANG_LINK" ]; then
    log "runtime: inside the official image (SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:0:8}), no install needed"
  else
    log "runtime: not the official one -> unpacking $SGLANG_IMAGE@${SGLANG_IMAGE_DIGEST:7:12} into $OFFICIAL_ROOT"
    cmd_install
  fi
}

cmd_model() {
  bash env/prepare_model.sh download
  bash env/prepare_model.sh serve
}

cmd_serve() {
  healthy && { log "already serving on $URL"; return 0; }
  mkdir -p "$LOG_DIR"
  [ -n "$PRE_SERVE_HOOK" ] && { log "PRE_SERVE_HOOK: $PRE_SERVE_HOOK"; bash -c "$PRE_SERVE_HOOK"; }
  gpus_free
  setsid nohup bash serve/serve_c1_best.sh > "$LOG_DIR/serve.log" 2>&1 < /dev/null &
  pid=$!; echo "$pid" > "$LOG_DIR/serve.pid"
  log "server pid $pid, log $LOG_DIR/serve.log; waiting for $URL/health (first start on a node: FA4 JIT, ~10-15 min)"
  t0=$SECONDS
  for _ in $(seq 360); do                      # up to 60 min
    healthy && { log "SERVE_READY $URL ($((SECONDS - t0)) s)"; return 0; }
    kill -0 "$pid" 2>/dev/null || { log "SERVE_FAILED: server exited"; tail -n 30 "$LOG_DIR/serve.log"; return 1; }
    sleep 10
  done
  log "SERVE_FAILED: not healthy after 60 min"; tail -n 30 "$LOG_DIR/serve.log"; return 1
}

case ${1:-} in
  install) cmd_install ;;
  model) cmd_model ;;
  serve) cmd_serve ;;
  smoke) python3 client/smoke_request.py --url "$URL" --images "${2:-1}" ;;
  bench)
    [ -n "${2:-}" ] || { echo "usage: run.sh bench <dir with order.txt> [n]"; exit 1; }
    out=results/bench-$(date -u +%Y%m%dT%H%M%SZ)
    python3 bench/c1_bench.py --url "$URL" --bodies "$2" --n "${3:-24}" --out "$out" --server-log "$LOG_DIR/serve.log"
    log "summary: $out/summary.json" ;;
  status)
    healthy && log "healthy on $URL" || log "not serving on $URL"
    bash env/switch_runtime.sh show ;;
  stop)
    bash serve/serve_c1_best.sh stop
    [ -n "$POST_STOP_HOOK" ] && { log "POST_STOP_HOOK: $POST_STOP_HOOK"; bash -c "$POST_STOP_HOOK"; }
    true ;;
  restore)
    bash env/switch_runtime.sh restore
    bash env/prepare_model.sh restore ;;
  up)
    [ -n "${2:-}" ] && { MODEL=$2; export MODEL; }
    log "[1/4] runtime"; cmd_runtime
    log "[2/4] model $MODEL"; cmd_model
    log "[3/4] server"; cmd_serve
    log "[4/4] smoke request"
    python3 client/smoke_request.py --url "$URL" || { log "smoke request failed, server log: $LOG_DIR/serve.log"; exit 1; }
    cat <<EOF

Inkling-2-Small is serving on $URL  (log: $LOG_DIR/serve.log)
  inference:  python3 infer.py --image ref1.png --image ref2.png --text "<instruction>" [--system prompt.txt] [--schema schema.json]
  batch:      python3 infer.py --jsonl requests.jsonl --out results.jsonl
  stop:       bash stop.sh
EOF
    ;;
  down)
    bash serve/serve_c1_best.sh stop
    [ -n "$POST_STOP_HOOK" ] && { log "POST_STOP_HOOK: $POST_STOP_HOOK"; bash -c "$POST_STOP_HOOK"; }
    bash env/switch_runtime.sh restore
    bash env/prepare_model.sh restore ;;
  all) cmd_install; cmd_model; cmd_serve; python3 client/smoke_request.py --url "$URL" ;;
  *) sed -n '2,18p' "$0"; exit 1 ;;
esac
