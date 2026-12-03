#!/bin/bash
# Get the Inkling-2-Small weights and switch config.json between the original and the serving version.
#   bash env/prepare_model.sh download   # $HF_REPO -> $MODEL (config/c1_best.env), 367 GB; skipped if already complete
#   bash env/prepare_model.sh serve      # config.json := original minus quantization_config (needed to serve)
#   bash env/prepare_model.sh restore    # config.json := original (what training / Miles conversion expects)
# The serving version only drops quantization_config from config.json (the checkpoint also ships hf_quant_config.json);
# every SGLang Inkling server we ran used it, and serve/serve_c1_best.sh refuses to start otherwise.
# The original is kept as config.json.orig.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/config/c1_best.env"
case ${1:-} in
  download)
    if [ -e "$MODEL/model.safetensors.index.json" ] && python3 - "$MODEL" <<'PY'
import json, os, sys
hf = sys.argv[1]
m = json.load(open(f'{hf}/model.safetensors.index.json'))['weight_map']
sys.exit(any(not os.path.exists(f'{hf}/{f}') for f in set(m.values()) | {'mtp.safetensors'}))
PY
    then echo "checkpoint already complete in $MODEL"; exit 0; fi
    mkdir -p "$MODEL"
    hf download "$HF_REPO" --local-dir "$MODEL"
    ;;
  serve)
    python3 - "$MODEL" <<'PY'
import json, os, sys
hf = sys.argv[1]
m = json.load(open(f'{hf}/model.safetensors.index.json'))['weight_map']
missing = [f for f in sorted(set(m.values()) | {'mtp.safetensors'}) if not os.path.exists(f'{hf}/{f}')]
assert not missing, f'missing weight files: {missing}'          # mtp.safetensors = the DSpark draft head
if not os.path.exists(f'{hf}/config.json.orig'):
    os.rename(f'{hf}/config.json', f'{hf}/config.json.orig')
c = json.load(open(f'{hf}/config.json.orig'))
c.pop('quantization_config', None)
json.dump(c, open(f'{hf}/config.json.serve', 'w'), indent=2)
PY
    cp "$MODEL/config.json.serve" "$MODEL/config.json"
    echo "config.json = serving version" ;;
  restore)
    [ -e "$MODEL/config.json.orig" ] && cp "$MODEL/config.json.orig" "$MODEL/config.json"
    echo "config.json = original" ;;
  *) echo "usage: prepare_model.sh download|serve|restore"; exit 1 ;;
esac
