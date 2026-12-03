#!/bin/bash
# Get the Inkling-2-Small weights and switch config.json between the original and the serving version.
#   MODEL=/mnt/ephemeral/inkling2-lora/models/Inkling2 bash env/prepare_model.sh download   # HF thinkingmachines/Inkling-2-Small, 367 GB
#   MODEL=... bash env/prepare_model.sh serve     # config.json := original minus quantization_config (needed to serve)
#   MODEL=... bash env/prepare_model.sh restore   # config.json := original (what training / Miles conversion expects)
# The serving version only drops quantization_config from config.json (the checkpoint also ships hf_quant_config.json);
# every SGLang Inkling server we ran used it, and serve/serve_c1_best.sh refuses to start otherwise.
# The original is kept as config.json.orig.
set -euo pipefail
MODEL=${MODEL:?set MODEL to the Inkling-2-Small directory}
case ${1:-} in
  download)
    mkdir -p "$MODEL"
    hf download thinkingmachines/Inkling-2-Small --local-dir "$MODEL"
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
