#!/bin/bash
# One-click start of Inkling-2-Small with the measured concurrency-1 best config (488 tok/s on 8 x B300):
# official SGLang runtime (unpacked automatically if this pod does not run that image) -> checkpoint (downloaded if
# missing) -> server in the background -> one smoke request. Settings: config/c1_best.env.
#   bash start.sh [MODEL_DIR]          default MODEL_DIR from config/c1_best.env
exec bash "$(dirname "$0")/run.sh" up "$@"
