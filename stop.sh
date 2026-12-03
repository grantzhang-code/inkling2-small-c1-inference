#!/bin/bash
# Stop the server and put back the runtime links and the original config.json (undo start.sh).
exec bash "$(dirname "$0")/run.sh" down
