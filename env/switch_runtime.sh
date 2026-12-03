#!/bin/bash
# Point /opt/sglang, /opt/python and /sgl-workspace at the official runtime unpacked by install_official_runtime.py, or put
# back whatever they pointed at before. Refuses while an SGLang server is running.
#   bash env/switch_runtime.sh official | restore | show
#   OFFICIAL_ROOT (default /mnt/ephemeral/sglang-official)
# The first `official` saves the previous targets in $OFFICIAL_ROOT/links.prev ("-" = the path did not exist).
set -eu
OFFICIAL_ROOT=${OFFICIAL_ROOT:-/mnt/ephemeral/sglang-official}
RF=$OFFICIAL_ROOT/rootfs
PREV=$OFFICIAL_ROOT/links.prev
LINKS=${LINKS:-"/opt/sglang /opt/python /sgl-workspace"}
running() { ps -eo stat=,cmd= | awk '$1 !~ /^Z/' | grep -qE '[s]glang.launch_server|[s]glang::'; }
case ${1:-show} in
  show)
    for l in $LINKS; do echo "$l -> $(readlink "$l" || echo '(not a link)')"; done ;;
  official)
    [ -e "$OFFICIAL_ROOT/rootfs.done" ] || { echo "official runtime not installed in $OFFICIAL_ROOT"; exit 1; }
    running && { echo "sglang still running"; exit 1; }
    if [ ! -e "$PREV" ]; then
      for l in $LINKS; do
        if [ -L "$l" ]; then echo "$l $(readlink "$l")"
        elif [ -e "$l" ]; then echo "$l is a real directory, not touching it" >&2; exit 1
        else echo "$l -"; fi
      done > "$PREV.tmp" && mv "$PREV.tmp" "$PREV"
    fi
    for l in $LINKS; do
      [ -e "$RF$l" ] || { echo "skip $l (not in $RF)"; continue; }
      [ -e "$l" ] && [ ! -L "$l" ] && { echo "$l is a real directory, not touching it"; exit 1; }
      mkdir -p "$(dirname "$l")"; ln -sfn "$RF$l" "$l"; echo "$l -> $(readlink "$l")"
    done ;;
  restore)
    [ -e "$PREV" ] || { echo "nothing to restore ($PREV missing)"; exit 0; }
    running && { echo "sglang still running"; exit 1; }
    while read -r l t; do
      if [ "$t" = - ]; then [ -L "$l" ] && rm "$l"; echo "$l removed"
      else ln -sfn "$t" "$l"; echo "$l -> $t"; fi
    done < "$PREV"
    rm "$PREV" ;;
  *) echo "usage: switch_runtime.sh official|restore|show"; exit 1 ;;
esac
