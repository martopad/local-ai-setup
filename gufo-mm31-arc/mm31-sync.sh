#!/usr/bin/env bash
# M3.1 gufo extension sync: local source of truth -> m5ai02 build box.
# Usage: mm31-sync.sh            # rsync + build on m5ai02
#        mm31-sync.sh --nosync   # just check local tree (no transfer)
set -euo pipefail
cd "$(dirname "$0")"
K=~/.ssh/keys/root.key
SRC=mm31-src-minimax_m3/
DST=root@m5ai02:/home/prod/gufo-lab/src/models/minimax_m3/

# 1) local -> m5ai02 (-c = compare by content, so only real edits transfer;
#    no --delete: never remove files that exist only on m5ai02)
rsync -avzc -e "ssh -i $K -o ConnectTimeout=30 -o BatchMode=yes" "$SRC" "$DST"

echo "=== building on m5ai02:"
ssh -i $K -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=10 root@m5ai02 \
  'cd /home/prod/gufo-lab && timeout 300 bash build-mm31.sh 2>&1 | grep -iE "error:|fatal|gufo release build"; echo build_exit=${PIPESTATUS[0]}'
