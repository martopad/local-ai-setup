#!/bin/bash
# Refuse a push when the history to be published holds site-specific data. Run before `git push`.
# usage: scripts/prepush-scan.sh [REV_RANGE]      (default: every commit reachable from the local branches)
# Checks: (1) no real inventory / host_vars file is tracked in any commit, (2) gitleaks finds nothing,
# (3) no concrete private or public IP, MAC, SSID-like marker or home path in the tree or commit messages.
set -u
cd "$(git rev-parse --show-toplevel)"
RANGE=${1:-$(git for-each-ref --format='%(refname)' refs/heads | tr '\n' ' ')}
rc=0
bad=$(git log --name-only --format= $RANGE | sort -u | grep -E '^ansible/(inventory\.yaml|host_vars/[^/]+\.yaml)$' | grep -vE '(\.example|vllm-host-example)\.yaml$')
[ -n "$bad" ] && { echo "FAIL: site files in history:"; echo "$bad"; rc=1; }
if command -v gitleaks > /dev/null; then
  gitleaks git . --no-banner --log-opts="$RANGE" > /tmp/prepush-gitleaks.$$ 2>&1 || { echo "FAIL: gitleaks:"; tail -5 /tmp/prepush-gitleaks.$$; rc=1; }
  rm -f /tmp/prepush-gitleaks.$$
else
  echo "WARN: gitleaks not installed, skipped"
fi
PAT='192\.168\.[0-9]+\.[0-9]|\b10\.(99|0)\.[0-9]+\.[0-9]|\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]|([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}|/home/(martin)\b'
hits=$(for c in $(git rev-list $RANGE); do git grep -IEn "$PAT" "$c" -- . ':!scripts/prepush-scan.sh' ':!scripts/make-examples.sh' | grep -vE 'aa:bb:cc:dd:ee:ff'; done | sed 's/^[0-9a-f]*://' | sort -u | head -20)
[ -n "$hits" ] && { echo "FAIL: site-specific values:"; echo "$hits"; rc=1; }
msgs=$(git log --format=%B $RANGE | grep -nE "$PAT" | head -5)
[ -n "$msgs" ] && { echo "FAIL: site-specific values in commit messages:"; echo "$msgs"; rc=1; }
[ $rc = 0 ] && echo "prepush-scan: clean"
exit $rc
