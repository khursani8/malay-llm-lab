#!/usr/bin/env bash
# new-exp.sh NNN-slug [parent-branch]
#   1. create family branch (from parent, default: main)
#   2. add a git worktree under worktrees/
#   3. symlink the shared ignored artifact dirs into the worktree
#   4. stub configs/001.yaml and print a pre-filled issue body
set -euo pipefail
SLUG="${1:?usage: new-exp.sh NNN-slug [parent-branch]}"
PARENT="${2:-main}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRANCH="exp/${SLUG}"
cd "$ROOT"
git fetch origin "$PARENT" 2>/dev/null || true
git worktree add "$ROOT/worktrees/$SLUG" -b "$BRANCH" "$PARENT"
WT="$ROOT/worktrees/$SLUG"
for d in data out checkpoints logs; do
  [ -d "$ROOT/$d" ] && ln -sfn "$ROOT/$d" "$WT/$d"
done
mkdir -p "$WT/exp/$SLUG/configs"
cat > "$WT/exp/$SLUG/configs/001.yaml" <<YAML
# experiment family: $SLUG (forked from $PARENT)
desc: ''
hypothesis: ''
prediction: ''   # numeric, registered before running
trainer: ''
data: ''
params: {}
YAML
echo "worktree ready: $WT (branch $BRANCH)"
echo "next: create the pre-registration issue from .github/ISSUE_TEMPLATE/experiment.md"
