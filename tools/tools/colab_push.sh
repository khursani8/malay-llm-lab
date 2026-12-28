#!/bin/bash
# PUSH a run's inputs to the Colab VM: code + pinned data + lineage weights.
# Usage: colab_push.sh <exp> <config>   (reads exp/<exp>/configs/<config>.yaml)
set -euo pipefail
R=/home/sani/work/minimind
HOST=colab-minimind
EXP=$1; CFG=$2
PY=/home/sani/work/minimind/.venv/bin/python

# resolve data pin + lineage from the config
read -r DATA_VER LINEAGE_W <<< "$($PY -c "
import yaml
c = yaml.safe_load(open('$R/exp/$EXP/configs/$CFG.yaml'))
dv = c.get('data','').replace('@','.').split()[0]
lin = str(c.get('lineage',''))
w = lin.split()[1] if lin.startswith('from pretrain') else ''
print(dv, w)")"

echo "== push code (py/json/README only — never blanket-exclude a package dir) =="
rsync -az --exclude '*.jsonl' --exclude '*.npz' --exclude '*.pth' --exclude '*.pth.*' \
      --exclude out/ --exclude checkpoints/ --exclude checkpoints_colab/ --exclude logs/ \
      --exclude .venv/ --exclude .git/ --exclude __pycache__/ --exclude blog/ \
      --exclude data/ --exclude results/ \
      "$R/" "$HOST:/content/minimind/"
# dataset package py files (name-collision trap: dataset/ holds BOTH code and data)
rsync -az "$R/dataset/"*.py "$R/dataset/__init__.py" "$HOST:/content/minimind/dataset/"

echo "== push pinned data ($DATA_VER) + lineage weights ($LINEAGE_W) =="
rsync -az --timeout=300 "$R/data/${DATA_VER}.jsonl" "$R/data/manifest.json" "$HOST:/content/data/"
rsync -az --timeout=300 "$R/data/${DATA_VER}.meta.yaml" "$HOST:/content/data/" 2>/dev/null || true
if [ -f "$R/data/${DATA_VER}.packed.npz" ]; then
  rsync -az --timeout=600 "$R/data/${DATA_VER}.packed.npz" "$HOST:/content/data/"
fi
ssh "$HOST" "mkdir -p /content/minimind/out /content/minimind/results /content/results /content/minimind/checkpoints"
if [ -n "$LINEAGE_W" ] && [ -f "$R/out/${LINEAGE_W}_768.pth" ]; then
  rsync -az --timeout=600 "$R/out/${LINEAGE_W}_768.pth" "$HOST:/content/minimind/out/"
fi

echo "== push results scaffolding + config snapshot =="
rsync -az "$R/exp/$EXP/configs/$CFG.yaml" "$HOST:/content/exp/$EXP/configs/"
rsync -az "$R/exp/run.py" "$HOST:/content/exp/"

echo "PUSH DONE: exp=$EXP config=$CFG data=$DATA_VER lineage=$LINEAGE_W"
echo "VM paths: /content/minimind (code+weights) · /content/data (pinned data)"
