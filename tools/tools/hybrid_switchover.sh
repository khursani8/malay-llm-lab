#!/bin/bash
# HYBRID SWITCHOVER: pull Colab checkpoint → start local 3090 with resume
set -u
R=/home/sani/malay-llm-lab
echo "=== pulling checkpoint from Colab ===" >> $R/logs/scaleup_h512.log
rsync -az --timeout=120 colab-minimind:/content/minimind/checkpoints/001_h512_resume.pth \
      $R/checkpoints/ 2>>$R/logs/scaleup_h512.log && \
  echo "ckpt pulled: $(ls -la $R/checkpoints/001_h512_768_resume.pth 2>/dev/null | awk '{print $5/1e9" GB"}')" >> $R/logs/scaleup_h512.log || \
  echo "no ckpt on VM (fresh start)" >> $R/logs/scaleup_h512.log
# also pull whatever training log exists
rsync -az --timeout=60 colab-minimind:/content/scaleup_h512.log $R/logs/scaleup_h512_colab.log 2>/dev/null || true
echo "=== starting local 3090 (night tariff) ===" >> $R/logs/scaleup_h512.log
cd $R/trainer && PYTHONUNBUFFERED=1 ../.venv/bin/python train_pretrain_packed_instr.py \
  --tokenizer_path ../model_ms \
  --data_path ../data/pretraining.v3.packed.npz \
  --dataset_cache ../data/pretraining.v3.packed.npz \
  --hidden_size 512 --num_hidden_layers 8 \
  --save_weight 001_h512 \
  --epochs 1 --max_seq_len 340 \
  --batch_size 32 --accumulation_steps 8 \
  --learning_rate 5e-4 \
  --log_interval 200 --save_interval 2000 \
  --from_resume 1 \
  --norm_log_interval 50 \
  >> $R/logs/scaleup_h512.log 2>&1

# CRITICAL: shut down the Colab session after pulling (don't burn CUs)
colabo down 2>/dev/null || true
