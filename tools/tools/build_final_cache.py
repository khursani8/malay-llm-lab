"""Build the packed npz cache for the 2.5B final corpus (durable location)."""
import sys, time
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from dataset.packed_dataset import PackedPretrainDataset
t0 = time.time()
ds = PackedPretrainDataset('/home/sani/malay-llm-lab/dataset/ms_final_2p5b.jsonl',
                           AutoTokenizer.from_pretrained('/home/sani/malay-llm-lab/model_ms'),
                           max_length=340,
                           cache_path='/home/sani/malay-llm-lab/dataset/ms_final_packed.npz')
real = sum(ds.doclens)
print(f"windows: {len(ds):,} | fill: {real/(len(ds)*340):.3f} | tokens: {real/1e9:.2f}B | {time.time()-t0:.0f}s", flush=True)
