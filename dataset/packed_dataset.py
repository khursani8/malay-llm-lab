"""Packed pretraining dataset: greedy-pack docs into fixed windows with exact
document boundaries. Returns per-token position_ids (reset per doc) and doc_ids
so the collate can build a block-diagonal attention mask. Pure PyTorch.

Memory-lean: tokens live in a flat array('H') (2 bytes/token, not ~28B Python
ints — a first version OOM-killed the box holding 163M list-ints). Tokenization
runs in chunks with rayon parallelism (workers must stay 0 when cache is absent).
Optional on-disk cache (npz) so Colab sessions skip init entirely."""
from torch.utils.data import Dataset
import torch
from datasets import load_dataset
import os, array
os.environ["TOKENIZERS_PARALLELISM"] = "true"   # safe: this class never forks before caching


class PackedPretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=340, cache_path=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.pad_token_id

        if cache_path and os.path.exists(cache_path):
            # zero-python-int load: .tolist() on 2.5B tokens = ~70GB of int objects (OOM).
            # array.frombytes copies raw uint16 straight from numpy — flat, fast, lean.
            import numpy as np
            z = np.load(cache_path)
            self.toks = array.array('H')
            self.toks.frombytes(np.ascontiguousarray(z['toks'], dtype=np.uint16).tobytes())
            self.doclens = array.array('H')
            self.doclens.frombytes(np.ascontiguousarray(z['doclens'], dtype=np.uint16).tobytes())
            self.offsets = [0] + z['offsets'].tolist()      # 8.2M ints ≈ 300MB — acceptable
            self.winlens = [0] + z['winlens'].tolist()
            return

        L = max_length
        bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
        samples = load_dataset('json', data_files=data_path, split='train')
        self.toks = array.array('H')       # flat packed-token stream
        self.offsets = []                  # window end positions in self.toks
        self.doclens = array.array('H')    # flat doc-length stream
        self.winlens = []                  # per window: number of docs (end index into doclens)
        cur_toks = array.array('H')
        cur_lens = array.array('H')

        def flush():
            self.toks.extend(cur_toks)
            self.offsets.append(len(self.toks))
            self.doclens.extend(cur_lens)
            self.winlens.append(len(self.doclens))
            del cur_toks[:]; del cur_lens[:]

        CHUNK = 5000
        n = len(samples)
        for s in range(0, n, CHUNK):
            # slice the dataset itself (NOT samples['text'], which materializes the
            # whole corpus as one giant python list — OOM'd at 8.9GB scale)
            for t in tokenizer(samples[s:s + CHUNK]['text'], add_special_tokens=False)['input_ids']:
                for i in range(0, len(t), L - 2):        # segment long docs to window size
                    doc = [bos] + t[i:i + L - 2] + [eos]
                    if len(cur_toks) + len(doc) > L and cur_toks:
                        flush()
                    cur_toks.extend(doc)
                    cur_lens.append(len(doc))
        if cur_toks:
            flush()
        self.offsets = [0] + self.offsets
        self.winlens = [0] + self.winlens

        if cache_path:
            import numpy as _np
            _np.savez_compressed(cache_path,
                                 toks=_np.frombuffer(self.toks, dtype=_np.uint16),
                                 offsets=_np.array(self.offsets[1:], dtype=_np.int64),
                                 doclens=_np.frombuffer(self.doclens, dtype=_np.uint16),
                                 winlens=_np.array(self.winlens[1:], dtype=_np.int64))

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        toks = self.toks[self.offsets[index]:self.offsets[index + 1]]
        doc_lens = self.doclens[self.winlens[index]:self.winlens[index + 1]]
        T, pad = self.max_length, self.pad_id
        n = len(toks)
        input_ids = list(toks) + [pad] * (T - n)
        labels = list(toks) + [-100] * (T - n)
        doc_ids, pos, d, p = [], [], 0, 0
        for dl in doc_lens:
            for _ in range(dl):
                doc_ids.append(d); pos.append(p); p += 1
            d += 1
            p = 0
        doc_ids += [max(d - 1, 0)] * (T - n)
        pos += [0] * (T - n)
        return (torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long),
                torch.tensor(doc_ids, dtype=torch.long),
                torch.tensor(pos, dtype=torch.long))


def np_load(path):
    import numpy as np
    return np.load(path)


def packed_collate(batch):
    """Stack rows and build the [B, 1, T, T] boolean mask: allow (same doc AND j <= i)."""
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    doc_ids = torch.stack([b[2] for b in batch])
    position_ids = torch.stack([b[3] for b in batch])
    T = input_ids.shape[1]
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]      # [B, T, T]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    attn_mask = (same_doc & causal).unsqueeze(1)               # [B, 1, T, T]
    return input_ids, labels, position_ids, attn_mask
