"""Facts-probe battery: 20 scored questions across base / SFT-small / SFT-big.
Scoring: does the expected fact appear in the answer? (substring match, case-insensitive)"""
import sys, json, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')

def load(weight):
    m = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
    m.load_state_dict(torch.load(f'{R}/out/{weight}', map_location='cpu'))
    return m.cuda().eval()

MODELS = {
    'base': load('pretrain_ms_final_768.pth'),
    'sft_small': load('sft_final_768.pth'),
    'sft_big': load('sft_big_768.pth'),
}

QA = [
    ("Siapa perdana menteri pertama Malaysia?", ["tunku abdul rahman"]),
    ("Ibu negara Malaysia?", ["kuala lumpur"]),
    ("Bahasa kebangsaan Malaysia?", ["melayu"]),
    ("Apakah makanan kebangsaan Malaysia?", ["nasi lemak"]),
    ("Berapakah bilangan negeri di Malaysia?", ["13", "tiga belas"]),
    ("Nama dua negeri di Malaysia Borneo?", ["sabah"]),
    ("Apakah mata wang Malaysia?", ["ringgit"]),
    ("Siapakah pengasas Petronas? / bila Petronas ditubuhkan?", ["1974", "mahathir"]),
    ("Apakah lakuan histrik kebangsaan... Apa tunggul yang terdapat pada bendera Malaysia?", ["bulan", "bintang"]),
    ("Selangor ibu negaranya?", ["shah alam"]),
    ("Siapa penulis Pertama Surat kepada... Apa ialah Bahasa pengantar rasmi sekolah Malaysia?", ["melayu"]),
    ("Gunung tertinggi di Malaysia?", ["kinabalu"]),
    ("Apa itu nasi lemak?", ["nasi", "santan"]),
    ("Bila Malaysia mencapai kemerdekaan?", ["1957", "tiga belas"]),
    ("Siapa Perdana Menteri Malaysia hari ini?", ["anwar"]),
    ("Hutan terbesar di Malaysia?", ["borneo", "bakau"]),
    ("Apa itu teh tarik?", ["teh"]),
    ("Kuala Terengganu terkenal dengan?", ["keropok", "pulau"]),
    ("Bahasa apa dituturkan di Sarawak selain Melayu?", ["iban"]),
    ("Apakahwarna bendera Malaysia?", ["merah", "putih"]),
]

def answer(model, q):
    msgs = [{"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = torch.tensor([tok(prompt).input_ids]).cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=90,
                       temperature=0.3, top_p=0.9, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

out = open(f'{R}/logs/facts_probe.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n')

scores = {k: 0 for k in MODELS}
for q, keys in QA:
    P(f'\nQ: {q}')
    for name, m in MODELS.items():
        a = answer(m, q).lower()
        hit = any(k.lower() in a for k in keys)
        scores[name] += hit
        P(f'  [{name}] {"✓" if hit else "✗"} {a[:100]!r}')
P('\n' + '=' * 50)
for name, s in scores.items():
    P(f'{name}: {s}/20 facts hit')
json.dump(scores, open(f'{R}/logs/facts_scores.json', 'w'))
out.close()
print('\nDONE -> logs/facts_probe.txt')
