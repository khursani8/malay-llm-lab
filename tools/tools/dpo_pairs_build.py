"""Build self-generated chat preference pairs for DPO.
Sample N answers per question from a given model, facts-judge scores them
(substring match on expected facts), chosen=best, rejected=worst.
Only keep questions with a real contrast (a hit AND a miss among samples)."""
import sys, json, argparse, torch
sys.path.insert(0, '/home/sani/malay-llm-lab')
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

R = '/home/sani/malay-llm-lab'
ap = argparse.ArgumentParser()
ap.add_argument('--weight', default='sft_big')
ap.add_argument('--out', default=f'{R}/dataset/ms_dpo_pairs.jsonl')
ap.add_argument('--samples', type=int, default=4)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(f'{R}/model_ms')
model = MiniMindForCausalLM(MiniMindConfig(vocab_size=len(tok)))
model.load_state_dict(torch.load(f'{R}/out/{args.weight}_768.pth', map_location='cpu'))
model = model.cuda().eval()

QA = [
    ("Siapa perdana menteri pertama Malaysia?", ["tunku abdul rahman"]),
    ("Ibu negara Malaysia?", ["kuala lumpur"]),
    ("Bahasa kebangsaan Malaysia?", ["melayu"]),
    ("Apakah makanan kebangsaan Malaysia?", ["nasi lemak"]),
    ("Berapakah bilangan negeri di Malaysia?", ["13", "tiga belas"]),
    ("Nyatakan dua negeri di Malaysia Borneo.", ["sabah"]),
    ("Apakah mata wang Malaysia?", ["ringgit"]),
    ("Bila Malaysia mencapai kemerdekaan?", ["1957"]),
    ("Gunung tertinggi di Malaysia?", ["kinabalu"]),
    ("Selangor ibu negaranya?", ["shah alam"]),
    ("Apakah fungsi Bank Negara Malaysia?", ["monetari", "bank pusat", "mata wang"]),
    ("Apakah isteri kepada, Apakah ibu kota Negeri Sembilan?", ["seremban"]),
    ("Ibu kota Pulau Pinang?", ["george town"]),
    ("Ibu kota Johor?", ["johor bahru"]),
    ("Ibu kota Sabah?", ["kota kinabalu"]),
    ("Ibu kota Sarawak?", ["kuching"]),
    ("Apakah bahasa rasmi Malaysia?", ["melayu"]),
    ("Siapa yang menulis Negaraku, lagu kebangsaan Malaysia?", ["pierre", "mamula"]),
    ("Apakah tandukan bendera Malaysia, bulan atau bintang?", ["bulan"]),
    ("Apakah laut di antara Semenanjung dan Sabah?", ["china selatan"]),
    ("Terangkan ringkas apa itu keropok lekor.", ["ikan", "keropok"]),
    ("Apakah ibu kota Perak?", ["ipoh"]),
    ("Apakah ibu kota Kedah?", ["alor setar"]),
    ("Apakah ibu kota Kelantan?", ["kota bharu"]),
    ("Apakah simbol pada bendera Malaysia yang melambangkan 13 negeri?", ["bintang", "13"]),
]

def judge(text, keys):
    t = text.lower()
    return sum(1 for k in keys if k.lower() in t)

def gen(model, q, temp):
    msgs = [{"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = torch.tensor([tok(prompt).input_ids]).cuda()
    o = model.generate(inputs=ids, attention_mask=torch.ones_like(ids), max_new_tokens=110,
                       temperature=temp, top_p=0.95, do_sample=True,
                       repetition_penalty=1.1, eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.shape[1]:], skip_special_tokens=False)

pairs = []
for q, keys in QA:
    samples = [gen(model, q, t) for t in (0.9, 0.7, 0.5, 0.9)][:args.samples]
    scored = sorted(((judge(s, keys), s) for s in samples), key=lambda x: -x[0])
    if scored[0][0] > scored[-1][0] and scored[0][0] >= 1:
        pairs.append({
            'question': q, 'keys': keys,
            'chosen': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': scored[0][1]}],
            'rejected': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': scored[-1][1]}],
        })
        print(f"PAIR ({scored[0][0]} vs {scored[-1][0]}): {q}")
    else:
        print(f"skip (no contrast): {q}")

with open(args.out, 'w') as f:
    for p in pairs:
        f.write(json.dumps({'chosen': p['chosen'], 'rejected': p['rejected']}, ensure_ascii=False) + '\n')
print(f"\n{len(pairs)} pairs -> {args.out}")
