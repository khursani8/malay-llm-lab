import json, urllib.request
targets = ['rasa dia macam mana', 'hai weh', 'kenapa', 'ah makanan bagi aku macam struggle kan']
found = {t: [] for t in targets}
for off in range(0, 3241, 100):
    url = f"https://datasets-server.huggingface.co/rows?dataset=malaysia-ai/malay-conversational-speech-corpus&config=default&split=train&offset={off}&length=100"
    try:
        with urllib.request.urlopen(url) as r:
            d = json.load(r)
    except Exception as e:
        print('offset', off, 'error', e); continue
    for row in d.get('rows', []):
        t = row['row']['Y']
        for tg in targets:
            if t.strip().lower() == tg:
                found[tg].append((row['row']['id'], row['row']['gender']))
for tg in targets:
    print(repr(tg), '-> exact matches:', len(found[tg]), found[tg][:3])
