import re, html
t = open('/home/sani/work/minimind/exp/claim_check/paper.html', encoding='utf-8').read()
t = re.sub(r'<script.*?</script>', ' ', t, flags=re.S)
t = re.sub(r'<style.*?</style>', ' ', t, flags=re.S)
t = re.sub(r'<[^>]+>', ' ', t)
t = html.unescape(t)
t = re.sub(r'\s+', ' ', t)
i = t.find('Real switching inside a sentence')
print(t[max(0, i-2500):i+4000])
