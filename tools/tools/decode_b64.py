import json, base64, re, sys
p = sys.argv[1]
out = sys.argv[2]
raw = open(p).read()
try:
    d = json.loads(raw)
except Exception as e:
    m = re.search(r'"b64":\s*"([^"]+)"', raw)
    d = {"b64": m.group(1)} if m else {}
    print("json parse failed:", e)
meta = {k: v for k, v in d.items() if k != "b64"}
print("META:", meta)
if d.get("b64"):
    pdf = base64.b64decode(d["b64"])
    open(out, "wb").write(pdf)
    print("wrote", out, len(pdf), "bytes, magic:", pdf[:5])
