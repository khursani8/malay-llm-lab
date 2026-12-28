
import json, html, re
d = json.load(open("/home/sani/malay-llm-lab/exp/hf_thread_41847.json"))
print("TITLE:", d.get("title"))
print("CREATED:", d.get("created_at"))
print("POSTS:", d.get("posts_count"))
print("---")
for p in d["post_stream"]["posts"]:
    print("=== POST", p["post_number"], "by", p["username"], "at", p["created_at"], "===")
    raw = p["cooked"]
    txt = re.sub(r"<br ?/?>", "\n", raw)
    txt = re.sub(r"</p>", "\n\n", txt)
    txt = re.sub(r"</?(pre|code)[^>]*>", "`", txt)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html.unescape(txt)
    print(txt.strip())
    print()

