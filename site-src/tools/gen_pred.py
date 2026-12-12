#!/usr/bin/env python3
"""Build the list of Predict blocks for js/exercises.js from the chapter pages, or check it.

  python3 site-src/tools/gen_pred.py ROOT          rewrite the block between PRED:BEGIN and PRED:END
  python3 site-src/tools/gen_pred.py ROOT --check  exit 1 if the block differs from the pages
"""
import html, json, re, sys, pathlib

root = pathlib.Path(sys.argv[1])
src = root / "site-src"
chapters = json.loads((src / "chapters.json").read_text())
order = ["index"] + [c["slug"] for c in chapters]

def text(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()

def blocks(lang, slug):
    p = src / "pages" / lang / f"{slug}.html"
    if not p.exists():
        return None
    out = []
    s = p.read_text()
    for m in re.finditer(r'<div class="co predict"([^>]*)>(.*?)<div class="ans"', s, re.S):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        body = m.group(2)
        q = re.search(r"<p>(.*?)</p>", body, re.S)
        opts = re.findall(r'<button class="btn" data-o="(\w)"><b>\w</b>(.*?)</button>', body, re.S)
        out.append({"id": a["id"], "right": a["data-right"], "q": text(q.group(1)) if q else "",
                    "o": {k: text(v) for k, v in opts}})
    return out

items, warn, seen = [], [], {}
for slug in order:
    en, ru = blocks("en", slug), blocks("ru", slug)
    if en is None:
        warn.append(f"{slug}: page missing")
        continue
    if ru is None or [b["id"] for b in en] != [b["id"] for b in ru]:
        warn.append(f"{slug}: predict ids differ between en and ru")
        ru = ru or []
    rmap = {b["id"]: b for b in ru}
    for b in en:
        r = rmap.get(b["id"], {})
        if r and r["right"] != b["right"]:
            warn.append(f"{slug}#{b['id']}: data-right differs between en and ru")
        if b["id"] in seen:
            warn.append(f"{slug}#{b['id']}: id also used in {seen[b['id']]}; both share one stored answer")
        seen[b["id"]] = slug
        items.append({"ch": slug, "id": b["id"], "right": b["right"],
                      "en": [b["q"], b["o"]], "ru": [r.get("q", b["q"]), r.get("o", b["o"])]})

block = "const PRED = " + json.dumps(items, ensure_ascii=False, indent=0).replace("\n", "") + ";"
block = block.replace('}, {"ch"', '},\n{"ch"')
js = src / "js" / "exercises.js"
cur = js.read_text()
m = re.search(r"/\* PRED:BEGIN[^\n]*\*/\n(.*?)\n/\* PRED:END \*/", cur, re.S)
for w in warn:
    print("warning:", w, file=sys.stderr)
if "--check" in sys.argv:
    if not m or m.group(1) != block:
        print("js/exercises.js: the Predict list is out of date with the pages", file=sys.stderr)
        sys.exit(1)
    print(f"ok: {len(items)} predictions in sync")
else:
    new = cur[:m.start(1)] + block + cur[m.end(1):]
    js.write_text(new)
    print(f"wrote {len(items)} predictions")
