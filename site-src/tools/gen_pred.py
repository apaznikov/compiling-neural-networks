#!/usr/bin/env python3
"""Build the list of Predict blocks for js/exercises.js from the chapter pages, or check it.

  python3 site-src/tools/gen_pred.py ROOT          rewrite the block between PRED:BEGIN and PRED:END
  python3 site-src/tools/gen_pred.py ROOT --check  exit 1 if the block differs from the pages

A Predict block is any element whose class list holds "predict" (in any order, beside other classes); its
question is the first <p>, its options the buttons with data-o, up to the element whose class list holds "ans".
The text is read as the served design shows it: the rewordings of css/notebook/<page>.text.json are applied first,
so the exercises page quotes a question in the same words as its chapter.

Every warning is an error: a block without an id, a data-right, a question or two options; a right letter that is
not one of its options; ids, answers or option letters that differ between English and Russian; an id used twice.
On any of them nothing is written and the exit status is 1.
"""
import html, json, re, sys, pathlib

root = pathlib.Path(sys.argv[1])
src = root / "site-src"
chapters = json.loads((src / "chapters.json").read_text())
order = ["index"] + [c["slug"] for c in chapters]
warn = []

# the served design's rewordings of page text, by source file
REWORD = {}
for table in sorted((src / "css" / "notebook").glob("*.text.json")):
    for f, old, new in json.loads(table.read_text()):
        REWORD.setdefault(f, []).append((old, new))


def text(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def attrs(tag):
    return dict(re.findall(r'([\w-]+)="([^"]*)"', tag))


def has_class(tag, name):
    return name in attrs(tag).get("class", "").split()


def blocks(lang, slug):
    rel = f"pages/{lang}/{slug}.html"
    p = src / rel
    if not p.exists():
        return None
    s = p.read_text()
    for old, new in REWORD.get(rel, []):
        if s.count(old) == 1:
            s = s.replace(old, new)
    out = []
    for m in re.finditer(r"<div\b[^>]*>", s):
        if not has_class(m.group(0), "predict"):
            continue
        a = attrs(m.group(0))
        end = next((e for e in re.finditer(r"<div\b[^>]*>", s[m.end():]) if has_class(e.group(0), "ans")), None)
        where = f"{rel}: Predict {a.get('id', '(no id)')}"
        if end is None:
            warn.append(f"{where}: no .ans element after it")
            continue
        body = s[m.end():m.end() + end.start()]
        q = re.search(r"<p\b[^>]*>(.*?)</p>", body, re.S)
        opts = []
        for b in re.finditer(r"<button\b([^>]*)>(.*?)</button>", body, re.S):
            o = attrs(b.group(1)).get("data-o")
            if o is not None:
                opts.append((o, re.sub(r"^\s*<b>\w</b>", "", b.group(2))))
        letters = [k for k, _ in opts]
        if "id" not in a:
            warn.append(f"{where}: no id")
        if "data-right" not in a:
            warn.append(f"{where}: no data-right")
        if not q or not text(q.group(1)):
            warn.append(f"{where}: no question (<p>) before the options")
        if len(opts) < 2:
            warn.append(f"{where}: {len(opts)} option(s) with data-o")
        if len(set(letters)) != len(letters):
            warn.append(f"{where}: an option letter is used twice")
        if a.get("data-right") is not None and a["data-right"] not in letters:
            warn.append(f"{where}: data-right {a['data-right']!r} is not one of its options {letters}")
        out.append({"id": a.get("id", ""), "right": a.get("data-right", ""), "q": text(q.group(1)) if q else "",
                    "o": {k: text(v) for k, v in opts}})
    return out


items, seen = [], {}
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
        if r and sorted(r["o"]) != sorted(b["o"]):
            warn.append(f"{slug}#{b['id']}: option letters differ between en and ru")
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
if not m:
    print("js/exercises.js: no PRED:BEGIN … PRED:END block", file=sys.stderr)
    sys.exit(1)
if warn:
    print(f"gen_pred: {len(warn)} warning(s); every warning is an error, nothing written", file=sys.stderr)
    sys.exit(1)
if "--check" in sys.argv:
    if m.group(1) != block:
        print("js/exercises.js: the Predict list is out of date with the pages", file=sys.stderr)
        sys.exit(1)
    print(f"ok: {len(items)} predictions in sync")
else:
    new = cur[:m.start(1)] + block + cur[m.end(1):]
    js.write_text(new)
    print(f"wrote {len(items)} predictions")
