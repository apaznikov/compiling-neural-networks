#!/usr/bin/env python3
"""Generate the site into docs/ (English) and docs/ru/ (Russian).

Page sources are HTML fragments in site-src/pages/<lang>/<slug>.html whose first
line is a JSON comment with page metadata. The build expands these directives:

  <codefile src="programs/..." lang="cuda" lines="10-30">  code shown from the file that runs
  <pre data-lang="wgsl">...</pre>                          inline code, highlighted
  <runlog src="runs/<date>/<file>" lines="1-20">            a recorded run, copied verbatim

It refuses to build when a file a directive names is missing, when two languages
disagree on the set of pages, or when the output contains a local path.
Recorded tables from runs/ go to docs/data.js for the widgets.
"""
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from highlight import WRAP, highlight, wrap_lines

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "site-src"
OUT = pathlib.Path(os.environ["OUT_DIR"]).resolve() if os.environ.get("OUT_DIR") else ROOT / "docs"
REPO = "https://github.com/apaznikov/compiling-neural-networks"
LANGS = ["en", "ru"]
EXTRA = ["exercises", "instructors", "glossary"]
# The course is built in the "SSA notebook" design: css/notebook.css is the stylesheet and
# css/notebook/<page>.css replaces each page's own <style>. STYLE=site builds the earlier print
# design from css/site.css and the pages' own <style>. A default build of docs/ also builds the
# print design into docs/preview/ (PREVIEW=1), each page with a banner linking to the same page
# of the course, so that the earlier design stays visible on the live site.
STYLE = os.environ.get("STYLE", "notebook")
PREVIEW = os.environ.get("PREVIEW") == "1"
# the tab icon: two SSA pills in the notebook design, the primary-colour shapes in the print one
ICON = {"site": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' fill='%23f4f1ea'/%3E%3Ccircle cx='5' cy='5' r='4' fill='%23d4301f'/%3E%3Crect x='8' y='8' width='8' height='8' fill='%231f4fa3'/%3E%3Cpath d='M1 15L7 9V15Z' fill='%23f0bd1d'/%3E%3C/svg%3E",
        "notebook": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3.5' fill='%230f1c1a'/%3E%3Cpath d='M8 7.5V9' stroke='%238aa69d' stroke-width='1.2'/%3E%3Crect x='2.6' y='3' width='10.8' height='4.6' rx='2.3' fill='%237fd6b0'/%3E%3Crect x='2.6' y='9' width='10.8' height='4.6' rx='2.3' fill='none' stroke='%237cc3ff' stroke-width='1.2'/%3E%3C/svg%3E"}[STYLE]
FONTS = {"site": "https://fonts.googleapis.com/css2?family=Jost:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap",
         "notebook": "https://fonts.googleapis.com/css2?family=Martian+Mono:wght@500;600&family=Onest:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap"}[STYLE]
# Patterns that must not reach docs/: local paths, plus host-specific ones listed one regular
# expression per line in .leak-patterns at the repository root (not committed: it names the hosts).
_local = ROOT / ".leak-patterns"
LEAKS = [re.compile(p) for p in (r"/home/\w+", r"\bscratchpad\b") +
         tuple(l.strip() for l in (_local.read_text().splitlines() if _local.exists() else []) if l.strip() and not l.startswith("#"))]

errors = []
PARTIAL = os.environ.get("PARTIAL") == "1"  # skip missing pages while chapters are being written


# The footer's line to the author's other courses and homepage. The same list is in every course's
# build.py (gpu-from-the-inside, compiling-neural-networks, memory-safety-in-hardware): a new course
# goes into all of them, with its name in i18n "courseNames". The homepage's Teaching section is the
# full list.
HOME = "https://apaznikov.github.io/"
COURSES = [("gpu-from-the-inside", "GPU from the inside"),
           ("compiling-neural-networks", "Compiling neural networks"),
           ("memory-safety-in-hardware", "Memory safety in hardware")]
ME = "compiling-neural-networks"


def more_courses(T, lang):
    sub = "ru/" if lang == "ru" else ""
    names = T.get("courseNames", {})
    links = " · ".join(f'<a href="{HOME}{slug}/{sub}">{names.get(slug, en)}</a>' for slug, en in COURSES if slug != ME)
    return '<p class="more">' + T["moreCourses"].format(links=links, all=HOME + "#teaching", home=HOME) + "</p>"


def fail(msg):
    errors.append(msg)


def latest_run():
    runs = sorted(p for p in (ROOT / "runs").glob("*") if p.is_dir())
    return runs[-1] if runs else None


def parse_tsv(path):
    """A record: '# key<TAB>value' meta lines, then 'table<TAB>name', a header, rows."""
    meta, tables, cur, head = {}, {}, None, None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        if line.startswith("# "):
            meta[f[0][2:]] = f[1] if len(f) > 1 else ""
        elif f[0] == "table":
            cur, head = f[1], None
            tables[cur] = []
        elif head is None:
            head = f
        else:
            row = {}
            for k, v in zip(head, f):
                try:
                    row[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
                except ValueError:
                    row[k] = v
            tables[cur].append(row)
    return meta, tables


def data_js():
    rec = {}
    run = latest_run()
    if run:
        for p in sorted(run.glob("*.tsv")):
            meta, tables = parse_tsv(p)
            rec[p.stem] = {"run": run.name, "meta": meta, "tables": tables}
    return "window.REC=" + json.dumps(rec, separators=(",", ":")) + ";\n"


def slice_lines(text, spec):
    if not spec:
        return text.rstrip("\n")
    lines = text.splitlines()
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += lines[int(a) - 1:int(b or a)]
    return "\n".join(out)


def wrap_attrs(lang):
    return f' class="wrap" style="--h:{WRAP[lang]}"' if lang in WRAP else ""


def codebox(code, lang, label, href, T, pid=None):
    idattr = f' id="{pid}"' if pid else ""
    bar = f'<span>{label}</span>' if not href else f'<a href="{href}">{html.escape(label)}</a>'
    body = highlight(code, lang)
    if lang in WRAP:
        body = wrap_lines(body)
    return (f'<div class="codebox"><div class="bar">{bar}<button class="copy" type="button">{T["copy"]}</button></div>'
            f'<pre{idattr}{wrap_attrs(lang)}><code class="lang-{lang}">{body}</code></pre></div>')


def attrs(s):
    return dict(re.findall(r'(\w[\w-]*)="([^"]*)"', s))


def expand(body, T, page):
    def codefile(m):
        a = attrs(m.group(1))
        p = ROOT / a["src"]
        if not p.exists():
            fail(f"{page}: codefile {a['src']} missing")
            return ""
        code = slice_lines(p.read_text(), a.get("lines"))
        label = a["src"] + (f' · {a["lines"]}' if a.get("lines") else "")
        href = f'{REPO}/blob/main/{a["src"]}' + (f'#L{a["lines"].split("-")[0]}' if a.get("lines") else "")
        return codebox(code, a.get("lang", "c"), label, href, T)

    def inline(m):
        a = attrs(m.group(1))
        code = html.unescape(m.group(2)).strip("\n")
        return codebox(code, a.get("data-lang", ""), a.get("data-label", a.get("data-lang", "")), None, T, a.get("id"))

    def runlog(m):
        a = attrs(m.group(1))
        src = a["src"]
        if src.startswith("runs/latest/"):
            run = latest_run()
            src = f"runs/{run.name}/" + src[len("runs/latest/"):] if run else src
        p = ROOT / src
        if not p.exists():
            fail(f"{page}: runlog {src} missing")
            return ""
        text = slice_lines(p.read_text(), a.get("lines"))
        meta, _ = parse_tsv(p) if p.suffix == ".tsv" else ({}, {})
        dev = meta.get("device", a.get("device", ""))
        date = src.split("/")[1]
        lab = T["recordedOn"].format(html.escape(dev), date) if dev else date
        return (f'<div class="run"><div class="rh"><span><span class="tag rec">{T["recorded"]}</span> {lab}</span>'
                f'<a href="{REPO}/blob/main/{src}">{T["rawRecord"]}: {html.escape(p.name)}</a></div>'
                f'<pre><code>{highlight(text, a["lang"]) if a.get("lang") else html.escape(text)}</code></pre></div>')

    body = re.sub(r"<codefile\b([^>]*)/?>(?:</codefile>)?", codefile, body)
    body = re.sub(r"<pre\b([^>]*data-lang=[^>]*)>(.*?)</pre>", inline, body, flags=re.S)
    body = re.sub(r"<runlog\b([^>]*)/?>(?:</runlog>)?", runlog, body)
    return body


def toc(body, T):
    items = re.findall(r'<h2 id="([\w-]+)"[^>]*>(.*?)</h2>', body, re.S)
    if len(items) < 2:
        return ""
    links = "".join(f'<a href="#{i}">{re.sub("<[^>]+>", "", t)}</a>' for i, t in items)
    return f'<nav class="toc" aria-label="{T["onThisPage"]}"><div class="w">{links}</div></nav>'


def build_lang(lang, chapters):
    T = json.loads((SRC / "i18n" / f"{lang}.json").read_text())
    pre = "" if lang == "en" else "../"
    out = OUT if lang == "en" else OUT / lang
    out.mkdir(parents=True, exist_ok=True)
    order = ["index"] + [c["slug"] for c in chapters] + EXTRA
    titles = {"index": T["home"], "exercises": T["exercises"], "instructors": T["instructors"], "glossary": T["glossary"]}
    for c in chapters:
        titles[c["slug"]] = c[lang][0]
    for i, slug in enumerate(order):
        src = SRC / "pages" / lang / f"{slug}.html"
        if not src.exists():
            # a tree with no pages at all (the generator before any chapter) builds empty
            if not PARTIAL and any((SRC / "pages" / lang).glob("*.html")):
                fail(f"{lang}/{slug}.html missing")
            continue
        raw = src.read_text()
        m = re.match(r"\s*<!--(.*?)-->", raw, re.S)
        meta = json.loads(m.group(1)) if m else {}
        body = expand(raw[m.end():] if m else raw, T, f"{lang}/{slug}")
        if STYLE != "site":
            body = restyle_body(body, slug)
        strip = "".join(
            f'<a href="{c["slug"]}.html" title="{c["n"]}. {html.escape(c[lang][0])}" class="{"on" if c["slug"] == slug else ""}"></a>'
            for c in chapters)
        other = "ru" if lang == "en" else "en"
        olink = (f"ru/{slug}.html" if lang == "en" else f"../{slug}.html")
        langsw = f'<span class="lang">{"EN" if lang == "en" else f"<a href=\"{olink}\" hreflang=\"en\">EN</a>"} · {"RU" if lang == "ru" else f"<a href=\"{olink}\" hreflang=\"ru\">RU</a>"}</span>'
        prev_ = order[i - 1] if i > 0 else None
        next_ = order[i + 1] if i + 1 < len(order) else None
        pn = ""
        if prev_ or next_:
            pn = '<nav class="band pn-wrap" aria-label="pages"><div class="w pn">'
            pn += f'<a href="{prev_}.html"><span>{T["prev"]}</span>{html.escape(titles[prev_])}</a>' if prev_ else "<span></span>"
            pn += f'<a class="nx" href="{next_}.html"><span>{T["next"]}</span>{html.escape(titles[next_])}</a>' if next_ else ""
            pn += "</div></nav>"
        scripts = "".join(f'<script src="{pre}js/{s}"></script>' for s in meta.get("js", []))
        title = meta.get("title", titles[slug])
        banner = ("" if not PREVIEW else
                  f'<div class="pv">{T["previewNote"]} <a href="{pre}../{"ru/" if lang == "ru" else ""}{slug}.html">{T["previewLink"]}</a></div>\n')
        full_title = T["site"] if slug == "index" else f'{title} · {T["site"]}'
        doc = f"""<!DOCTYPE html>
<html lang="{lang}"{"" if STYLE == "site" else f' data-style="{STYLE}" data-page="{slug}"'}>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(full_title)}</title>
<meta name="description" content="{html.escape(meta.get('desc', ''))}">
<link rel="alternate" hreflang="{other}" href="{olink}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<link rel="stylesheet" href="{pre}site.css">
<link rel="icon" href="{ICON}">
</head>
<body>
{banner}<a class="skip" href="#main">{T["skip"]}</a>
<header class="top"><div class="w"><a class="brand" href="index.html">{T["site"]}</a><nav class="strip" aria-label="chapters">{strip}</nav><a href="exercises.html" class="lang">{T["exercises"]}</a><a href="glossary.html" class="lang">{T["glossary"]}</a><a href="instructors.html" class="lang">{T["instructors"]}</a>{langsw}</div></header>
{toc(body, T)}
<main id="main">
{body}
</main>
{pn}
<footer class="band ft"><div class="w"><p>{T["footer"]}</p><p>{T["license"]} <a href="{REPO}">{T["repo"]}</a>.</p>{more_courses(T, lang)}</div></footer>
<script>window.I18N={json.dumps({k: T[k] for k in T}, ensure_ascii=False)};window.CHAPTERS={json.dumps(chapters, ensure_ascii=False)};</script>
<script src="{pre}data.js"></script>
<script src="{pre}js/common.js"></script>
{scripts}
</body>
</html>
"""
        for rx in LEAKS:
            if rx.search(doc):
                fail(f"{lang}/{slug}: output contains a local name matching {rx.pattern}")
        (out / f"{slug}.html").write_text(doc)


def restyle_body(body, slug):
    """Another design brings its own page rules: the page's <style> is replaced by
    css/<style>/<page>.css, and spacing written into style attributes (margins) is dropped, since
    spacing is the design's business. Other inline declarations (a legend swatch's colour) stay."""
    own = SRC / "css" / STYLE / f"{slug}.css"
    if not own.exists():
        fail(f"css/{STYLE}/{slug}.css is missing")
        return body
    body = re.sub(r"<style>.*?</style>", lambda _: "<style>\n" + own.read_text() + "</style>", body, count=1, flags=re.S)
    def strip(m):
        decl = [d for d in m.group(1).split(";") if d.strip() and not re.match(r"\s*margin(-\w+)?\s*:", d)]
        return f' style="{";".join(decl)}"' if decl else ""
    return re.sub(r' style="([^"]*)"', strip, body)


def restyle_text():
    """A caption that names a colour or a shape of the print design is reworded for this design.
    css/<style>/<page>.text.json lists [source file, text, replacement]; a text that is no longer
    in the page refuses the build, so the list cannot fall silently out of date."""
    for table in sorted((SRC / "css" / STYLE).glob("*.text.json")):
      for src, old, new in json.loads(table.read_text()):
        part = pathlib.Path(src).parts
        out = OUT / "js" / part[1] if part[0] == "js" else OUT / ("ru" if part[1] == "ru" else "") / part[2]
        text = out.read_text()
        if text.count(old) != 1:
            fail(f"{table.name}: {src} has {text.count(old)} copies of {old[:50]!r}, not one")
            continue
        out.write_text(text.replace(old, new))


def main():
    chapters = json.loads((SRC / "chapters.json").read_text())
    if OUT.exists():
        for p in OUT.iterdir():
            if p.name not in (".nojekyll", "CNAME") and not (p.name == "preview" and not PREVIEW):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    OUT.mkdir(exist_ok=True)
    (OUT / ".nojekyll").write_text("")
    # another design is a stylesheet of its own: site.css is not part of it
    (OUT / "site.css").write_text((SRC / "css" / f"{STYLE}.css").read_text())
    shutil.copytree(SRC / "js", OUT / "js")
    (OUT / "data.js").write_text(data_js())
    for lang in LANGS:
        build_lang(lang, chapters)
    if STYLE != "site":
        restyle_text()
    en = {p.name for p in (SRC / "pages/en").glob("*.html")}
    ru = {p.name for p in (SRC / "pages/ru").glob("*.html")}
    if en != ru and not PARTIAL:
        fail(f"pages differ between languages: {sorted(en ^ ru)}")
    # the exercises page lists every Predict block; tools/gen_pred.py rewrites the list
    chk = subprocess.run([sys.executable, str(SRC / "tools" / "gen_pred.py"), str(SRC.parent), "--check"],
                         capture_output=True, text=True)
    if chk.returncode and not PARTIAL and (SRC / "js" / "exercises.js").exists():
        fail("js/exercises.js: the Predict list is out of date; run python3 site-src/tools/gen_pred.py .")
    if errors:
        print("build refused:\n  " + "\n  ".join(errors), file=sys.stderr)
        sys.exit(1)
    print(f"built {len(en)} pages x {len(LANGS)} languages into {OUT}/", flush=True)
    if not PREVIEW and not os.environ.get("OUT_DIR"):
        env = dict(os.environ, STYLE="site", PREVIEW="1", OUT_DIR=str(OUT / "preview"))
        sys.exit(subprocess.run([sys.executable, __file__], env=env).returncode)


if __name__ == "__main__":
    main()
