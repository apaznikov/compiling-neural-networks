#!/usr/bin/env python3
"""Generate the site into docs/ (English) and docs/ru/ (Russian).

Page sources are HTML fragments in site-src/pages/<lang>/<slug>.html whose first
line is a JSON comment with page metadata. The build expands these directives:

  <codefile src="programs/..." lang="cuda" lines="10-30">  code shown from the file that runs
  <pre data-lang="wgsl">...</pre>                          inline code, highlighted
  <runlog src="runs/<date>/<file>" lines="1-20">            a recorded run, copied verbatim

It refuses to build when a file a directive names is missing, when two languages
disagree on the set of pages, or when the output contains a local path.
Recorded tables from runs/ go to docs/data.js for the widgets. runs/ holds one folder per recording session, named
by its date (2026-12-12, 2026-12-20-nn); a later folder adds files beside the earlier ones (record_index).
"""
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import contents
import gates
import glosslink
from highlight import WRAP, highlight, wrap_lines

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "site-src"
# The site is built into a temporary folder beside its destination, checked there, and swapped in only when every
# check has passed: a refused build leaves the published folder exactly as it was.
FINAL = pathlib.Path(os.environ["OUT_DIR"]).resolve() if os.environ.get("OUT_DIR") else ROOT / "docs"
OUT = FINAL.with_name("." + FINAL.name + "-build")
REPO = "https://github.com/apaznikov/compiling-neural-networks"
LANGS = ["en", "ru"]
EXTRA = ["exercises", "glossary", "instructors"]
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
RECORDS = {}  # record file name -> the run folder that supplies it (record_index)
RERUNS = []   # (file name, run folder): a file a later folder holds again under the same name
PARTIAL = os.environ.get("PARTIAL") == "1"  # skip missing pages while chapters are being written


# The footer's line to the author's other courses and homepage. The same list is in every course's
# build.py (gpu-from-the-inside, compiling-neural-networks, memory-safety-in-hardware): a new course
# goes into all of them, with its name in i18n "courseNames". The homepage's Teaching section is the
# full list (HOME + teaching/).
HOME = "https://apaznikov.github.io/"
COURSES = [("gpu-from-the-inside", HOME + "gpu-from-the-inside/", "GPU from the inside"),
           ("compiling-neural-networks", HOME + "compiling-neural-networks/", "Compiling neural networks"),
           ("memory-safety-in-hardware", "https://edu.kisp-lab.org/memory-safety-in-hardware/",
            "Memory Safety with Hardware Capabilities")]
ME = "compiling-neural-networks"


def more_courses(T, lang):
    sub = "ru/" if lang == "ru" else ""
    names = T.get("courseNames", {})
    links = " · ".join(f'<a href="{url}{sub}">{names.get(slug, en)}</a>' for slug, url, en in COURSES if slug != ME)
    return '<p class="more">' + T["moreCourses"].format(links=links, all=HOME + "teaching/", home=HOME) + "</p>"


def fail(msg):
    errors.append(msg)


def pending(run):
    """A folder that holds only .md files (a pre-registration committed before its run) has no records yet: the
    build skips it, and nothing can reach it. Once it holds a record it is a run like the others and needs its
    checksum file."""
    return not any(f.is_file() and f.suffix != ".md" for f in run.iterdir())


def all_runs():
    return sorted(p for p in (ROOT / "runs").glob("*") if p.is_dir() and not pending(p))


def latest_run():
    runs = all_runs()
    return runs[-1] if runs else None


def record_index():
    """Every record file of every run folder, by file name: the OLDEST folder that holds a name supplies it. A later
    folder adds the files of new programs beside the earlier ones, so a page's existing numbers keep their source when
    a run is added (the 2026-12-20-nn run of chapters 17 and 18 adds files beside 2026-12-12). A name that a later
    folder holds again (toyc_parity.tsv, rerun with grad) is a rerun: it is reachable by its dated path,
    runs/<date>/<file> in a directive and REC["<stem>@<date>"] in data.js, and the build says which it found."""
    idx, again = {}, []
    for run in all_runs():
        for f in sorted(run.iterdir()):
            if not f.is_file() or f.name.endswith("SHA256SUMS") or f.suffix == ".md":
                continue
            if f.name in idx:
                again.append((f.name, run))
                print(f"note: runs/{run.name}/{f.name} is a rerun of runs/{idx[f.name].name}/{f.name}; "
                      f"runs/latest/{f.name} stays the earlier one", file=sys.stderr)
            else:
                idx[f.name] = run
    return idx, again


def run_date(name):
    """The date a run folder's name starts with (2026-12-20-nn -> 2026-12-20): what a recorded panel shows."""
    m = re.match(r"\d{4}-\d{2}-\d{2}", name)
    return m.group(0) if m else name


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
    """window.REC: one entry per .tsv record of record_index, with the run folder it came from (so a page can name the
    date of what it shows), and each rerun under "<stem>@<run folder>"."""
    rec = {}
    for name, run in sorted(RECORDS.items()):
        p = run / name
        if p.suffix == ".tsv":
            meta, tables = parse_tsv(p)
            rec[p.stem] = {"run": run.name, "date": run_date(run.name), "meta": meta, "tables": tables}
    for name, run in RERUNS:
        p = run / name
        if p.suffix == ".tsv":
            meta, tables = parse_tsv(p)
            rec[f"{p.stem}@{run.name}"] = {"run": run.name, "date": run_date(run.name), "meta": meta, "tables": tables}
    return "window.REC=" + json.dumps(rec, separators=(",", ":")) + ";\n"


def slice_lines(text, spec):
    if not spec:
        return text.rstrip("\n")
    lines = text.splitlines()
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        if not 1 <= int(a) <= int(b or a) <= len(lines):
            raise ValueError(f"lines {part} are outside the file's {len(lines)} lines")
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
        try:
            code = slice_lines(p.read_text(), a.get("lines"))
        except ValueError as e:
            fail(f"{page}: codefile {a['src']}: {e}")
            return ""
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
            # the folder that supplies this file (record_index); its date labels the listing
            run = RECORDS.get(src[len("runs/latest/"):])
            src = f"runs/{run.name}/" + src[len("runs/latest/"):] if run else src
        p = ROOT / src
        if not p.exists():
            fail(f"{page}: runlog {src} missing")
            return ""
        try:
            text = slice_lines(p.read_text(), a.get("lines"))
        except ValueError as e:
            fail(f"{page}: runlog {src}: {e}")
            return ""
        if a.get("strip"):
            # a log whose every line starts with the logger's prefix (time, process, source file): the prefix is cut, and
            # the panel says so; nothing else of the record changes
            rx = re.compile(html.unescape(a["strip"]))
            miss = [l for l in text.splitlines() if not rx.match(l)]
            if miss:
                fail(f"{page}: runlog {src}: strip matches no prefix in {len(miss)} line(s), first {miss[0][:60]!r}")
            text = "\n".join(rx.sub("", l, count=1) for l in text.splitlines())
        meta, _ = parse_tsv(p) if p.suffix == ".tsv" else ({}, {})
        dev = meta.get("device", a.get("device", ""))
        date = run_date(src.split("/")[1])
        lab = T["recordedOn"].format(html.escape(dev), date) if dev else date
        if a.get("strip"):
            lab += " · " + T.get("prefixCut", "log prefixes cut")
        return (f'<div class="run"><div class="rh"><span><span class="tag rec">{T["recorded"]}</span> {lab}</span>'
                f'<a href="{REPO}/blob/main/{src}">{T["rawRecord"]}: {html.escape(p.name)}</a></div>'
                f'<pre><code>{highlight(text, a["lang"]) if a.get("lang") else html.escape(text)}</code></pre></div>')

    body = re.sub(r"<codefile\b([^>]*)/?>(?:</codefile>)?", codefile, body)
    body = re.sub(r"<pre\b([^>]*data-lang=[^>]*)>(.*?)</pre>", inline, body, flags=re.S)
    body = re.sub(r"<runlog\b([^>]*)/?>(?:</runlog>)?", runlog, body)
    return body


# The learning objectives, one list per chapter in site-src/objectives.json, are the single source of two things: the
# table on the instructors' page (<!--objectives--> there) and the short "After this chapter you can" list each chapter
# shows under its lead paragraph. Each item is a fragment that completes "The student can" and "you can".
OBJECTIVES = {o["slug"]: o["items"] for o in json.loads((SRC / "objectives.json").read_text())}


def item_list(items, lang, numbered, T):
    last = len(items) - 1
    return "".join(f'<li>{f"<span class=\"on\">{T["objPrefix"]}{it["n"]}</span> " if numbered else ""}'
                   f'{it[lang]}{"." if i == last else ";"}</li>' for i, it in enumerate(items))


def objectives_rows(lang, chapters, T):
    return "\n".join(
        f'<tr><td data-l="{T["objChapter"]}"><a href="{c["slug"]}.html">{c["n"]}. {html.escape(c[lang][0])}</a></td>'
        f'<td data-l="{T["objCan"]}"><ol>{item_list(OBJECTIVES[c["slug"]], lang, True, T)}</ol></td></tr>'
        for c in chapters)


def chapter_goals(body, slug, lang, T, page):
    """Put the chapter's objectives under the lead paragraph of its hero, which is above every Predict of the page
    (chapters 1, 2 and 4 ask theirs inside the hero). The lead and the list share one wrapper that carries the class
    "lead", so the pages' grid rules for the lead (its row, its column, its margin) place both, and no rule that counts
    children (nth-child) sees one more. The heading has no id, so the "On this page" row leaves it out."""
    items = OBJECTIVES.get(slug)
    hero = re.search(r'<header class="band hero"[^>]*>', body)
    lead = re.compile(r'<p class="lead"[^>]*>.*?</p>', re.S).search(body, hero.end()) if hero else None
    if not items or not lead:
        fail(f"{page}: no objectives in objectives.json or no lead paragraph in the hero to put them under")
        return body
    block = (f'<div class="lead lead-g">{lead.group(0)}\n<div class="cg"><h2 class="cg-h">{T["goalsTitle"]}</h2>'
             f'<ul>{item_list(items, lang, False, T)}</ul></div></div>')
    pred = re.search(r'class="[^"]*\bpredict\b', body)
    if pred and pred.start() < lead.end():
        fail(f"{page}: a Predict comes before the chapter's goals")
    return body[:lead.start()] + block + body[lead.end():]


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
        if slug == "instructors":
            if body.count("<!--objectives-->") != 1:
                fail(f"{lang}/instructors: the objectives table needs one <!--objectives--> to fill")
            body = body.replace("<!--objectives-->", objectives_rows(lang, chapters, T))
        if slug in OBJECTIVES:
            body = chapter_goals(body, slug, lang, T, f"{lang}/{slug}")
        if STYLE != "site":
            body = restyle_body(body, slug)
        strip = "".join(
            f'<a href="{c["slug"]}.html" title="{c["n"]}. {html.escape(c[lang][0])}" class="{"on" if c["slug"] == slug else ""}"></a>'
            for c in chapters)
        other = "ru" if lang == "en" else "en"
        olink = (f"ru/{slug}.html" if lang == "en" else f"../{slug}.html")
        # the reader's language is marked current; the other one is a link that keeps the section (common.js)
        langsw = (f'<span class="lang">{"<span lang=\"en\" aria-current=\"true\">EN</span>" if lang == "en" else f"<a class=\"lsw\" href=\"{olink}\" hreflang=\"en\" lang=\"en\">EN</a>"}'
                  f'<span class="dot"> · </span>{"<span lang=\"ru\" aria-current=\"true\">RU</span>" if lang == "ru" else f"<a class=\"lsw\" href=\"{olink}\" hreflang=\"ru\" lang=\"ru\">RU</a>"}</span>')
        # the chapter menu: every chapter by number and title, then the pages outside the chapter list
        chapmenu = (f'<details class="chap"><summary><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg><span class="cl">{T["navChapters"]}</span></summary><nav class="chapnav" aria-label="{T["navChapters"]}"><ol>'
                    + "".join(f'<li><a href="{c["slug"]}.html"{" aria-current=\"page\"" if c["slug"] == slug else ""}><span class="n">{c["n"]}</span>{html.escape(c[lang][0])}</a></li>' for c in chapters)
                    + f'</ol><p><a href="index.html">{T["home"]}</a> · <a href="exercises.html">{T["exercises"]}</a> · <a href="glossary.html">{T["glossary"]}</a> · <a href="instructors.html">{T["instructors"]}</a></p></nav></details>')
        themebtn = f'<button class="theme-btn" type="button" aria-label="{T["themeToLight"]}" title="{T["theme"]}"></button>'
        prev_ = order[i - 1] if i > 0 else None
        next_ = order[i + 1] if i + 1 < len(order) else None
        pn = ""
        if prev_ or next_:
            pn = f'<nav class="band pn-wrap" aria-label="{T.get("navPages", "pages")}"><div class="w pn">'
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
<script>try{{var t=localStorage.getItem('cnn.theme');if(t==='light'||t==='dark')document.documentElement.setAttribute('data-theme',t)}}catch(e){{}}</script>
</head>
<body>
{banner}<a class="skip" href="#main">{T["skip"]}</a>
<header class="top"><div class="w"><a class="brand" href="index.html">{T["site"]}</a><nav class="strip" aria-label="{T.get("navChapters", "chapters")}">{strip}</nav>{chapmenu}<a href="exercises.html" class="lang">{T["exercises"]}</a><a href="glossary.html" class="lang">{T["glossary"]}</a><a href="instructors.html" class="lang">{T["instructors"]}</a>{themebtn}{langsw}</div></header>
{toc(body, T)}
<main id="main">
{body}
</main>
{pn}
<footer class="band ft"><div class="w"><p>{T["footer"]}</p><p>{T["license"]} <a href="{REPO}">{T["repo"]}</a>.</p><p class="fnav"><a href="exercises.html">{T["exercises"]}</a> · <a href="glossary.html">{T["glossary"]}</a> · <a href="instructors.html">{T["instructors"]}</a></p>{more_courses(T, lang)}</div></footer>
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


def swap():
    """Replace FINAL with the checked build; a CNAME file carries over."""
    keep = ["CNAME"]
    for name in keep:
        if (FINAL / name).exists() and not (OUT / name).exists():
            shutil.move(str(FINAL / name), str(OUT / name))
    old = FINAL.with_name("." + FINAL.name + "-old")
    if old.exists():
        shutil.rmtree(old)
    if FINAL.exists():
        FINAL.rename(old)
    OUT.rename(FINAL)
    if old.exists():
        shutil.rmtree(old)


def main():
    chapters = json.loads((SRC / "chapters.json").read_text())
    for p in sorted((ROOT / "runs").glob("*")):
        if p.is_dir() and pending(p):
            print(f"note: runs/{p.name} holds only {', '.join(f.name for f in sorted(p.iterdir())) or 'nothing'}; "
                  "skipped until it holds records", file=sys.stderr)
    global RECORDS, RERUNS
    RECORDS, RERUNS = record_index()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / ".nojekyll").write_text("")
    # another design is a stylesheet of its own: site.css is not part of it
    (OUT / "site.css").write_text((SRC / "css" / f"{STYLE}.css").read_text())
    shutil.copytree(SRC / "js", OUT / "js")
    (OUT / "data.js").write_text(data_js())
    for lang in LANGS:
        build_lang(lang, chapters)
    if STYLE != "site":
        restyle_text()
    # glossary links at the first use of each term in chapters 4 and later (glosslink.py); GLOSS_REPORT=<file> lists them
    links, gerrs = glosslink.apply(OUT, chapters, SRC / "glossary-links.json")
    errors.extend(gerrs)
    if os.environ.get("GLOSS_REPORT"):
        pathlib.Path(os.environ["GLOSS_REPORT"]).write_text(json.dumps(links, ensure_ascii=False, indent=1))
    # Russian typography after the rewording tables (they match the plain text)
    for f in (OUT / "ru").glob("*.html"):
        f.write_text(gates.ru_typography(f.read_text()))
    en = {p.name for p in (SRC / "pages/en").glob("*.html")}
    ru = {p.name for p in (SRC / "pages/ru").glob("*.html")}
    if en != ru and not PARTIAL:
        fail(f"pages differ between languages: {sorted(en ^ ru)}")
    # the exercises page lists every Predict block; tools/gen_pred.py rewrites the list
    chk = subprocess.run([sys.executable, str(SRC / "tools" / "gen_pred.py"), str(SRC.parent), "--check"],
                         capture_output=True, text=True)
    if chk.returncode and not PARTIAL and (SRC / "js" / "exercises.js").exists():
        fail("js/exercises.js: the Predict list is out of date; run python3 site-src/tools/gen_pred.py .")
    for w in chk.stderr.splitlines():  # gen_pred's warnings (ids or answers that differ between languages) refuse too
        if w.startswith("warning") and not PARTIAL:
            fail("gen_pred: " + w)
    if not PREVIEW:
        # The toy compiler's NEWEST parity record must show agreement on every comparison, and, since toyc has grad,
        # a grad_check table whose every row is ok (gradients against central differences, which the twin
        # comparison cannot replace: a rule wrong in both twins at once agrees with itself). Any exit status of
        # parity.py other than 0 refuses, so a checker that fails to start cannot read as a pass.
        pars = [r / "toyc_parity.tsv" for r in all_runs() if (r / "toyc_parity.tsv").exists()]
        par = pars[-1] if pars else None
        if par is None:
            fail("runs/: no toyc_parity.tsv in any run folder")
        else:
            r = subprocess.run([sys.executable, str(ROOT / "programs" / "toyc" / "parity.py"), "--check-tsv", str(par)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                fail(f"{par.relative_to(ROOT)}: parity.py --check-tsv exited {r.returncode}: "
                     f"{(r.stdout + r.stderr).strip()[-300:]}")
            gc = parse_tsv(par)[1].get("grad_check") or []
            if not gc:
                fail(f"{par.relative_to(ROOT)}: no grad_check rows; the newest parity record must check toyc's grad")
            bad = [f'{x.get("example")}/{x.get("gradient")}' for x in gc if x.get("status") != "ok"]
            if bad:
                fail(f"{par.relative_to(ROOT)}: grad_check rows not ok: {', '.join(bad[:5])}")
    if not PREVIEW:
        contents.apply(OUT, chapters)  # minutes under each chapter's title and the contents table on the front page
    contents.fill_counts(OUT, chapters)  # the instructors' page's counts of chapters, recorded chapters, exercises, labs
    # checks over everything the build wrote (after restyle_text): leaks in every file, links and anchors,
    # scripts, Predict ids and answers in both languages, and the published run's checksums and exit statuses
    errors.extend(gates.check_site(OUT, LEAKS, gates.js_string_ids(SRC / "js")))
    if not PREVIEW:
        runs = all_runs()
        if not runs:
            errors.append("no run under runs/")
        for run in runs:  # every folder, not only the newest: each one supplies records
            errors.extend(gates.check_records(run))
    # chapter 18 holds places for the supplementary run (runs/2026-12-20-nn-b, records gpu_kt_*): once those records are
    # in the build, a page that still has a "pending" paragraph or a TODO naming that run is out of date
    if any(n.startswith("gpu_kt_") for n in RECORDS):
        for f in sorted(OUT.rglob("*.html")):
            t = f.read_text()
            if 'class="pending"' in t or "TODO(runs/2026-12-20-nn-b)" in t:
                fail(f"{f.relative_to(OUT)}: the gpu_kt_ records are in the build, and the page still holds a pending note or a TODO for them")
    if not _local.exists() and not PREVIEW:
        print("note: no .leak-patterns file; only the generic leak patterns ran", file=sys.stderr)
    if errors:
        print("build refused:\n  " + "\n  ".join(errors), file=sys.stderr)
        shutil.rmtree(OUT, ignore_errors=True)
        sys.exit(1)
    if not PREVIEW and not os.environ.get("OUT_DIR"):
        # the print design builds (and is checked) inside the temporary folder, before anything is swapped in
        env = dict(os.environ, STYLE="site", PREVIEW="1", OUT_DIR=str(OUT / "preview"))
        rc = subprocess.run([sys.executable, __file__], env=env).returncode
        if rc:
            print("build refused: the preview design did not build", file=sys.stderr)
            shutil.rmtree(OUT, ignore_errors=True)
            sys.exit(rc)
    swap()
    print(f"built {len(en)} pages x {len(LANGS)} languages into {FINAL}/", flush=True)


if __name__ == "__main__":
    main()
