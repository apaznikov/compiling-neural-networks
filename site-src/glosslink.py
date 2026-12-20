"""Glossary links at first use, in chapters 4 and later of the built site (chapters 1-3 carry links placed by hand).

build.py calls apply() on the temporary output folder after the rewording tables and before the Russian typography.
site-src/glossary-links.json gives, for each glossary entry, a regular expression per language for the words that
name it; in a chapter the first match of each entry becomes a link to glossary.html#<entry>. A match counts only in
running prose: text inside a <p> or <li>, and not inside code, a link, a heading, a label, a button, a caption that
a script fills (any element with an id), a gated or computed element (data-gate, data-v), the chapter's goals list,
or a Predict block with its question (.hq, .predict), or a title (<i>, <cite>). An entry whose definition would answer a Predict is listed
under "after" with that Predict's id, and is linked only below it. An entry that a page uses in another sense than
the glossary's is listed under "not" for that page and language ("ru/gpu"), and is not linked there.
To keep a chapter readable the links are thinned. An entry under "names" (a compiler, library or project, such as
MLIR or Triton) and an entry under "common" (a word every chapter uses, such as kernel or tensor) are not linked in
these chapters. An entry is not linked in the chapter that defines it: the one "home" names for it, or else the
lowest-numbered chapter its glossary entry names under "See:" (the lists are sorted by chapter, and a term is often
defined in a later chapter than one that only uses it, so "home" records those). At most "max" entries are linked per chapter, the first ones in reading order of the English page.
The Russian page links the same entries where its text has a match, so the two sets stay alike; a term the Russian
text does not use (no match) is the only difference. A borrowed technical term (FMA, stride, tiling) is therefore
linked at its first use in every chapter but the one that defines it.
An "after" rule that no chapter can ever use (its entry excluded on that page by another rule) refuses the build, so
that the guard it stands for is never silently off.
apply() returns the links it made, so that build.py can write them to a report for review.
"""
import json
import re

SKIP_TAGS = {"a", "code", "pre", "script", "style", "svg", "button", "label", "select", "textarea", "option", "output",
             "h1", "h2", "h3", "h4", "h5", "h6", "summary", "figcaption", "kbd", "nav", "footer", "math",
             "i", "cite", "q"}  # i: titles of papers and documents
SKIP_CLASSES = {"predict", "hq", "cg", "ans", "kv", "tag", "toc", "codebox", "run", "opts", "lbl"}
VOID = {"br", "img", "input", "meta", "link", "hr", "wbr", "source", "col", "area", "base", "embed", "track", "param"}
# elements whose id says nothing about their text: the page's frame
FRAME = {"html", "body", "main", "header", "section", "article"}
MARKUP_RE = re.compile(r"(<script\b.*?</script>|<style\b.*?</style>|<!--.*?-->|<[^>]+>)", re.S | re.I)


def _attrs(tag):
    return dict(re.findall(r'([\w-]+)="([^"]*)"', tag))


def _compile(pattern):
    # a pattern that starts with a lower-case letter also matches its capitalised form at the start of a sentence
    alts = []
    for alt in pattern.split("|"):
        if alt[:1].isalpha() and alt[:1].islower():
            alt = f"[{alt[0]}{alt[0].upper()}]" + alt[1:]
        alts.append(alt)
    return re.compile(r"(?<![\w/-])(?:" + "|".join(alts) + r")(?![\w-])")


def link_page(doc, slug, lang, cfg, home=None, only=None):
    terms = {g: _compile(p[lang]) for g, p in cfg["terms"].items()
             if p.get(lang) and not excluded(cfg, g, slug, lang, home)
             and (only is None or g in only)}
    cap = cfg.get("max", 10 ** 6)
    for g in cfg.get("not", {}).get(f"{lang}/{slug}", []):
        terms.pop(g, None)
    after = cfg.get("after", {}).get(slug, {})
    start, end = doc.find("<main"), doc.rfind("</main>")
    head, body, tail = doc[:start], doc[start:end], doc[end:]
    for g in re.findall(r'href="glossary\.html#(g-[\w-]+)"', body):  # entries the page already links by hand
        terms.pop(g, None)
    out, made, stack, passed = [], [], [], set()
    above = lambda: [p for p in PREDICTS.findall(body) if p not in passed]
    for tok in MARKUP_RE.split(body):
        if not tok:
            continue
        if tok.startswith("<"):
            out.append(tok)
            m = re.match(r"<(/?)([a-zA-Z][\w-]*)", tok)
            if not m or tok.startswith("<!--"):
                continue
            name = m.group(2).lower()
            if m.group(1):  # an end tag closes the innermost open element of its name
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i][0] == name:
                        for n, a in stack[i:]:
                            if "predict" in a.get("class", "").split() and a.get("id"):
                                passed.add(a["id"])
                        del stack[i:]
                        break
            elif name not in VOID and not tok.endswith("/>") and name not in ("script", "style"):
                stack.append((name, _attrs(tok)))
            continue
        ok = any(n in ("p", "li") for n, _ in stack) and not any(
            n in SKIP_TAGS or SKIP_CLASSES & set(a.get("class", "").split()) or "data-gate" in a or "data-v" in a
            or (a.get("id") and n not in FRAME) for n, a in stack)
        while ok and terms and len(made) < cap:
            best = None
            for g, rx in terms.items():
                if g in after and after[g] not in passed:
                    continue
                m = rx.search(tok)
                if m and (best is None or (m.start(), -len(m.group(0))) < (best[1].start(), -len(best[1].group(0)))):
                    best = (g, m)
            if best is None:
                break
            g, m = best
            out.append(tok[:m.start()] + f'<a href="glossary.html#{g}">{m.group(0)}</a>')
            made.append({"lang": lang, "slug": slug, "entry": g, "text": m.group(0),
                         "context": re.sub(r"\s+", " ", tok[max(0, m.start() - 60):m.end() + 40]),
                         "above": above()})
            del terms[g]
            tok = tok[m.end():]
        out.append(tok)
    return head + "".join(out) + tail, made


PREDICTS = re.compile(r'<div class="[^"]*\bpredict\b[^"]*" id="([\w-]+)"')


def excluded(cfg, g, slug, lang, home):
    return (g in cfg.get("names", []) or g in cfg.get("common", []) or (home or {}).get(g) == slug
            or g in cfg.get("not", {}).get(f"{lang}/{slug}", []))


def see_chapters(glossary_page, chapters):
    """{entry: the chapter that introduces it}: the lowest-numbered chapter its "See:" line links to, read from the
    built English glossary."""
    num = {c["slug"]: c["n"] for c in chapters}
    home = {}
    if glossary_page.exists():
        for m in re.finditer(r'<div class="ge" id="(g-[\w-]+)">.*?</dd></div>', glossary_page.read_text(), re.S):
            see = re.search(r'class="gc">(.*?)</p>', m.group(0), re.S)
            slugs = [x for x in re.findall(r'href="([\w-]+)\.html', see.group(1)) if x in num] if see else []
            if slugs:
                home[m.group(1)] = min(slugs, key=num.get)
    return home


def apply(out, chapters, cfg_path):
    """Link every chapter from "from" on; returns (links made, problems that refuse the build)."""
    cfg = json.loads(cfg_path.read_text())
    home = {**see_chapters(out / "glossary.html", chapters), **cfg.get("home", {})}
    made, errs = [], []
    for slug, rules in cfg.get("after", {}).items():
        for g, pid in rules.items():
            if g not in cfg["terms"] or all(excluded(cfg, g, slug, lang, home) for lang in ("en", "ru")):
                errs.append(f"glossary-links.json: the after rule for {g} on {slug} ({pid}) can never apply")
    for c in chapters:
        if c["n"] < cfg.get("from", 4):
            continue
        chosen = None
        for lang, d in (("en", out), ("ru", out / "ru")):
            p = d / f'{c["slug"]}.html'
            if p.exists():
                doc, m = link_page(p.read_text(), c["slug"], lang, cfg, home, chosen)
                p.write_text(doc)
                made += m
                if lang == "en":
                    chosen = {x["entry"] for x in m}  # the Russian page links the entries the English one does
    return made, errs
