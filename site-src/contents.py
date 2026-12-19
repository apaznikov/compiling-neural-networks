"""Minutes per chapter, computed from the built English page, and the contents table of the front page.

Basis (stated on the front page): the English prose of the page at 200 words a minute, plus 1.5 minutes for each
Predict, 3 for each Think it through, 2 for each interactive panel and 0.5 for each listing or recorded log; rounded up to 5.
Folded text (<details>), code and the chapter's goals list are not counted as reading. The Russian pages show the English figure.
A front page that lists the chapters itself (<!--minutes-->) also gets the number of exercises per level (window.EXLV, from
the data-lv of each problem on exercises.html), so that it can state the exercises' total in the minutes it gives per level.
build.py calls apply() on the temporary output folder after both languages are built and before the gates.
"""
import html
import json
import math
import re

SKIP = re.compile(r"<(pre|code|script|style|svg|nav|footer|details|button|select|textarea)\b.*?</\1>", re.S | re.I)
GOALS = re.compile(r'<div class="cg">.*?</div>', re.S)
LABEL = {"en": ("About {0} min", "Chapter", "What it covers", "Minutes", "Total", "{0} h {1} min"),
         "ru": ("Около {0} мин", "Глава", "О чём", "Минут", "Всего", "{0} ч {1} мин")}


def minutes(page):
    body = page[page.find("<main"):page.rfind("</main>")] if "<main" in page else page
    body = GOALS.sub(" ", body)  # the goals under the lead repeat the instructors' objectives; not counted as reading
    words = len(re.findall(r"[A-Za-z0-9][\w'’.-]*", html.unescape(re.sub(r"<[^>]+>", " ", SKIP.sub(" ", body)))))
    n_pred = len(re.findall(r'class="[^"]*\bpredict\b', body))
    n_think = len(re.findall(r'class="[^"]*\bthink\b', body))
    n_panel = len(re.findall(r'class="[^"]*\bpanel\b', body))
    n_list = body.count('class="codebox') + body.count('class="run"')
    m = words / 200 + 1.5 * n_pred + 3 * n_think + 2 * n_panel + 0.5 * n_list
    return max(5, int(math.ceil(m / 5.0)) * 5)


def levels(out):
    """{level: number of problems} on exercises.html (elements of class "xp" with data-lv); {} when there is no such page."""
    p = out / "exercises.html"
    found = re.findall(r'<div class="xp"[^>]*\bdata-lv="(\d)"', p.read_text()) if p.exists() else []
    return {lv: found.count(lv) for lv in sorted(set(found))}


def apply(out, chapters):
    """Write 'About N min' at the start of each chapter's 'On this page' strip (both languages) and the contents table into the index pages."""
    mins = {}
    for c in chapters:
        p = out / f'{c["slug"]}.html'
        if p.exists():
            mins[c["slug"]] = minutes(p.read_text())
    for lang in ("en", "ru"):
        lab = LABEL[lang]
        d = out if lang == "en" else out / "ru"
        for slug, m in mins.items():
            p = d / f"{slug}.html"
            if not p.exists():
                continue
            s = p.read_text()
            # first item of the "On this page" strip, so no page layout gains a child it does not expect
            nav = re.search(r'<nav class="toc"[^>]*><div class="w">', s)
            if nav and 'class="mins"' not in s:
                s = s[:nav.end()] + f'<span class="mins">{lab[0].format(m)}</span>' + s[nav.end():]
                p.write_text(s)
        idx = d / "index.html"
        if idx.exists() and "<!--contents-->" in idx.read_text():
            rows = "".join(
                f'<tr><td>{c["n"]}</td><td><a href="{c["slug"]}.html">{html.escape(c[lang][0])}</a>'
                + (f'<br><span class="sub">{html.escape(c[lang][1])}</span>' if len(c[lang]) > 1 and c[lang][1] else "")
                + f'</td><td>{mins.get(c["slug"], "")}</td></tr>'
                for c in chapters)
            total = sum(mins.values())
            tot = lab[5].format(total // 60, total % 60)
            table = (f'<table class="contents"><thead><tr><th>{lab[1]}</th><th>{lab[2]}</th><th>{lab[3]}</th></tr></thead>'
                     f'<tbody>{rows}</tbody><tfoot><tr><td></td><td>{lab[4]}</td><td>{tot}</td></tr></tfoot></table>')
            idx.write_text(idx.read_text().replace("<!--contents-->", table))
        if idx.exists() and "<!--minutes-->" in idx.read_text():  # a page script that lists the chapters itself
            idx.write_text(idx.read_text().replace("<!--minutes-->", "<script>window.MINS=" + json.dumps(mins)
                                                   + ";window.EXLV=" + json.dumps(levels(out)) + "</script>"))
    return mins
