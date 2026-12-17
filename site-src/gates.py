"""Checks over the BUILT site, run by build.py on the temporary output folder before it is swapped in.

Each check reads what the build wrote (every file, not only the pages), so a check here sees what a reader's
browser is sent. build.py refuses the build when any of them reports a problem. `python3 site-src/gates.py
--selftest` plants one defect of each kind in a copy of a tiny site and expects every check to fire.

The same file is used by the course's sister courses; keep it free of course-specific names.
"""
import hashlib
import html
import pathlib
import re
import shutil
import sys
import tempfile
from html.parser import HTMLParser

# Russian typography: a number keeps its unit, and a dash stays at the end of the line it belongs to.
RU_UNITS = (r"(?:мкс|мс|нс|с|Б|байт[а-я]*|КБ|МБ|ГБ|ТБ|КиБ|МиБ|ГиБ|ГБ/с|ТБ/с|МБ/с|ГГц|МГц|тактов|такта|такт|"
            r"ТФЛОП/с|ГФЛОП/с|ПФЛОП/с|ТФЛОП|ГФЛОП|ФЛОП|%|элемент[а-я]*|поток[а-я]*|варп[а-я]*|блок[а-я]*|ядр[а-я]*|"
            r"раз[а]?|строк[а-я]*|бит[а-я]*|SM|K|M)")
_RU_NUM_UNIT = re.compile(r"(\d) (?=" + RU_UNITS + r"(?![\w/]))")
_RU_DASH = re.compile(r" (—)")
_SKIP = re.compile(r"(<(pre|code|script|style|textarea|svg)\b.*?</\2>)", re.S | re.I)


def ru_typography(doc):
    """Non-breaking spaces between a number and its unit and before an em dash, outside code, scripts and SVG."""
    out = []
    for i, part in enumerate(_SKIP.split(doc)):
        if i % 3 == 0:  # plain markup between skipped blocks
            pieces = re.split(r"(<[^>]+>)", part)
            pieces = [p if p.startswith("<") else _RU_DASH.sub("\u00a0\\1", _RU_NUM_UNIT.sub("\\1\u00a0", p)) for p in pieces]
            out.append("".join(pieces))
        elif i % 3 == 1:
            out.append(part)
    return "".join(out)


class _Ids(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids, self.hrefs, self.scripts, self.predicts, self.gates = [], [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])
        if tag == "a" and a.get("href"):
            self.hrefs.append(a["href"])
        if tag == "script" and a.get("src"):
            self.scripts.append(a["src"])
        cls = (a.get("class") or "").split()
        if "predict" in cls:
            self.predicts.append((a.get("id"), a.get("data-right")))
        if a.get("data-gate"):
            self.gates.append(a["data-gate"])


def _parse(p):
    x = _Ids()
    x.feed(p.read_text(errors="replace"))
    return x


def check_site(out, leaks, js_ids=()):
    """Problems in the built folder `out` (pages, scripts, styles, data). `leaks`: compiled regexes."""
    errs = []
    files = [p for p in out.rglob("*") if p.is_file()]
    for p in files:
        if p.suffix in (".html", ".js", ".css", ".json", ".txt", ".svg"):
            text = p.read_text(errors="replace")
            for rx in leaks:
                if rx.search(text):
                    errs.append(f"{p.relative_to(out)}: contains a local name matching {rx.pattern}")
    pages = {p: _parse(p) for p in files if p.suffix == ".html"}
    known_js = set(js_ids)
    for p, x in pages.items():
        rel = p.relative_to(out)
        dup = {i for i in x.ids if x.ids.count(i) > 1}
        if dup:
            errs.append(f"{rel}: duplicate id(s) {sorted(dup)}")
        for s in x.scripts:
            if not re.match(r"[a-z]+:", s) and not (p.parent / s).resolve().exists():
                errs.append(f"{rel}: script {s} does not exist")
        for h in x.hrefs:
            if re.match(r"(?:[a-z]+:|//)", h):
                continue
            path, _, frag = h.partition("#")
            target = (p.parent / path).resolve() if path else p
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                errs.append(f"{rel}: link {h} points to a missing file")
                continue
            if frag and target.suffix == ".html":
                tx = pages.get(target) or _parse(target)
                if frag not in tx.ids and frag not in known_js:
                    errs.append(f"{rel}: link {h} points to a missing anchor")
        ids = set(x.ids)
        for g in x.gates:
            if g not in ids:
                errs.append(f"{rel}: data-gate names {g}, which is not on the page")
    # Predict ids: unique across the site in each language, and the same answer in every language
    by_lang = {}
    for p, x in pages.items():
        lang = "ru" if "ru" in p.relative_to(out).parts[:1] else "en"
        for pid, right in x.predicts:
            if not pid:
                errs.append(f"{p.relative_to(out)}: a Predict block has no id")
                continue
            if pid in by_lang.setdefault(lang, {}):
                errs.append(f"{p.relative_to(out)}: Predict id {pid} is also used on {by_lang[lang][pid][0]}")
            by_lang[lang][pid] = (p.relative_to(out), right)
    if "en" in by_lang and "ru" in by_lang:
        for pid, (_, right) in by_lang["en"].items():
            other = by_lang["ru"].get(pid)
            if other is None:
                errs.append(f"Predict {pid} has no Russian twin")
            elif other[1] != right:
                errs.append(f"Predict {pid}: the answer is {right} in English and {other[1]} in Russian")
    return errs


def check_records(run):
    """The published run: every file listed in its checksum files matches, and every program exited 0."""
    errs = []
    if run is None:
        return ["no run under runs/"]
    sums = sorted(run.glob("*SHA256SUMS"))
    if not sums:
        errs.append(f"{run.name}: no SHA256SUMS file")
    for s in sums:
        for line in s.read_text().splitlines():
            if not line.strip():
                continue
            h, name = line.split(None, 1)
            f = run / name.lstrip("*").strip()
            if not f.exists():
                errs.append(f"{run.name}/{s.name}: {name.strip()} is listed but missing")
            elif hashlib.sha256(f.read_bytes()).hexdigest() != h:
                errs.append(f"{run.name}/{name.strip()}: checksum differs from {s.name}")
    for e in sorted(run.glob("*.err")):
        m = re.findall(r"exit[ =:](\d+)", e.read_text(errors="replace"))
        if m and m[-1] != "0":
            errs.append(f"{run.name}/{e.name}: the program exited {m[-1]}")
    return errs


def js_string_ids(js_dir):
    """Ids that scripts create (id="x" or .id = 'x' in their source), so links to them are not reported."""
    ids = set()
    for f in pathlib.Path(js_dir).glob("*.js"):
        t = f.read_text(errors="replace")
        ids |= set(re.findall(r"""\bid=\\?["']([\w-]+)\\?["']""", t))
        ids |= set(re.findall(r"""\.id\s*=\s*["']([\w-]+)["']""", t))
    return ids


def selftest():
    leak = [re.compile(r"/home/\w+")]
    good = ('<html><body><a href="b.html#x">b</a><a href="#y">y</a><span id="y"></span>'
            '<div class="co predict" id="p-1" data-right="a"></div><div data-gate="p-1"></div>'
            '<script src="js/a.js"></script></body></html>')
    plants = {
        "leak": ("a.html", good.replace("</body>", "/home/alice</body>")),
        "leak in js": ("js/a.js", "// /home/alice"),
        "missing file": ("a.html", good.replace("b.html#x", "nope.html")),
        "missing anchor": ("a.html", good.replace("b.html#x", "b.html#zz")),
        "missing script": ("a.html", good.replace("js/a.js", "js/none.js")),
        "duplicate id": ("a.html", good.replace('<span id="y">', '<span id="y"></span><i id="y">')),
        "duplicate predict": ("b.html", '<p id="x"></p><div class="predict" id="p-1" data-right="a"></div>'),
        "gate to nothing": ("a.html", good.replace('data-gate="p-1"', 'data-gate="p-9"')),
        "answer differs": ("ru/a.html", good.replace('data-right="a"', 'data-right="b"').replace("b.html", "../b.html").replace("js/a.js", "../js/a.js")),
    }
    ok = True
    with tempfile.TemporaryDirectory() as d:
        base = pathlib.Path(d) / "site"

        def fresh():
            if base.exists():
                shutil.rmtree(base)
            (base / "js").mkdir(parents=True)
            (base / "ru").mkdir()
            (base / "a.html").write_text(good)
            (base / "b.html").write_text('<p id="x"></p>')
            (base / "js/a.js").write_text("")
            (base / "ru/a.html").write_text(good.replace("b.html", "../b.html").replace("js/a.js", "../js/a.js"))
        fresh()
        clean = check_site(base, leak)
        if clean:
            print("selftest: the clean site reports", clean)
            ok = False
        for name, (f, text) in plants.items():
            fresh()
            (base / f).write_text(text)
            if not check_site(base, leak):
                print(f"selftest: planted '{name}' was not reported")
                ok = False
        run = pathlib.Path(d) / "run"
        run.mkdir()
        (run / "a.tsv").write_text("x\n")
        (run / "SHA256SUMS").write_text(hashlib.sha256(b"x\n").hexdigest() + "  a.tsv\n")
        (run / "a.err").write_text("exit 0\n")
        if check_records(run):
            print("selftest: clean records report", check_records(run))
            ok = False
        (run / "a.tsv").write_text("y\n")
        (run / "b.err").write_text("exit 139\n")
        if len(check_records(run)) != 2:
            print("selftest: planted record defects not both reported:", check_records(run))
            ok = False
    t = ru_typography('<p>16 байт — это <code>4 МБ — x</code> и 616 ГБ/с</p>')
    if t != '<p>16\u00a0байт\u00a0— это <code>4 МБ — x</code> и 616\u00a0ГБ/с</p>':
        print("selftest: ru_typography gave", repr(t))
        ok = False
    print("gates selftest:", "ok" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if (len(sys.argv) > 1 and sys.argv[1] == "--selftest" and selftest()) else 1)
