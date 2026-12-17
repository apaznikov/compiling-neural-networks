#!/usr/bin/env python3
"""smoke.py: drive the BUILT site in headless Chromium the way a reader would, and fail on what breaks.

  python3 site-src/tools/smoke.py [docs]            # every page, EN and RU: load, click every control
  python3 site-src/tools/smoke.py docs --live       # also run every live bench on a software WebGPU adapter
  python3 site-src/tools/smoke.py docs --page backend --live
  python3 site-src/tools/smoke.py --selftest        # a planted page error and a planted leak must both fail

Per page it records: console errors and uncaught exceptions; a crash message in a status line ("The run
stopped", "Запуск прервался"); horizontal scroll at 320 px; a gated answer ([data-gate]) visible before its
Predict is answered; a Predict explanation visible before a choice. Needs Playwright with Chromium (set
PLAYWRIGHT_PYTHON to an interpreter that has it, if this one does not). Exit 1 on any finding.
The live benches run on SwiftShader, a CPU: they prove the code path works, never the numbers.
"""
import argparse
import functools
import http.server
import pathlib
import socketserver
import sys
import tempfile
import threading

CRASH = ("The run stopped", "The measurement stopped", "Запуск прервался", "Замер прервался", "Прогон прервался",
         "Cannot read properties", "because of an error", "из-за ошибки", "stopped with an error", "прервался с ошибкой")
FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader",
         "--use-webgpu-adapter=swiftshader"]


def serve(root):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    srv = socketserver.TCPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


PROBE = r"""() => {
  const vis = el => { if (!el.isConnected) return false; const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const out = [];
  document.querySelectorAll('[data-gate]').forEach(el => {
    let a = null; try { a = localStorage.getItem('gft.pred.' + el.dataset.gate) || localStorage.getItem('cnn.pred.' + el.dataset.gate); } catch (e) {}
    if (!a && vis(el) && !el._opened) out.push('gated answer visible before ' + el.dataset.gate);
  });
  document.querySelectorAll('.predict .ans').forEach(el => {
    const box = el.closest('.predict'), picked = box.querySelector('.opts .btn.on');
    if (!picked && vis(el)) out.push('Predict ' + box.id + ': explanation visible before a choice');
  });
  return out;
}"""

CLICK = r"""async (live) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const vis = el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden'; };
  const isRun = b => /run|measure|запуст|замер|start|скомпил/i.test(b.textContent) && b.closest('[id*="live" i], .live, section[id*="live"]');
  let n = 0;
  for (const el of [...document.querySelectorAll('input[type=range]')]) {
    for (const v of [el.max, el.min, el.value]) { el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true})); }
  }
  for (const el of [...document.querySelectorAll('select')]) {
    for (const o of [...el.options]) { el.value = o.value; el.dispatchEvent(new Event('change', {bubbles: true})); }
  }
  const seen = new Set();
  for (let pass = 0; pass < 2; pass++) {
    for (const b of [...document.querySelectorAll('button, [role=button], .opts .btn')]) {
      if (seen.has(b) || b.disabled || !vis(b)) continue;
      if (/forget|забыть|сброс/i.test(b.textContent)) continue;
      if (!live && isRun(b)) continue;
      seen.add(b); try { b.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true})); } catch (e) {} n++;
      if (isRun(b)) { for (let i = 0; i < 600 && b.disabled; i++) await sleep(500); }
      else await sleep(15);
    }
  }
  return n;
}"""


def run(docs, pages=None, live=False, py_check=True):
    from playwright.sync_api import sync_playwright
    srv, base = serve(docs)
    findings = []
    names = sorted(p.stem for p in docs.glob("*.html"))
    if pages:
        names = [n for n in names if n in pages]
    with sync_playwright() as pw:
        br = pw.chromium.launch(args=FLAGS if live else [])
        for lang in ("en", "ru"):
            for name in names:
                url = base + ("ru/" if lang == "ru" else "") + name + ".html"
                for width in (320, 1366):
                    pg = br.new_page(viewport={"width": width, "height": 900})
                    errs = []
                    pg.on("console", lambda m: m.type == "error" and "adapter" not in m.text.lower()
                          and "favicon" not in m.text and errs.append("console: " + m.text[:200]))
                    pg.on("pageerror", lambda e: errs.append("exception: " + str(e)[:200]))
                    pg.goto(url, wait_until="load")
                    pg.wait_for_timeout(300)
                    errs += pg.evaluate(PROBE)
                    sw = pg.evaluate("document.documentElement.scrollWidth")
                    if sw > width + 1:
                        errs.append(f"horizontal scroll at {width} px ({sw} px wide)")
                    if width == 1366:
                        try:
                            pg.evaluate(CLICK, live)
                        except Exception as e:
                            errs.append("clicking failed: " + str(e).splitlines()[0][:200])
                        pg.wait_for_timeout(300)
                        body = pg.inner_text("body")
                        errs += [f"status shows '{c}'" for c in CRASH if c in body]
                    pg.close()
                    findings += [f"{lang}/{name} @{width}: {e}" for e in dict.fromkeys(errs)]
        br.close()
    srv.shutdown()
    return findings


def selftest():
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        (root / "ru").mkdir()
        ok_page = '<html><body><p>ok</p></body></html>'
        bad = '<html><body><button onclick="undefined.x">b</button><script>throw new Error("planted")</script></body></html>'
        wide = '<html><body><div style="width:900px">w</div></body></html>'
        for f, t in (("a.html", ok_page), ("ru/a.html", ok_page), ("b.html", bad), ("ru/b.html", ok_page),
                     ("c.html", wide), ("ru/c.html", ok_page)):
            (root / f).write_text(t)
        got = run(root)
        want = ["en/b @320: exception", "en/b @1366: exception", "en/c @320: horizontal scroll"]
        missing = [w for w in want if not any(g.startswith(w) for g in got)]
        clean = [g for g in got if g.startswith(("en/a", "ru/"))]
        print("smoke selftest:", "ok" if not missing and not clean else f"FAILED missing={missing} spurious={clean}")
        return not missing and not clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="?", default="docs")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--page", action="append")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 0 if selftest() else 1
    f = run(pathlib.Path(a.docs), a.page, a.live)
    for x in f:
        print(x)
    print(f"smoke: {len(f)} finding(s)")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
