"""Runs the page's shader in a headless browser and compares its height map with the Python baker, pixel by pixel. Needs node with playwright."""

import http.server
import json
import os
import subprocess
import sys
import threading
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from oceanbaker import bake

page = open(os.path.join(ROOT, "page", "index.html")).read()
text = open(os.path.join(ROOT, "shaders", "bake.glsl")).read()
tight = lambda q: "".join(line.split("//")[0] for line in q.splitlines()).replace(
    " ", ""
)  # without comments and spaces
for part in (
    text[text.index("void look(") : text.index("  for (int r = 0")],
    text[text.index("  float cell = size") : text.rindex("}")],
):
    assert tight(part) in tight(page), "page/index.html and shaders/bake.glsl hold different shaders"
print("the page and shaders/bake.glsl hold the same shader")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a):
        super().__init__(*a, directory=os.path.join(ROOT, "page"))

    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
threading.Thread(target=server.serve_forever, daemon=True).start()
JS = (
    """const { chromium } = require('playwright'); (async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 390, height: 800 } }); p.on('pageerror', e => console.error(String(e)));
await p.goto('http://127.0.0.1:%d/index.html', { waitUntil: 'domcontentloaded' }); await p.waitForFunction('window.page'); const out = []; for (const [t, c, u] of [[40, 1, 13], [43, 2, 19], [47, 3.6, 19]]) out.push(await p.evaluate(([t, c, u]) => { page.set(t, c, u); return { chop: c, wind: u, n: page.N, m: page.M, size: page.SIZE, ...page.dump() }; }, [t, c, u])); process.stdout.write(JSON.stringify(out)); await b.close(); })();"""
    % server.server_port
)
got = json.loads(subprocess.run(["node", "-e", JS], capture_output=True, text=True, check=True).stdout)
worst = 0
for q in got:
    n, m = q["n"], q["m"]
    d = np.array(q["sea"]).reshape(n, n, 4)
    g = np.array(q["baked"]).reshape(m, m, 4)
    r = bake(d[..., 0], d[..., 1], d[..., 2], q["size"], m)
    h = 4 * d[..., 1].std()
    one = r.sheets == 1
    e = np.abs(g[..., 0] - r.height) / h
    print(
        f"wind {q['wind']}, chop {q['chop']}: waves {h:.2f} m, folded {100 * r.folded:.2f}%.  Card against Python, in percent of the wave height: middle {100 * np.median(e):.3f}, 99 in 100 under {100 * np.quantile(e, .99):.3f}, worst in one layer {100 * e[one].max():.2f}, worst anywhere {100 * e.max():.1f}"
    )
    worst = max(worst, np.quantile(e, 0.99))
assert worst < 0.01
print("same map")
