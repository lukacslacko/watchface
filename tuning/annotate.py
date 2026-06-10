#!/usr/bin/env python
"""Local annotation app for WatchDrift tuning.

Serves a web UI (http://localhost:8765) over the photos fetched from the
phone (tuning/data/captures, see fetch.sh). For each photo it runs the
current prototype pipeline to prefill the reading and show the rectified
dial; you correct/confirm the true displayed watch time. Annotations are
stored in tuning/annotations.jsonl and used to tune the algorithm.

Run with the repo venv (needs cv2):  ../venv/bin/python annotate.py
"""
import json
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CAPTURES = os.path.join(DATA, "captures")
CACHE = os.path.join(DATA, "cache")
ANN_FILE = os.path.join(HERE, "annotations.jsonl")
PORT = int(os.environ.get("PORT", "8765"))

sys.path.insert(0, os.path.join(HERE, "..", "prototype"))

_pipeline_lock = threading.Lock()


def list_images():
    if not os.path.isdir(CAPTURES):
        return []
    return sorted(f for f in os.listdir(CAPTURES) if f.endswith(".jpg"))


def load_annotations():
    ann = {}
    if os.path.exists(ANN_FILE):
        for line in open(ANN_FILE):
            try:
                o = json.loads(line)
                ann[o["file"]] = o
            except Exception:
                pass
    return ann


def save_annotation(obj):
    ann = load_annotations()
    ann[obj["file"]] = obj
    with open(ANN_FILE, "w") as f:
        for k in sorted(ann):
            f.write(json.dumps(ann[k]) + "\n")


def rawlog():
    out = {}
    p = os.path.join(DATA, "rawlog.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                o = json.loads(line)
                if "file" in o:
                    out[o["file"]] = o
            except Exception:
                pass
    return out


def prefill(name):
    """Run the prototype pipeline (cached) -> dict + rectified jpg in cache."""
    os.makedirs(CACHE, exist_ok=True)
    cache_json = os.path.join(CACHE, name + ".json")
    if os.path.exists(cache_json):
        return json.load(open(cache_json))
    with _pipeline_lock:
        if os.path.exists(cache_json):
            return json.load(open(cache_json))
        result = {"file": name}
        try:
            import cv2
            import pipeline as pl
            import reader as rd
            img = cv2.imread(os.path.join(CAPTURES, name))
            loc = pl.locate_dial(img)
            if loc is None:
                result["error"] = "no dial"
            else:
                rect, ell, ncc, phase = loc
                cv2.imwrite(os.path.join(CACHE, "rect_" + name), rect)
                diag = {}
                t = rd.read_time(rect, phase, diag, minute_phase=0.85)
                result["ncc"] = round(ncc, 3)
                if t is None:
                    result["error"] = "no hands"
                else:
                    h, m, s = t
                    result.update(h=h, m=m, s=round(s, 1),
                                  resid=diag.get("hour_resid_deg"),
                                  raw=diag.get("raw"),
                                  margin=diag.get("orient_margin"),
                                  ambiguous=diag.get("ambiguous", False))
        except Exception as e:
            result["error"] = f"pipeline: {e}"
        json.dump(result, open(cache_json, "w"))
        return result


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>WatchDrift annotation</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 16px; background:#fafafa; }
 .row { display: flex; gap: 16px; flex-wrap: wrap; }
 .imgbox { flex: 1; min-width: 320px; }
 img { max-width: 100%; max-height: 66vh; border: 1px solid #ccc; cursor: zoom-in; }
 img.zoomed { max-width: none; max-height: none; cursor: zoom-out; }
 .panel { background: #fff; border: 1px solid #ddd; border-radius: 8px;
          padding: 16px; min-width: 300px; }
 input[type=number] { width: 5.5em; font-size: 1.4em; padding: 4px; }
 button { font-size: 1.1em; padding: 8px 14px; margin: 4px; cursor: pointer; }
 .primary { background: #3949ab; color: white; border: none; border-radius: 6px; }
 .meta { color: #666; font-size: 0.9em; white-space: pre-wrap; }
 .done { color: #2e7d32; }
</style></head><body>
<div id="app">loading…</div>
<script>
let items = [], idx = 0, ann = {};

async function load() {
  const r = await fetch('/api/list'); const d = await r.json();
  items = d.items; ann = d.annotations;
  idx = items.findIndex(f => !(f in ann));
  if (idx < 0) idx = 0;
  render();
}

function nav(d) { idx = Math.min(Math.max(idx + d, 0), items.length - 1); render(); }

async function render() {
  const name = items[idx];
  if (!name) { document.getElementById('app').innerHTML = '<h2>No images. Run fetch.sh first.</h2>'; return; }
  const nAnn = Object.keys(ann).length;
  document.getElementById('app').innerHTML =
    `<h3>${idx+1} / ${items.length} — ${name} ` +
    `<span class="done">(${nAnn} annotated)</span></h3>
     <div class="row">
       <div class="imgbox"><div>photo</div>
         <img id="photo" src="/img/${name}" onclick="this.classList.toggle('zoomed')"></div>
       <div class="imgbox"><div>rectified (pipeline)</div>
         <img id="rect" src="/rect/${name}" onerror="this.style.display='none'"></div>
       <div class="panel">
         <div id="pf" class="meta">running pipeline…</div>
         <p><b>True watch time</b> (as shown on the dial):</p>
         <p>
           <input type="number" id="h" min="0" max="12" placeholder="h"> :
           <input type="number" id="m" min="0" max="59" placeholder="m"> :
           <input type="number" id="s" min="0" max="59.9" step="0.5" placeholder="s">
         </p>
         <p>
           <button class="primary" onclick="save(false)">Save &amp; next ⏎</button>
           <button onclick="save(true)">Unreadable</button>
         </p>
         <p>
           <button onclick="nav(-1)">◀ prev</button>
           <button onclick="nav(1)">next ▶</button>
         </p>
         <div id="status" class="meta"></div>
       </div>
     </div>`;
  document.onkeydown = (e) => { if (e.key === 'Enter') save(false); };
  const existing = ann[name];
  const pf = await (await fetch('/api/prefill/' + name)).json();
  let txt = '';
  if (pf.error) txt = 'pipeline: ' + pf.error;
  else txt = `pipeline reads ${pf.h}:${String(pf.m).padStart(2,'0')}:${pf.s}` +
             `\\nncc=${pf.ncc} margin=${pf.margin} resid=${pf.resid}` +
             (pf.ambiguous ? ' AMB' : '');
  document.getElementById('pf').textContent = txt;
  const src = existing && !existing.unreadable ? existing
            : (pf.error ? {} : pf);
  if (src.h !== undefined) {
    document.getElementById('h').value = src.h;
    document.getElementById('m').value = src.m;
    document.getElementById('s').value = src.s;
  }
  if (existing) document.getElementById('status').textContent =
    existing.unreadable ? 'annotated: unreadable' :
    `annotated: ${existing.h}:${existing.m}:${existing.s}`;
}

async function save(unreadable) {
  const name = items[idx];
  const body = { file: name, unreadable: unreadable };
  if (!unreadable) {
    body.h = parseInt(document.getElementById('h').value);
    body.m = parseInt(document.getElementById('m').value);
    body.s = parseFloat(document.getElementById('s').value);
    if (isNaN(body.h) || isNaN(body.m) || isNaN(body.s)) {
      document.getElementById('status').textContent = 'fill h / m / s first'; return;
    }
  }
  await fetch('/api/save', { method: 'POST', body: JSON.stringify(body) });
  ann[name] = body;
  const next = items.findIndex((f, i) => i > idx && !(f in ann));
  idx = next >= 0 ? next : Math.min(idx + 1, items.length - 1);
  render();
}
load();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype):
        if not os.path.exists(path):
            self._send(404, b"not found", "text/plain")
            return
        self._send(200, open(path, "rb").read(), ctype)

    def do_GET(self):
        p = urllib.parse.unquote(self.path)
        if p == "/" or p.startswith("/item"):
            self._send(200, PAGE.encode())
        elif p == "/api/list":
            body = json.dumps({"items": list_images(),
                               "annotations": load_annotations(),
                               "rawlog": rawlog()}).encode()
            self._send(200, body, "application/json")
        elif p.startswith("/api/prefill/"):
            name = os.path.basename(p[len("/api/prefill/"):])
            self._send(200, json.dumps(prefill(name)).encode(), "application/json")
        elif p.startswith("/img/"):
            self._file(os.path.join(CAPTURES, os.path.basename(p[5:])), "image/jpeg")
        elif p.startswith("/rect/"):
            name = os.path.basename(p[6:])
            prefill(name)   # ensure cache
            self._file(os.path.join(CACHE, "rect_" + name), "image/jpeg")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path == "/api/save":
            n = int(self.headers.get("Content-Length", 0))
            obj = json.loads(self.rfile.read(n))
            obj["file"] = os.path.basename(obj["file"])
            save_annotation(obj)
            self._send(200, b"{}", "application/json")
        else:
            self._send(404, b"not found", "text/plain")


if __name__ == "__main__":
    n = len(list_images())
    print(f"{n} images in {CAPTURES}")
    print(f"Annotations -> {ANN_FILE}")
    server = None
    port = PORT
    for port in range(PORT, PORT + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            print(f"port {port} busy, trying {port + 1}")
    if server is None:
        sys.exit("no free port found")
    print(f"Open http://localhost:{port}")
    server.serve_forever()
