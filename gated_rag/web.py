"""Minimal web UI using only the standard library (http.server)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .assistant import GatedAssistant

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gated RAG Assistant</title>
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;line-height:1.5}
.badge{display:inline-block;padding:.1rem .6rem;border-radius:1rem;font-size:.8rem;font-weight:600}
.answered{background:#dcfce7}.abstained{background:#fef9c3}.redirected{background:#fee2e2}
.source{border:1px solid #ddd;border-radius:.5rem;padding:.6rem .9rem;margin:.5rem 0;font-size:.9rem}
input{width:75%;padding:.6rem}button{padding:.6rem 1rem}
</style></head><body>
<h1>Gated RAG Assistant</h1>
<p>Answers only from verified sources, with per-claim citations — or an honest abstention.</p>
<form id="f"><input id="q" placeholder="Ask a question..." autofocus>
<button>Ask</button></form>
<div id="out"></div>
<script>
document.getElementById('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = document.getElementById('q').value;
  const out = document.getElementById('out');
  out.innerHTML = '<p>Thinking...</p>';
  const res = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({question: q})});
  const data = await res.json();
  let html = `<p><span class="badge ${data.status}">${data.status}</span></p><p>${data.text}</p>`;
  if (data.reason) html += `<p><small>${data.reason} · ${data.latency_ms} ms</small></p>`;
  for (const s of data.sources) {
    html += `<div class="source"><strong>[${s.citation}] ${s.title}</strong>
      <small>(score ${s.score})</small><br>${s.text}</div>`;
  }
  out.innerHTML = html;
});
</script></body></html>"""


def serve(assistant: GatedAssistant, host: str = "127.0.0.1", port: int = 8000) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path in ("/", "/index.html"):
                body = _PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != "/api/ask":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = str(payload.get("question", "")).strip()
            except (ValueError, UnicodeDecodeError):
                question = ""
            if not question:
                self.send_error(400, "question required")
                return
            body = json.dumps(assistant.ask(question).to_dict()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # keep console clean
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving on http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
