"""Zero-dependency HTTP server and web UI for Fake News Detector."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .model import FakeNewsDetector

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fake News Detector</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --border: #253052;
      --text: #eef2ff;
      --muted: #94a3b8;
      --authentic: #10b981;
      --fake: #ef4444;
      --accent: #6366f1;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #182344 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 32px 16px;
    }
    .container { width: 100%; max-width: 780px; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.4);
    }
    h1 { margin: 0 0 8px; font-size: 1.75rem; }
    p.subtitle { margin: 0 0 22px; color: var(--muted); font-size: 0.96rem; }
    label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 6px; color: #cbd5e1; }
    input[type="text"], textarea {
      width: 100%;
      background: #0d1324;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 0.96rem;
      font-family: inherit;
      margin-bottom: 16px;
    }
    textarea { min-height: 150px; resize: vertical; line-height: 1.5; }
    input:focus, textarea:focus { outline: 2px solid var(--accent); border-color: transparent; }
    .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    button {
      border: none;
      border-radius: 10px;
      padding: 11px 18px;
      font-weight: 600;
      font-size: 0.94rem;
      cursor: pointer;
    }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-primary:hover { filter: brightness(1.1); }
    .btn-secondary { background: #1e2947; color: #cbd5e1; }
    .btn-secondary:hover { background: #29365c; }
    .result {
      margin-top: 24px;
      border-radius: 12px;
      padding: 20px;
      border: 1px solid var(--border);
      background: #0d1324;
      display: none;
    }
    .result.fake { border-color: rgba(239, 68, 68, 0.55); }
    .result.authentic { border-color: rgba(16, 185, 129, 0.55); }
    .verdict { font-size: 1.5rem; font-weight: 800; letter-spacing: 0.01em; margin-bottom: 8px; }
    .result.fake .verdict { color: #f87171; }
    .result.authentic .verdict { color: #34d399; }
    .probs { color: var(--muted); font-size: 0.9rem; margin-bottom: 14px; }
    .bar-track { height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 16px; }
    .bar-fill { height: 100%; transition: width 0.3s ease; }
    .result.fake .bar-fill { background: var(--fake); }
    .result.authentic .bar-fill { background: var(--authentic); }
    .signals-title { font-size: 0.85rem; font-weight: 600; color: #cbd5e1; margin-bottom: 8px; }
    .signals { list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; }
    .signals li {
      font-size: 0.86rem;
      color: var(--muted);
      background: #131c34;
      padding: 7px 10px;
      border-radius: 8px;
      display: flex;
      justify-content: space-between;
    }
    .tag-fake { color: #f87171; font-weight: 600; }
    .tag-authentic { color: #34d399; font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Fake News Detector</h1>
      <p class="subtitle">Multi-feature ML classifier (TF-IDF word/character n-grams + stylometric credibility signals).</p>

      <label for="title">Headline (optional)</label>
      <input id="title" type="text" placeholder="Enter news headline..." />

      <label for="text">Article Text</label>
      <textarea id="text" placeholder="Paste news article or claim here..."></textarea>

      <div class="actions">
        <button class="btn-primary" onclick="checkNews()">Analyze News</button>
        <button class="btn-secondary" onclick="fillAuthentic()">Sample Authentic</button>
        <button class="btn-secondary" onclick="fillFake()">Sample Fake</button>
        <button class="btn-secondary" onclick="clearForm()">Clear</button>
      </div>

      <div id="result" class="result">
        <div id="verdict" class="verdict"></div>
        <div id="probs" class="probs"></div>
        <div class="bar-track"><div id="bar" class="bar-fill"></div></div>
        <div class="signals-title">Top Linguistic Signals</div>
        <ul id="signals" class="signals"></ul>
      </div>
    </div>
  </div>

  <script>
    function fillAuthentic() {
      document.getElementById('title').value = 'Central bank keeps benchmark interest rate steady amid moderating inflation';
      document.getElementById('text').value = 'Monetary policymakers voted Wednesday to hold the overnight lending rate unchanged at 4.25%, citing stable employment figures and gradual easing in consumer price growth. Officials noted in their quarterly statement that future policy decisions will depend on incoming economic data.';
    }
    function fillFake() {
      document.getElementById('title').value = 'SHOCKING LEAK: Secret global council replacing all cash with mind-control chips next Monday!!';
      document.getElementById('text').value = 'An unnamed insider exposed secret documents proving banks will freeze every account at midnight unless citizens accept tracking implants! Mainstream media is hiding this urgent truth. Share this post everywhere before censorship deletes it!';
    }
    function clearForm() {
      document.getElementById('title').value = '';
      document.getElementById('text').value = '';
      document.getElementById('result').style.display = 'none';
    }
    async function checkNews() {
      const title = document.getElementById('title').value.trim();
      const text = document.getElementById('text').value.trim();
      if (!title && !text) {
        alert('Please enter a headline or article text.');
        return;
      }
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, text })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.error || 'Prediction failed');
        return;
      }
      const box = document.getElementById('result');
      box.className = 'result ' + data.label;
      box.style.display = 'block';
      document.getElementById('verdict').textContent = data.verdict;
      document.getElementById('probs').textContent =
        `Confidence: ${(data.confidence * 100).toFixed(1)}% | Authentic: ${(data.authentic_probability * 100).toFixed(1)}% | Fake: ${(data.fake_probability * 100).toFixed(1)}%`;
      document.getElementById('bar').style.width = `${(data.confidence * 100).toFixed(1)}%`;

      const list = document.getElementById('signals');
      list.innerHTML = '';
      (data.top_signals || []).forEach(sig => {
        const li = document.createElement('li');
        const dirClass = sig.direction === 'fake' ? 'tag-fake' : 'tag-authentic';
        li.innerHTML = `<span>${sig.feature}</span><span class="${dirClass}">${sig.direction} (${sig.impact.toFixed(3)})</span>`;
        list.appendChild(li);
      });
    }
  </script>
</body>
</html>
"""


def create_handler(detector: FakeNewsDetector) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to a trained FakeNewsDetector."""

    class NewsRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/health":
                payload: dict[str, Any] = {
                    "status": "ok",
                    "model_name": detector.model_name,
                }
                if detector.training_report is not None:
                    payload["holdout_accuracy"] = detector.training_report.holdout_metrics.get("accuracy")
                    payload["dataset_size"] = detector.training_report.dataset_size
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length)
                data = json.loads(raw_body.decode("utf-8"))
                author = str(data.get("author", "") or "")
                title = str(data.get("title", "") or "")
                text = str(data.get("text", "") or "")
                result = detector.predict(text=text, title=title, author=author)
                self._send_json(HTTPStatus.OK, result.to_dict())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy default stderr logs during tests and normal runs
            return

    return NewsRequestHandler


def serve_web_app(
    detector: FakeNewsDetector, host: str = "127.0.0.1", port: int = 8000
) -> None:
    """Start the HTTP server and block until interrupted."""
    server = ThreadingHTTPServer((host, port), create_handler(detector))
    print(f"Fake News Detector web UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
