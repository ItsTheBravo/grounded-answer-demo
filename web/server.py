"""A tiny web front end for the demo, standard library only.

    py web/server.py            # then open http://127.0.0.1:8770

Two modes: "stores" (exact figures from structured facts) and "handbook" (document retrieval with citations). The model
can be swapped for a deliberately bad one to watch the guard reject it. Everything is synthetic.
"""
from __future__ import annotations

import json
import sys
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grounded.assistant import Assistant
from grounded.corpus import chunks
from grounded.data import generate
from grounded.models import AdviceStub, InventingStub, LyingStub, StubbornLiar, StubModel
from grounded.rag import ExtractiveStub, HallucinatingStub, Index, RagAssistant, UncitedStub

HERE = Path(__file__).resolve().parent
STORE_MODELS = {"good": StubModel, "lying (retry fixes it)": LyingStub, "stubborn liar": StubbornLiar,
                "adds advice": AdviceStub, "invents a claim": InventingStub}
DOC_MODELS = {"good": ExtractiveStub, "hallucinating": HallucinatingStub, "forgets to cite": UncitedStub}


class App:
    def __init__(self) -> None:
        self.data = generate()
        self.index = Index(chunks())
        self.assistants: dict[str, Assistant] = {}
        self.lock = threading.Lock()

    def stores(self, model: str) -> Assistant:
        if model not in self.assistants:
            self.assistants[model] = Assistant(STORE_MODELS[model](), self.data)
        return self.assistants[model]

    def ask(self, body: dict) -> dict:
        question, mode, model = body.get("question", ""), body.get("mode", "stores"), body.get("model", "good")
        with self.lock:
            if mode == "handbook":
                a = RagAssistant(self.index, DOC_MODELS.get(model, ExtractiveStub)()).answer(question)
                return {"mode": mode, "text": a.text, "status": a.status, "sources": a.citations, "scores": a.scores,
                        "attempts": a.attempts, "problems": a.problems}
            a = self.stores(model if model in STORE_MODELS else "good").answer(question)
            return {"mode": mode, "text": a.text, "status": a.status, "sources": a.facts, "attempts": a.attempts,
                    "problems": a.problems, "tokens": a.input_tokens + a.output_tokens, "cost_usd": round(a.cost_usd, 6)}

    def propose(self, body: dict) -> dict:
        with self.lock:
            action = self.stores("good").propose_followup(body.get("store_id", ""))
        return asdict(action)

    def approve(self, body: dict) -> dict:
        with self.lock:
            return asdict(self.stores("good").approve(body.get("action_id", ""), body.get("by", "")))

    def outbox(self) -> list[dict]:
        with self.lock:
            return [asdict(a) for a in self.stores("good").outbox]


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep test output quiet
            pass

        def _send(self, code: int, payload, content_type="application/json") -> None:
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = (HERE / "index.html").read_text(encoding="utf-8").replace(
                    "__MODELS__", json.dumps({"stores": list(STORE_MODELS), "handbook": list(DOC_MODELS)}))
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/outbox":
                self._send(200, app.outbox())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                route = {"/api/ask": app.ask, "/api/propose": app.propose, "/api/approve": app.approve}.get(self.path)
                if route is None:
                    return self._send(404, {"error": "not found"})
                self._send(200, route(body))
            except (KeyError, ValueError) as error:
                self._send(400, {"error": str(error) or type(error).__name__})

    return Handler


def serve(port: int = 8770) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(App()))
    return server


if __name__ == "__main__":
    server = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8770)
    print(f"http://127.0.0.1:{server.server_address[1]}")
    server.serve_forever()
