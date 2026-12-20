"""LLM backend paths without a real model: a fake Ollama HTTP server and a missing HF stack.

    python -m pytest tests -q
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
sys.path.append(str(ROOT / ".jobwise-deps"))

from app.generators import HFGenerator, OllamaGenerator, RuleBasedGenerator  # noqa: E402
from app.graph import analyze  # noqa: E402
from tests.test_pipeline import CV, JOB, fake_search  # noqa: E402


def serve(replies):
    """Start a fake /api/chat endpoint that answers with the given contents in order."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            content = replies[min(len(seen) - 1, len(replies) - 1)]
            if callable(content):
                content = content(body)
            payload = json.dumps({"message": {"role": "assistant", "content": content}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def valid_report(body):
    state = json.loads(body["messages"][1]["content"])
    assert state["retrieved_context"][0]["chunk_id"] == "user_posting"
    # Build a correct answer from the same analysis the model was given.
    return json.dumps(RuleBasedGenerator().generate(LAST_STATE))


LAST_STATE = {}


def test_ollama_request_format_and_valid_answer():
    state = analyze(CV, JOB, "rule", fake_search, "mock")
    LAST_STATE.clear()
    LAST_STATE.update(state)
    server, seen = serve([valid_report])
    try:
        llm = OllamaGenerator("qwen2.5:7b", f"http://127.0.0.1:{server.server_port}")
        result = analyze(CV, JOB, llm, fake_search, "mock")
    finally:
        server.shutdown()
    assert result["mode"] == "ollama:qwen2.5:7b" and result["retries"] == 0
    request = seen[0]
    assert request["format"] == "json" and request["stream"] is False
    assert request["options"]["num_ctx"] >= 8192  # long prompt must not be truncated
    assert [m["role"] for m in request["messages"]] == ["system", "user"]


def test_ollama_repair_receives_errors():
    LAST_STATE.update(analyze(CV, JOB, "rule", fake_search, "mock"))
    server, seen = serve(['{"job_title": "x"}', valid_report])
    try:
        llm = OllamaGenerator("qwen2.5:7b", f"http://127.0.0.1:{server.server_port}")
        result = analyze(CV, JOB, llm, fake_search, "mock")
    finally:
        server.shutdown()
    assert result["retries"] == 1 and result["mode"] == "ollama:qwen2.5:7b"
    repair = seen[1]["messages"]
    assert repair[-1]["role"] == "user" and "rejected" in repair[-1]["content"]


def test_unreachable_ollama_falls_back_quickly():
    llm = OllamaGenerator("qwen2.5:7b", "http://127.0.0.1:9", timeout=2)
    result = analyze(CV, JOB, llm, fake_search, "mock")
    assert result["report"] is not None and result["mode"].startswith("rule_based_fallback")
    assert result["generator_error"]


def test_missing_hf_stack_falls_back():
    llm = HFGenerator(adapter=None)
    result = analyze(CV, JOB, llm, fake_search, "mock")
    assert result["report"] is not None
    assert result["mode"].startswith("rule_based_fallback") or result["mode"] == "hf:base"
