"""Stand-ins for Ollama and llama serve, so the end-to-end test needs no model. Standard library only."""
import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def vector(text: str) -> list[float]:
    """Texts that share words get similar vectors."""
    out = [0.0] * 1024
    for word in text.lower().split():
        out[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 1024] += 1.0
    return out


def fill(schema: dict, defs: dict):
    """The smallest reply that fits the schema; where there is a choice of tool, the last one (finish)."""
    if "$ref" in schema:
        return fill(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return fill(schema["anyOf"][-1], defs)
    if "enum" in schema:
        return schema["enum"][0]
    if schema["type"] == "object":
        return {name: fill(p, defs) for name, p in schema["properties"].items()}
    if schema["type"] == "array":
        return [fill(schema["items"], defs) for _ in range(schema.get("minItems", 0))]
    return "fever"


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"models": [{"name": "qwen3-embedding:0.6b"}]} if self.path == "/api/tags" else {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            return self.reply({"embeddings": [vector(t) for t in body["input"]]})
        schema = body["response_format"]["json_schema"]["schema"]
        content = json.dumps(fill(schema, schema.get("$defs", {})))
        self.reply({"choices": [{"message": {"content": content}}], "usage": {}})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
