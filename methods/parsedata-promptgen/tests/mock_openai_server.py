"""Tiny OpenAI-compatible server for testing generate_prompts.py without a GPU.

Returns a rewrite candidate whose text depends on the request seed. Every 4th seed returns
an unusable answer so the retry/reject path is exercised. Run: python mock_openai_server.py 8765
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def answer(seed):
    if seed % 4 == 3:
        return "<think>hmm</think> Sorry, I can't produce JSON right now."
    cand = {
        "rationale": f"mock rationale {seed}",
        "data_need_question": f"Which specific fields from the result does the user's task require (variant {seed})?",
        "minimality_instruction": "List every field the task needs, but nothing else.",
        "field_spec": f'name of the field, its "type", and allowed values {seed}',
    }
    return "<think>reasoning...</think>\n```json\n" + json.dumps(cand) + "\n```"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = answer(int(body.get("seed") or 0))
        resp = {
            "id": "mock", "object": "chat.completion", "created": 0, "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
