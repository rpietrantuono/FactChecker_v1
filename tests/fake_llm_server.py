"""A stand-in for the model server, for smoke tests without a GPU.

It speaks the two endpoints the runners use (`/health` and
`/v1/chat/completions`) and always answers with a well-formed verdict:
"not enough evidence" when the prompt contains the marker word given with
--abstain-on, otherwise "refuted".

    python tests/fake_llm_server.py --port 8099
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(abstain_on):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"status": "ok"})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = " ".join(str(m.get("content", "")) for m in request["messages"])
            fever = "NOT ENOUGH INFO" in prompt
            if abstain_on and abstain_on in prompt:
                verdict = "NOT ENOUGH INFO" if fever else "Not Enough Evidence"
            else:
                verdict = "REFUTES" if fever else "Refuted"
            text = f"VERDICT: {verdict}\nREASONING: Fake model answer for smoke tests."
            self._send(
                {
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {
                        "prompt_tokens": len(prompt.split()),
                        "completion_tokens": 12,
                        "total_tokens": len(prompt.split()) + 12,
                    },
                }
            )

    return Handler


def serve(port, abstain_on=""):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(abstain_on))
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--abstain-on", default="")
    args = parser.parse_args()
    print(f"Fake LLM server on http://127.0.0.1:{args.port}")
    serve(args.port, args.abstain_on).serve_forever()
