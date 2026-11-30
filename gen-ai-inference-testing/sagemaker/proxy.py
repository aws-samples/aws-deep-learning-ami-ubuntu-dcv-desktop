"""OpenAI-compatible HTTP front for a SageMaker endpoint, so the local test tools (bench/run_vllm_bench.sh, the
slo-bench skill, the Locust notebooks, LiteLLM) run against SageMaker unchanged.

  python proxy.py <endpoint-name> [--port 8081]      # then BASE_URL=http://localhost:8081

POST /v1/chat/completions, /v1/completions, /v1/embeddings, ... and /invocations go to the endpoint's /invocations
with the same JSON body (vLLM's /invocations routes on the payload): InvokeEndpointWithResponseStream when the body
has "stream": true (the server-sent events are passed through as they arrive), else InvokeEndpoint. Requests are
signed with this machine's AWS credentials.

GET /health and /ping answer 200 while the endpoint is InService; /v1/models lists the endpoint's served model name;
/version names the endpoint. /metrics is not available: SageMaker exposes only /invocations, so vLLM's counters
(prefix cache, preemptions) cannot be read; CloudWatch has the endpoint's latency and GPU metrics.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from botocore.config import Config
from botocore.exceptions import ClientError

import utils


class EndpointInfo:
    """Endpoint status and served model name, refreshed at most every 15 s."""

    def __init__(self, sess, endpoint):
        self.sm, self.endpoint, self._t, self._lock = sess.client("sagemaker"), endpoint, 0, threading.Lock()
        self.status, self.model_name = None, None

    def refresh(self):
        with self._lock:
            if time.time() - self._t < 15:
                return
            self._t = time.time()
            try:
                d = self.sm.describe_endpoint(EndpointName=self.endpoint)
                self.status = d["EndpointStatus"]
                if self.model_name is None:
                    cfg = self.sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
                    model = self.sm.describe_model(ModelName=cfg["ProductionVariants"][0]["ModelName"])
                    env = model["PrimaryContainer"].get("Environment", {})
                    self.model_name = env.get("SERVED_MODEL_NAME") or env.get("MODEL_ID", "/opt/ml/model")
            except ClientError as e:
                self.status = f"error: {e.response['Error']['Message']}"


def make_handler(runtime, info, endpoint):

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet: one line per request would swamp a benchmark
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            info.refresh()
            path = self.path.split("?")[0]
            if path in ("/health", "/ping"):
                ok = info.status in ("InService", "Updating")
                self._json(200 if ok else 503, {"endpoint": endpoint, "status": info.status})
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": info.model_name, "object": "model",
                                                             "owned_by": f"sagemaker:{endpoint}"}]})
            elif path == "/version":
                self._json(200, {"version": f"sagemaker-endpoint:{endpoint}"})
            else:
                self._json(404, {"error": f"{path} is not available through SageMaker (only /invocations)"})

        # request types vLLM's /invocations routes on the payload; anything else (/tokenize, ...) is not reachable
        FORWARDED = ("/invocations", "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/score",
                     "/v1/rerank", "/v1/classify", "/v1/pooling")

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            if self.path.split("?")[0] not in self.FORWARDED:
                return self._json(404, {"error": f"{self.path} is not available through SageMaker (only /invocations)"})
            try:
                stream = bool(json.loads(body or b"{}").get("stream"))
            except json.JSONDecodeError:
                return self._json(400, {"error": "request body is not JSON"})
            try:
                if stream:
                    self._stream(body)
                else:
                    r = runtime.invoke_endpoint(EndpointName=endpoint, Body=body, ContentType="application/json",
                                                Accept="application/json")
                    self._send(200, r["Body"].read(), r.get("ContentType", "application/json"))
            except ClientError as e:
                err = e.response.get("Error", {})
                # ModelError carries the container's own status and message
                code = int(e.response.get("OriginalStatusCode") or e.response["ResponseMetadata"].get("HTTPStatusCode", 502))
                msg = e.response.get("OriginalMessage") or err.get("Message", str(e))
                if not getattr(self, "_headers_sent", False):
                    self._send(code if 400 <= code < 600 else 502, msg.encode() if isinstance(msg, str) else msg)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _stream(self, body):
            r = runtime.invoke_endpoint_with_response_stream(EndpointName=endpoint, Body=body,
                                                             ContentType="application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._headers_sent = True
            for event in r["Body"]:
                part = event.get("PayloadPart", {}).get("Bytes")
                if part is None:
                    err = event.get("ModelStreamError") or event.get("InternalStreamFailure")
                    if err:
                        part = f"data: {json.dumps({'error': err})}\n\n".encode()
                    else:
                        continue
                self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    return Handler


def serve(endpoint: str, port: int = 8081, host: str = "127.0.0.1", ready: threading.Event = None):
    sess = utils.session()
    runtime = sess.client("sagemaker-runtime", config=Config(
        max_pool_connections=1024, retries={"max_attempts": 0, "mode": "standard"},
        connect_timeout=10, read_timeout=900, tcp_keepalive=True))
    info = EndpointInfo(sess, endpoint)
    info.refresh()
    httpd = ThreadingHTTPServer((host, port), make_handler(runtime, info, endpoint))
    httpd.daemon_threads = True
    utils.log(f"proxy http://{host}:{port} -> SageMaker endpoint {endpoint} ({info.status}, model {info.model_name})")
    if ready:
        ready.set()
    httpd.serve_forever()
    return httpd


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("endpoint")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    try:
        serve(a.endpoint, a.port, a.host)
    except KeyboardInterrupt:
        sys.exit(0)
