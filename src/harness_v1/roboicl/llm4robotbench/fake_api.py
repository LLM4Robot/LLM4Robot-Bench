"""Loopback-only deterministic Responses fixture. No external API or key."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading


@contextmanager
def fake_api(grips=None, actions=None, failures=(), incomplete=None, ssl_context=None, handshake_failures=0):
    state = {"calls": 0, "payloads": []}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"] += 1
            state["payloads"].append(payload)
            failure = failures[state["calls"] - 1] if state["calls"] <= len(failures) else 0
            if failure:
                body = json.dumps({"error": {"message": "offline transient fixture", "code": "server_error"}}).encode()
                self.send_response(failure)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(body)
                return
            # Integration smoke uses known measured targets supplied at runtime;
            # fixed/observation arms must never be moved by a fixture.
            rows = actions(state, payload) if callable(actions) else actions
            if rows is None:
                rows = [[0.] * 6 + [float((grips or {}).get("left", 1.))] + [0.] * 6 + [float((grips or {}).get("right", 1.))]] * 2
            result = {"id": f"offline_{state['calls']}", "status": "completed",
                "output": [{"type": "function_call", "name": "act", "call_id": f"call_{state['calls']}",
                    "arguments": json.dumps({"execution_note": "Offline transport fixture: bounded calibration test actions.", "actions": rows})}],
                "usage": {"input_tokens": 101, "output_tokens": 23}}
            reason = incomplete(state, payload) if callable(incomplete) else incomplete
            if reason:
                result.update(status="incomplete", incomplete_details={"reason": reason}, output=[])
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Expected when testing request timeouts/cancellation.
    class Server(ThreadingHTTPServer):
        connections = 0
        def get_request(self):
            sock, addr = self.socket.accept()
            self.connections += 1
            if self.connections <= handshake_failures:
                sock.close()
                raise OSError("Offline fixture: TLS handshake connection dropped")
            if ssl_context is not None:
                try:
                    sock = ssl_context.wrap_socket(sock, server_side=True)
                except BaseException:
                    sock.close()
                    raise
            return sock, addr
    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"{'https' if ssl_context is not None else 'http'}://127.0.0.1:{server.server_port}/v1/responses", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
