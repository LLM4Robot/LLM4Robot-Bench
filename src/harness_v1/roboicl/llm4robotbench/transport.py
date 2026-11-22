"""Retry only connection establishment, before the Responses POST is sent."""
import errno
import http.client
import socket
import ssl
import time
import urllib.request
from uuid import uuid4


def recoverable_connect_error(exc):
    return (isinstance(exc, (ssl.SSLEOFError, ConnectionError, TimeoutError))
            or isinstance(exc, OSError) and exc.errno in {
                errno.ECONNREFUSED, errno.ECONNRESET, errno.ETIMEDOUT,
                errno.ENETUNREACH, errno.EHOSTUNREACH})


def connection_class(remaining, emit, *, recovery_seconds=300, clock=time.monotonic, sleep=time.sleep):
    class Connection(http.client.HTTPSConnection):
        def connect(self):
            start = clock()
            window = max(0., min(recovery_seconds, remaining()))
            original_timeout = self.timeout
            if isinstance(original_timeout, (int, float)):
                window = min(window, original_timeout)
            deadline = start + window
            attempt = 0
            identity = uuid4().hex
            def report(event, **fields):
                emit({'event': event, 'connection_id': identity, 'attempt': attempt,
                      'phase': 'before_request_body', 'request_body_sent': False,
                      'elapsed_s': clock()-start, **fields})
            while True:
                attempt += 1
                self.timeout = max(.1, min(25., deadline-clock(), remaining()))
                try:
                    super().connect()
                except OSError as exc:
                    # Preserve HTTPConnection's request state/buffer. close()
                    # resets that state, so close only the underlying socket.
                    if self.sock is not None:
                        self.sock.close()
                        self.sock = None
                    left = min(deadline-clock(), remaining())
                    if not recoverable_connect_error(exc) or left <= 0:
                        if attempt > 1:
                            report('exhausted', error_type=type(exc).__name__)
                        self.timeout = original_timeout
                        raise
                    delay = min(5 * 2 ** min(attempt-1, 3), 30., left)
                    report('retry', error_type=type(exc).__name__, delay_s=delay)
                    sleep(delay)
                    if min(deadline-clock(), remaining()) <= 0:
                        report('exhausted', error_type=type(exc).__name__)
                        self.timeout = original_timeout
                        raise
                    continue
                # Connection is established; normal upstream response handling
                # and retries take over. Never retry send/read operations here.
                response_timeout = remaining()
                if isinstance(original_timeout, (int, float)):
                    response_timeout = min(response_timeout, max(.1, original_timeout-(clock()-start)))
                self.timeout = max(.1, response_timeout)
                self.sock.settimeout(self.timeout)
                if attempt > 1:
                    report('recovered')
                return
    return Connection


def install(remaining, emit):
    connection = connection_class(remaining, emit)
    class Handler(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(connection, request, context=self._context,
                                check_hostname=self._check_hostname)
    # Default ProxyHandler still honors the explicitly configured HTTP proxy.
    urllib.request.install_opener(urllib.request.build_opener(Handler()))
