"""Real local TLS recovery tests; no external service or API key."""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ssl
import socket
import socketserver
import select
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from .transport import connection_class


class TransportTests(unittest.TestCase):
    def exercise(self, drops, respond=True, proxy=False):
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = str(Path(tmp)/'cert.pem'), str(Path(tmp)/'key.pem')
            subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',key,
                '-out',cert,'-days','1','-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost'],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(cert,key)
            state={'connections':0,'posts':[]}; events=[]
            class Handler(BaseHTTPRequestHandler):
                def log_message(self,*args): pass
                def do_POST(self):
                    state['posts'].append(self.rfile.read(int(self.headers['Content-Length'])))
                    if respond:
                        self.send_response(200);self.send_header('Content-Length','2');self.end_headers();self.wfile.write(b'OK')
            class Server(ThreadingHTTPServer):
                def get_request(self):
                    sock, addr = self.socket.accept();state['connections']+=1
                    if state['connections'] <= drops:
                        sock.close();raise OSError('fixture drops TLS handshake')
                    return context.wrap_socket(sock,server_side=True),addr
            server=Server(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            proxy_server=proxy_thread=None
            if proxy:
                class Tunnel(socketserver.BaseRequestHandler):
                    def handle(self):
                        data=b''
                        while not data.endswith(b'\r\n\r\n'):
                            chunk=self.request.recv(1)
                            if not chunk:return
                            data+=chunk
                        with socket.create_connection(('127.0.0.1',server.server_port)) as upstream:
                            self.request.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
                            while True:
                                readable,_,_=select.select([self.request,upstream],[],[],5)
                                if not readable:return
                                for src in readable:
                                    try:
                                        chunk=src.recv(65536)
                                        if not chunk:return
                                        (upstream if src is self.request else self.request).sendall(chunk)
                                    except OSError:return
                proxy_server=socketserver.ThreadingTCPServer(('127.0.0.1',0),Tunnel)
                proxy_thread=threading.Thread(target=proxy_server.serve_forever,daemon=True);proxy_thread.start()
            connection=connection_class(lambda:60.,events.append,sleep=lambda delay:None)(
                'localhost',proxy_server.server_address[1] if proxy else server.server_port,
                timeout=30,context=ssl.create_default_context(cafile=cert))
            if proxy:connection.set_tunnel('localhost',server.server_port)
            try:
                connection.request('POST','/v1/responses',body=b'one-model-request')
                if respond:
                    self.assertEqual(connection.getresponse().read(),b'OK')
                else:
                    with self.assertRaises(http.client.RemoteDisconnected): connection.getresponse()
                self.assertEqual(state['posts'],[b'one-model-request'])
                self.assertEqual(state['connections'],drops+1)
                self.assertEqual(sum(e['event']=='retry' for e in events),drops)
                self.assertTrue(all(e['request_body_sent'] is False for e in events))
            finally:
                connection.close();server.shutdown();server.server_close();thread.join()
                if proxy_server:
                    proxy_server.shutdown();proxy_server.server_close();proxy_thread.join()

    def test_handshake_recovery_sends_post_exactly_once(self): self.exercise(2)
    def test_connect_proxy_handshake_recovery(self): self.exercise(2,proxy=True)
    def test_disconnect_after_post_does_not_replay(self): self.exercise(0,False)

    def test_certificate_failure_is_not_retried(self):
        events=[]
        c=connection_class(lambda:60,events.append)('localhost',443,timeout=30)
        with patch.object(http.client.HTTPSConnection,'connect',side_effect=ssl.SSLCertVerificationError('fixture')) as connect:
            with self.assertRaises(ssl.SSLCertVerificationError): c.connect()
            self.assertEqual(connect.call_count,1);self.assertEqual(events,[])

    def test_wait_is_bounded_by_episode_deadline(self):
        now=[0.];events=[]
        def sleep(delay):now[0]+=delay
        c=connection_class(lambda:max(0.,8-now[0]),events.append,clock=lambda:now[0],sleep=sleep)('localhost',443,timeout=600)
        with patch.object(http.client.HTTPSConnection,'connect',side_effect=ssl.SSLEOFError('fixture')):
            with self.assertRaises(ssl.SSLEOFError):c.connect()
        self.assertEqual(now[0],8)
        self.assertEqual(events[-1]['event'],'exhausted')

if __name__=='__main__':unittest.main()
