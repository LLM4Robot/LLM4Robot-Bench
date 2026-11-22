"""Network preflight regressions; all HTTP calls are mocked."""
import io
import os
import unittest
import urllib.error
from unittest.mock import patch

from .preflight import check_api, configure_network


class PreflightTests(unittest.TestCase):
    def test_explicit_proxy_overrides_stale_tmux_environment(self):
        with patch.dict(os.environ, {'ROBOICL_PROXY': 'http://127.0.0.1:10091',
                'https_proxy': 'http://127.0.0.1:17890', 'HTTPS_PROXY': 'http://127.0.0.1:17890',
                'ASTRA_NETWORK_MODE': 'direct'}, clear=True):
            self.assertEqual(configure_network(), 'system')
            for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'):
                self.assertEqual(os.environ[key], 'http://127.0.0.1:10091')

    def test_proxy_credentials_rejected_without_echo(self):
        with patch.dict(os.environ, {'ROBOICL_PROXY': 'http://user:secret@localhost:10091'}, clear=True):
            with self.assertRaises(ValueError) as caught:
                configure_network()
            self.assertNotIn('secret', str(caught.exception))

    @patch('urllib.request.build_opener')
    def test_dead_proxy_fails_before_generation(self, opener):
        opener.return_value.open.side_effect = urllib.error.URLError(ConnectionRefusedError())
        with patch.dict(os.environ, {'ASTRA_API_KEY': 'test-secret', 'ROBOICL_PROXY': 'http://127.0.0.1:17890'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'API route unavailable') as caught:
                check_api('https://api.openai.com/v1/responses', 'test-model')
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.get_method(), 'GET')
        self.assertTrue(request.full_url.endswith('/models/test-model'))
        self.assertNotIn('test-secret', str(caught.exception))

    @patch('urllib.request.build_opener')
    def test_auth_failure_does_not_echo_provider_body(self, opener):
        opener.return_value.open.side_effect = urllib.error.HTTPError('url', 401, 'unauthorized', {}, io.BytesIO(b'test-secret'))
        with patch.dict(os.environ, {'ASTRA_API_KEY': 'test-secret'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as caught:
                check_api('https://api.openai.com/v1/responses', 'test-model')
        self.assertNotIn('test-secret', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
