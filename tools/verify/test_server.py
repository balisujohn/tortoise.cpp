#!/usr/bin/env python3
"""Tests for the local verifier server. Stdlib only; spins up the real
server on an ephemeral loopback port."""

import http.server
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server import create_server, validate_bind  # noqa: E402

MARK = {
    "format": "tortoise-provenance/1",
    "provider": "John Balis (balisujohn)",
    "provider_url": "https://github.com/balisujohn",
    "system": "tortoise.cpp",
    "version": "0.1.0+81110c2",
    "created_at": "2026-12-30T14:27:00Z",
    "id": "123e4567-e89b-42d3-a456-426614174000",
    "action": "created",
    "assistive_technology": False,
}


def make_wav(mark=None):
    samples = struct.pack("<3f", 0.0, 0.5, -0.5)
    fmt = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if mark is not None:
        raw = json.dumps(mark).encode()
        chunks += b"TORT" + struct.pack("<I", len(raw)) + raw
        if len(raw) % 2:
            chunks += b"\x00"
    chunks += b"data" + struct.pack("<I", len(samples)) + samples
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def multipart(fields):
    """fields: list of (name, filename_or_None, bytes_or_str)"""
    boundary = "----testboundary"
    body = b""
    for name, filename, value in fields:
        body += ("--" + boundary + "\r\n").encode()
        if filename is None:
            body += ('Content-Disposition: form-data; name="%s"\r\n\r\n' % name).encode()
            body += (value if isinstance(value, str) else value.decode()).encode() + b"\r\n"
        else:
            body += (
                'Content-Disposition: form-data; name="%s"; filename="%s"\r\n'
                "Content-Type: audio/wav\r\n\r\n" % (name, filename)
            ).encode()
            body += (value if isinstance(value, bytes) else value.encode()) + b"\r\n"
    body += ("--" + boundary + "--\r\n").encode()
    return body, "multipart/form-data; boundary=" + boundary


class ServerTestCase(unittest.TestCase):
    def setUp(self):
        self.server = create_server("127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, path, data=None, headers=None):
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def test_index_has_upload_form(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn('enctype="multipart/form-data"', body)
        self.assertIn('name="file"', body)

    def test_upload_marked_file(self):
        body, ctype = multipart([("file", "secret-name.wav", make_wav(MARK))])
        status, out = self.request("/verify", data=body, headers={"Content-Type": ctype})
        self.assertEqual(status, 200)
        self.assertIn("John Balis (balisujohn)", out)
        self.assertIn("tortoise.cpp", out)
        self.assertNotIn("secret-name.wav", out)  # filename never reflected

    def test_upload_unmarked_file(self):
        body, ctype = multipart([("file", "plain.wav", make_wav())])
        status, out = self.request("/verify", data=body, headers={"Content-Type": ctype})
        self.assertEqual(status, 200)
        self.assertIn("No tortoise.cpp provenance mark found", out)

    def test_upload_no_input(self):
        body, ctype = multipart([("url", None, "")])
        status, out = self.request("/verify", data=body, headers={"Content-Type": ctype})
        self.assertEqual(status, 400)
        self.assertIn("Choose a WAV file or enter a URL", out)

    def test_api_raw_marked(self):
        status, out = self.request(
            "/api/verify", data=make_wav(dict(MARK, email="someone@example.com")),
            headers={"Content-Type": "audio/wav"})
        self.assertEqual(status, 200)
        result = json.loads(out)
        self.assertTrue(result["found"])
        self.assertEqual(result["mark"]["provider"], "John Balis (balisujohn)")
        self.assertNotIn("someone@example.com", out)  # allowlist only

    def test_api_c2pa_only_and_tampered(self):
        from test_verify import make_c2pa_wav
        status, out = self.request("/api/verify", data=make_c2pa_wav(None),
                                   headers={"Content-Type": "audio/wav"})
        self.assertEqual(status, 200)
        result = json.loads(out)
        self.assertTrue(result["found"])
        self.assertTrue(result["c2pa"]["present"])
        self.assertEqual(result["c2pa"]["hash_status"], "ok")

        data = bytearray(make_c2pa_wav(MARK))
        data[data.index(b"data") + 12] ^= 0xFF
        status, out = self.request("/api/verify", data=bytes(data),
                                   headers={"Content-Type": "audio/wav"})
        self.assertEqual(status, 400)
        self.assertTrue(json.loads(out)["invalid"])

    def test_api_raw_unmarked_and_bad(self):
        status, out = self.request("/api/verify", data=make_wav())
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(out)["found"])
        status, out = self.request("/api/verify", data=b"not a wav at all")
        self.assertEqual(status, 400)

    def test_api_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "clip.wav"), "wb") as fh:
                fh.write(make_wav(MARK))
            import functools
            handler = functools.partial(
                http.server.SimpleHTTPRequestHandler, directory=tmp)
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                url = "http://127.0.0.1:%d/clip.wav" % httpd.server_address[1]
                status, out = self.request(
                    "/api/verify?url=" + urllib.parse.quote(url, safe=""))
            finally:
                httpd.shutdown()
                httpd.server_close()
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(out)["found"])

    def test_oversize_rejected(self):
        small = create_server("127.0.0.1", 0, max_bytes=100)
        thread = threading.Thread(target=small.serve_forever, daemon=True)
        thread.start()
        try:
            base = "http://127.0.0.1:%d" % small.server_address[1]
            req = urllib.request.Request(
                base + "/api/verify", data=make_wav(MARK),
                headers={"Content-Type": "audio/wav"})
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(ctx.exception.code, 413)
        finally:
            small.shutdown()
            small.server_close()
            thread.join(timeout=5)


class BindTests(unittest.TestCase):
    def test_loopback_allowed(self):
        validate_bind("127.0.0.1", allow_remote=False)
        validate_bind("127.0.0.5", allow_remote=False)
        validate_bind("::1", allow_remote=False)

    def test_non_loopback_requires_flag(self):
        with self.assertRaises(ValueError):
            validate_bind("0.0.0.0", allow_remote=False)
        validate_bind("0.0.0.0", allow_remote=True)


if __name__ == "__main__":
    unittest.main()
