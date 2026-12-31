#!/usr/bin/env python3
"""Unit tests for verify.py. Stdlib only; builds synthetic WAVs in memory,
so no generated audio (and no 5-minute model run) is needed."""

import io
import json
import struct
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from verify import find_tort_chunk, main, NO_MARK_MESSAGE  # noqa: E402


def make_wav(payload=None, extra_field=False):
    """Minimal float32 mono WAV, with an optional TORT chunk."""
    samples = struct.pack("<3f", 0.0, 0.5, -0.5)
    fmt = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if payload is not None:
        if extra_field and isinstance(payload, dict):
            payload = dict(payload, email="someone@example.com")
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        chunks += b"TORT" + struct.pack("<I", len(raw)) + raw
        if len(raw) % 2:
            chunks += b"\x00"  # RIFF pad byte
    chunks += b"data" + struct.pack("<I", len(samples)) + samples
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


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


class FindTortChunkTests(unittest.TestCase):
    def test_round_trip_even_json(self):
        self.assertEqual(find_tort_chunk(make_wav(MARK)), json.dumps(MARK).encode())

    def test_odd_length_json_pad_byte(self):
        # Trim one byte by using a value that makes the JSON odd-length.
        mark = dict(MARK, version="0.1.0+81110c")  # one char shorter
        self.assertEqual(
            find_tort_chunk(make_wav(mark)), json.dumps(mark).encode()
        )

    def test_no_mark_returns_none(self):
        self.assertIsNone(find_tort_chunk(make_wav()))

    def test_rejects_non_wav(self):
        with self.assertRaises(ValueError):
            find_tort_chunk(b"NOPE" + b"\x00" * 20)


class MainTests(unittest.TestCase):
    def run_main(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_marked_file(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(make_wav(MARK))
            path = f.name
        try:
            code, out = self.run_main([path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)
        for expected in ("John Balis (balisujohn)", "tortoise.cpp", "created",
                         "123e4567-e89b-42d3-a456-426614174000"):
            self.assertIn(expected, out)

    def test_extra_fields_not_printed(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(make_wav(MARK, extra_field=True))
            path = f.name
        try:
            code, out = self.run_main([path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)
        self.assertNotIn("someone@example.com", out)

    def test_unmarked_file(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(make_wav())
            path = f.name
        try:
            code, out = self.run_main([path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn(NO_MARK_MESSAGE, out)

    def test_malformed_mark(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(make_wav(b"{not json"))
            path = f.name
        try:
            code, _ = self.run_main([path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
