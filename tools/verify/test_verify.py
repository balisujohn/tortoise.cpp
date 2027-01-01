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
from verify import (  # noqa: E402
    find_c2pa_chunk,
    find_tort_chunk,
    inspect_bytes,
    main,
    NO_MARK_MESSAGE,
)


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
        from contextlib import redirect_stderr
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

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

    def test_tort_only_warns_about_missing_c2pa(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(make_wav(MARK))
            path = f.name
        try:
            code, out = self.run_main([path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)
        self.assertIn("no C2PA manifest", out)

    def run_main_bytes(self, data):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            return self.run_main([path])
        finally:
            os.unlink(path)

    def test_c2pa_only_valid(self):
        # No TORT chunk at all: the C2PA manifest alone must be
        # reported, with its provenance fields and a verified hash.
        code, out = self.run_main_bytes(make_c2pa_wav(mark=None))
        self.assertEqual(code, 0)
        self.assertIn("C2PA manifest: present", out)
        self.assertIn("John Balis (balisujohn)", out)
        self.assertIn("Data hash (sha256): matches the signed audio", out)

    def test_tampered_audio_fails_hash(self):
        # One audio byte changed, TORT untouched: the old TORT-only
        # verifier said "mark found"; the C2PA hash must catch this.
        data = bytearray(make_c2pa_wav(MARK))
        data[data.index(b"data") + 12] ^= 0xFF  # inside the audio samples
        code, out = self.run_main_bytes(bytes(data))
        self.assertEqual(code, 2)
        self.assertIn("hash mismatch", out.lower())

    def test_malformed_c2pa_without_tort_is_error(self):
        code, _ = self.run_main_bytes(
            make_c2pa_wav(None, c2pa_payload=b"junk"))
        self.assertEqual(code, 2)


class C2paParsingTests(unittest.TestCase):
    def test_find_c2pa_chunk(self):
        self.assertIsNone(find_c2pa_chunk(make_wav(MARK)))
        header, payload = find_c2pa_chunk(make_c2pa_wav(MARK))
        self.assertEqual(payload[4:8], b"jumb")  # size prefix, then type

    def test_inspect_c2pa_hash_ok(self):
        result = inspect_bytes(make_c2pa_wav(MARK))
        self.assertEqual(result["status"], "found")
        self.assertTrue(result["c2pa"]["present"])
        self.assertEqual(result["c2pa"]["hash_status"], "ok")
        self.assertEqual(result["c2pa"]["claim_generator_info"]["name"],
                         "tortoise.cpp")

    def test_cbor_decoder_round_trip(self):
        from verify import _decode_cbor
        encoded = _encode_cbor(
            {"name": "tortoise.cpp", "count": 3, "ok": True,
             "blob": b"\x01\x02", "items": ["a", 1, None]})
        value, used = _decode_cbor(encoded)
        self.assertEqual(used, len(encoded))
        self.assertEqual(value, {"name": "tortoise.cpp", "count": 3,
                                 "ok": True, "blob": b"\x01\x02",
                                 "items": ["a", 1, None]})


# -- Synthetic C2PA-signed WAVs (no model, no signing keys needed) --------

def _encode_cbor(value):
    if value is None:
        return b"\xf6"
    if value is True:
        return b"\xf5"
    if value is False:
        return b"\xf4"
    if isinstance(value, int):
        if value >= 0:
            major, arg = 0, value
        else:
            major, arg = 1, -1 - value
    elif isinstance(value, (bytes, bytearray)):
        major, arg = 2, len(value)
    elif isinstance(value, str):
        major, arg = 3, len(value.encode("utf-8"))
    elif isinstance(value, list):
        major, arg = 4, len(value)
    elif isinstance(value, dict):
        major, arg = 5, len(value)
    else:
        raise TypeError(value)
    if arg < 24:
        head = bytes([(major << 5) | arg])
    elif arg < 256:
        head = bytes([(major << 5) | 24, arg])
    elif arg < 65536:
        head = bytes([(major << 5) | 25]) + struct.pack(">H", arg)
    else:
        head = bytes([(major << 5) | 26]) + struct.pack(">I", arg)
    if isinstance(value, int):
        return head
    if isinstance(value, (bytes, bytearray)):
        return head + bytes(value)
    if isinstance(value, str):
        return head + value.encode("utf-8")
    if isinstance(value, list):
        return head + b"".join(_encode_cbor(v) for v in value)
    return head + b"".join(_encode_cbor(k) + _encode_cbor(v)
                           for k, v in value.items())


def _box(box_type, body):
    return struct.pack(">I4s", 8 + len(body), box_type) + body


def _jumd(uuid, label):
    # 0x03 is the label-type tag byte the real signer writes.
    return _box(b"jumd", uuid + b"\x03" + label.encode() + b"\x00")


def _assertion(label, value):
    # cbor assertion: jumd with a trailing "c2sh" descriptor like the
    # real signer writes (the verifier ignores it).
    uuid = bytes.fromhex("63626f7200110010800000aa00389b71")
    return _box(b"jumb",
                _jumd(uuid, label) + _box(b"cbor", _encode_cbor(value)))


def make_c2pa_wav(mark=None, c2pa_payload=None):
    """WAV with an optional TORT chunk and a synthetic C2PA manifest
    whose dataHash correctly covers the file up to the C2PA chunk."""
    import hashlib
    samples = struct.pack("<3f", 0.0, 0.5, -0.5)
    fmt = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if mark is not None:
        raw = mark if isinstance(mark, bytes) else json.dumps(mark).encode()
        chunks += b"TORT" + struct.pack("<I", len(raw)) + raw
        if len(raw) % 2:
            chunks += b"\x00"
    chunks += b"data" + struct.pack("<I", len(samples)) + samples
    base = b"RIFF" + struct.pack("<I", 0) + b"WAVE" + chunks
    c2pa_start = len(base)
    if c2pa_payload is None:
        def build_payload(digest, exclusion_length):
            hash_assertion = {
                "exclusions": [{"start": c2pa_start,
                                "length": exclusion_length}],
                "name": "jumbf manifest",
                "alg": "sha256",
                "hash": digest,
                "pad": b"\x00" * 8,
            }
            assertions = _box(
                b"jumb",
                _jumd(bytes.fromhex("6332617300110010800000aa00389b71"),
                      "c2pa.assertions")
                + _assertion("tortoise.provenance", {
                    "provider": "John Balis (balisujohn)",
                    "provider_url": "https://github.com/balisujohn",
                    "created_at": "2026-12-30T14:27:00Z",
                    "id": "123e4567-e89b-42d3-a456-426614174000",
                    "action": "created",
                    "assistive_technology": False,
                })
                + _assertion("c2pa.actions.v2", {
                    "actions": [{
                        "action": "c2pa.created",
                        "softwareAgent": "tortoise.cpp 0.1.0+81110c2",
                        "digitalSourceType":
                            "http://cv.iptc.org/newscodes/digitalsourcetype/"
                            "trainedAlgorithmicMedia",
                    }],
                    "allActionsIncluded": True,
                })
                + _assertion("c2pa.hash.data", hash_assertion))
            claim = _box(
                b"jumb",
                _jumd(bytes.fromhex("6332636c00110010800000aa00389b71"),
                      "c2pa.claim.v2")
                + _box(b"cbor", _encode_cbor({
                    "instanceID": "xmp.iid:test",
                    "claim_generator_info": {
                        "name": "tortoise.cpp",
                        "version": "0.1.0+81110c2",
                    },
                })))
            return _box(
                b"jumb",
                _jumd(bytes.fromhex("6332706100110010800000aa00389b71"),
                      "c2pa")
                + _box(
                    b"jumb",
                    _jumd(bytes.fromhex("63326d6100110010800000aa00389b71"),
                          "urn:c2pa:test")
                    + assertions + claim))

        # The hash covers the prefix with its final RIFF size, and the
        # exclusion length depends on the payload length, so iterate
        # until both are stable (the hash itself is fixed-length).
        exclusion_length = 8
        payload_length = 0
        for _ in range(4):
            total = c2pa_start + 8 + payload_length + (payload_length & 1)
            prefix = base[:4] + struct.pack("<I", total - 8) + base[8:]
            # The verifier hashes everything outside the exclusion
            # range, including a RIFF pad byte after an odd-sized
            # C2PA payload.
            digest = hashlib.sha256(
                prefix + (b"\x00" if payload_length & 1 else b"")).digest()
            c2pa_payload = build_payload(digest, exclusion_length)
            if exclusion_length == 8 + len(c2pa_payload) \
                    and payload_length == len(c2pa_payload):
                break
            exclusion_length = 8 + len(c2pa_payload)
            payload_length = len(c2pa_payload)
    total = c2pa_start + 8 + len(c2pa_payload) + (len(c2pa_payload) & 1)
    result = base[:4] + struct.pack("<I", total - 8) + base[8:] \
        + b"C2PA" + struct.pack("<I", len(c2pa_payload)) + c2pa_payload
    if len(c2pa_payload) % 2:
        result += b"\x00"
    return result


if __name__ == "__main__":
    unittest.main()
