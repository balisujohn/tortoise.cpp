#!/usr/bin/env python3
"""Verify the latent provenance disclosure in a tortoise.cpp WAV file.

Usage:
    verify.py <file.wav | https://.../file.wav>

Stdlib-only, runs locally: no weights, no server, nothing is uploaded,
retained, or logged. Only the allowlisted provenance fields from
SB 1000 / CATA §22757.3(a)(1) are printed; any extra keys in the mark
are ignored, so personal information can never leak through this tool.

Exit codes: 0 = mark found and parsed, 1 = no tortoise.cpp mark found,
2 = error (unreadable file / not a RIFF WAV / malformed mark).
"""

import argparse
import json
import struct
import sys
import urllib.error
import urllib.request

# §22757.3(a)(1) fields, in display order. Anything else in the chunk
# (e.g. a stray personal-data key) is deliberately not printed.
FIELDS = [
    ("provider", "Provider"),
    ("provider_url", "Provider URL"),
    ("system", "System"),
    ("version", "Version"),
    ("created_at", "Created"),
    ("id", "Unique ID"),
    ("action", "Action"),
    ("assistive_technology", "Assistive technology"),
]

NO_MARK_MESSAGE = (
    "No tortoise.cpp provenance mark found. This does not establish that "
    "the audio is not AI-generated: a mark can be stripped, and files "
    "made by other tools carry a different (or no) mark."
)


def load_bytes(source):
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=30) as response:
            return response.read()
    with open(source, "rb") as handle:
        return handle.read()


def find_tort_chunk(data):
    """Return the raw TORT chunk payload, or None if the WAV has none.

    Raises ValueError if the data is not a well-formed RIFF/WAVE stream.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    offset = 12
    while offset + 8 <= len(data):
        chunk_id, size = struct.unpack_from("<4sI", data, offset)
        payload_start = offset + 8
        payload_end = payload_start + size
        if payload_end > len(data):
            raise ValueError("truncated chunk %r" % chunk_id)
        if chunk_id == b"TORT":
            return data[payload_start:payload_end]
        # Chunks are padded to an even byte boundary.
        offset = payload_end + (size & 1)
    return None


def inspect_bytes(data):
    """Inspect WAV bytes. Returns (status, mark, error, mark_format).

    status is "found", "no_mark", or "error". mark contains only the
    allowlisted FIELDS (never extra keys from the chunk). mark_format is
    the raw "format" value from the chunk, or None.
    """
    try:
        payload = find_tort_chunk(data)
    except ValueError as exc:
        return ("error", None, str(exc), None)
    if payload is None:
        return ("no_mark", None, None, None)
    try:
        raw_mark = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ("error", None, "TORT chunk present but not valid JSON: %s" % exc, None)
    if not isinstance(raw_mark, dict):
        return ("error", None, "TORT chunk present but not a JSON object", None)
    mark = {key: raw_mark[key] for key, _label in FIELDS if key in raw_mark}
    return ("found", mark, None, raw_mark.get("format"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify the tortoise.cpp provenance mark in a WAV file."
    )
    parser.add_argument("source", nargs="?",
                        help="WAV file path or http(s) URL")
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="print where to report problems with this verifier",
    )
    args = parser.parse_args(argv)

    if args.feedback:
        print(
            "Report verifier problems with a pre-filled GitHub issue:\n"
            "  https://github.com/balisujohn/tortoise.cpp/issues/new"
            "?template=verifier-feedback.md\n"
            "Please do not attach files containing personal information."
        )
        return 0

    if not args.source:
        parser.error("a file path or URL is required (or use --feedback)")
    try:
        raw = load_bytes(args.source)
    except (OSError, urllib.error.URLError) as exc:
        print("error: could not read %s: %s" % (args.source, exc), file=sys.stderr)
        return 2

    status, mark, error, mark_format = inspect_bytes(raw)
    if status == "error":
        print("error: %s: %s" % (args.source, error), file=sys.stderr)
        return 2
    if status == "no_mark":
        print(NO_MARK_MESSAGE)
        return 1

    print("tortoise.cpp provenance mark found in %s" % args.source)
    for key, label in FIELDS:
        if key in mark:
            print("  %s: %s" % (label, mark[key]))
    if mark_format not in (None, "tortoise-provenance/1"):
        print("  (unrecognized mark format: %r)" % mark_format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
