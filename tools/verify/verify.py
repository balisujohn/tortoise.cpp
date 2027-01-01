#!/usr/bin/env python3
"""Verify the provenance disclosures in a tortoise.cpp WAV file.

Usage:
    verify.py <file.wav | https://.../file.wav>

Stdlib-only, runs locally: no weights, no server, nothing is uploaded,
retained, or logged. Only the allowlisted provenance fields from
SB 1000 / CATA §22757.3(a)(1) are printed; any extra keys in a mark
are ignored, so personal information can never leak through this tool.

Two independent disclosures are checked:

* the latent TORT RIFF chunk (self-reported JSON), and
* the signed C2PA manifest in the C2PA RIFF chunk. Its JUMBF/CBOR
  structure is parsed and the ``c2pa.hash.data`` assertion is
  recomputed (SHA-256 over the file with the assertion's exclusion
  ranges removed), so a single changed audio byte is reported as a
  hash mismatch even when the TORT chunk is intact. The COSE
  signature itself is *not* verified here -- that needs a C2PA
  library -- and tortoise.cpp's self-signed root is untrusted anyway.
  Presence of a C2PA manifest alone is therefore reported as
  "present, hash checked", never as "Valid".

Exit codes: 0 = provenance found (TORT and/or C2PA, and any C2PA
data hash present verified), 1 = no provenance found, 2 = error
(unreadable file / not a RIFF WAV / malformed mark / C2PA hash
mismatch).
"""

import argparse
import hashlib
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


def _riff_chunks(data):
    """Return [(chunk_id, header_offset, payload_start, payload_end)].

    Raises ValueError if the data is not a well-formed RIFF/WAVE stream.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    chunks = []
    offset = 12
    while offset + 8 <= len(data):
        chunk_id, size = struct.unpack_from("<4sI", data, offset)
        payload_start = offset + 8
        payload_end = payload_start + size
        if payload_end > len(data):
            raise ValueError("truncated chunk %r" % chunk_id)
        chunks.append((chunk_id, offset, payload_start, payload_end))
        # Chunks are padded to an even byte boundary.
        offset = payload_end + (size & 1)
    return chunks


def find_tort_chunk(data):
    """Return the raw TORT chunk payload, or None if the WAV has none.

    Raises ValueError if the data is not a well-formed RIFF/WAVE stream.
    """
    for chunk_id, _header, start, end in _riff_chunks(data):
        if chunk_id == b"TORT":
            return data[start:end]
    return None


def find_c2pa_chunk(data):
    """Return (header_offset, payload) of the C2PA chunk, or None."""
    for chunk_id, header, start, end in _riff_chunks(data):
        if chunk_id == b"C2PA":
            return (header, data[start:end])
    return None


# -- Minimal CBOR decoder (definite and indefinite lengths) -------------

class _CborError(ValueError):
    pass


def _decode_cbor(data, offset=0):
    """Decode one CBOR item; return (value, next_offset).

    Maps decode to dicts, arrays to lists, tags to ("tag", n, value).
    Raises _CborError on truncated or unsupported input.
    """
    if offset >= len(data):
        raise _CborError("truncated CBOR")
    initial = data[offset]
    offset += 1
    major, info = initial >> 5, initial & 0x1F

    def read_arg():
        nonlocal offset
        if info < 24:
            return info
        if info == 24:
            if offset + 1 > len(data):
                raise _CborError("truncated CBOR argument")
            value = data[offset]
            offset += 1
            return value
        if info == 25:
            if offset + 2 > len(data):
                raise _CborError("truncated CBOR argument")
            value = struct.unpack_from(">H", data, offset)[0]
            offset += 2
            return value
        if info == 26:
            if offset + 4 > len(data):
                raise _CborError("truncated CBOR argument")
            value = struct.unpack_from(">I", data, offset)[0]
            offset += 4
            return value
        if info == 27:
            if offset + 8 > len(data):
                raise _CborError("truncated CBOR argument")
            value = struct.unpack_from(">Q", data, offset)[0]
            offset += 8
            return value
        if info == 31:
            return None  # indefinite length
        raise _CborError("reserved CBOR additional information %d" % info)

    if major == 0:
        arg = read_arg()
        if arg is None:
            raise _CborError("indefinite-length integer")
        return arg, offset
    if major == 1:
        arg = read_arg()
        if arg is None:
            raise _CborError("indefinite-length integer")
        return -1 - arg, offset
    if major in (2, 3):
        arg = read_arg()
        if arg is None:
            parts = []
            while True:
                if offset >= len(data):
                    raise _CborError("unterminated indefinite-length string")
                if data[offset] == 0xFF:
                    offset += 1
                    break
                chunk, offset = _decode_cbor(data, offset)
                if not isinstance(chunk, (bytes, str)):
                    raise _CborError("bad chunk in indefinite string")
                parts.append(chunk)
            raw = b"".join(p if isinstance(p, bytes) else p.encode() for p in parts)
            return (raw if major == 2 else raw.decode("utf-8")), offset
        if offset + arg > len(data):
            raise _CborError("truncated CBOR string")
        raw = data[offset:offset + arg]
        offset += arg
        return (raw if major == 2 else raw.decode("utf-8")), offset
    if major == 4:
        arg = read_arg()
        items = []
        if arg is None:
            while True:
                if offset >= len(data):
                    raise _CborError("unterminated indefinite-length array")
                if data[offset] == 0xFF:
                    offset += 1
                    break
                item, offset = _decode_cbor(data, offset)
                items.append(item)
        else:
            for _ in range(arg):
                item, offset = _decode_cbor(data, offset)
                items.append(item)
        return items, offset
    if major == 5:
        arg = read_arg()
        result = {}
        pairs = []
        if arg is None:
            while True:
                if offset >= len(data):
                    raise _CborError("unterminated indefinite-length map")
                if data[offset] == 0xFF:
                    offset += 1
                    break
                key, offset = _decode_cbor(data, offset)
                value, offset = _decode_cbor(data, offset)
                pairs.append((key, value))
        else:
            for _ in range(arg):
                key, offset = _decode_cbor(data, offset)
                value, offset = _decode_cbor(data, offset)
                pairs.append((key, value))
        for key, value in pairs:
            if isinstance(key, (str, int, bytes)):
                result[key] = value
        return result, offset
    if major == 6:
        tag = read_arg()
        if tag is None:
            raise _CborError("indefinite-length tag")
        value, offset = _decode_cbor(data, offset)
        return ("tag", tag, value), offset
    # major == 7: simple values / floats
    if info < 20:
        return info, offset
    if info == 20:
        return False, offset
    if info == 21:
        return True, offset
    if info == 22 or info == 23:
        return None, offset
    if info == 24:
        if offset + 1 > len(data):
            raise _CborError("truncated CBOR simple value")
        offset += 1
        return None, offset
    if info == 25:
        if offset + 2 > len(data):
            raise _CborError("truncated CBOR float")
        value = struct.unpack_from(">e", data, offset)[0]
        offset += 2
        return value, offset
    if info == 26:
        if offset + 4 > len(data):
            raise _CborError("truncated CBOR float")
        value = struct.unpack_from(">f", data, offset)[0]
        offset += 4
        return value, offset
    if info == 27:
        if offset + 8 > len(data):
            raise _CborError("truncated CBOR float")
        value = struct.unpack_from(">d", data, offset)[0]
        offset += 8
        return value, offset
    raise _CborError("unsupported CBOR simple value %d" % info)


# -- JUMBF walking --------------------------------------------------------

class _JumbfError(ValueError):
    pass


def _jumd_label(body):
    """Label from a jumd box body (16-byte UUID + label + trailer)."""
    if len(body) <= 16:
        return None
    # The byte after the UUID is a label-type tag (0x03 / 0x13); the
    # label itself is the NUL-terminated string that follows it.
    raw = body[17:].split(b"\x00", 1)[0]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _walk_jumbf(data, depth=0):
    """Return [(label, decoded_cbor)] for every cbor box, in order."""
    if depth > 16:
        raise _JumbfError("JUMBF nesting too deep")
    boxes = []
    offset = 0
    label = None
    while offset + 8 <= len(data):
        size, box_type = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            if offset + 16 > len(data):
                raise _JumbfError("truncated extended box size")
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = len(data) - offset
        if size < header or offset + size > len(data):
            raise _JumbfError("malformed JUMBF box %r" % box_type)
        body = data[offset + header:offset + size]
        if box_type == b"jumb":
            boxes.extend(_walk_jumbf(body, depth + 1))
        elif box_type == b"jumd":
            label = _jumd_label(body)
        elif box_type == b"cbor":
            try:
                value, _used = _decode_cbor(body)
            except (_CborError, UnicodeDecodeError, struct.error) as exc:
                raise _JumbfError("malformed CBOR in JUMBF box: %s" % exc)
            boxes.append((label, value))
        # Other box types are skipped.
        offset += size
    return boxes


def _allowlisted(mapping):
    """Only the FIELDS keys from a decoded dict, never extra keys."""
    if not isinstance(mapping, dict):
        return {}
    return {key: mapping[key] for key, _label in FIELDS if key in mapping}


def inspect_c2pa(data):
    """Inspect the C2PA chunk in WAV bytes.

    Returns a dict with keys:
      present (bool), hash_status ("ok"/"mismatch"/"unavailable"),
      alg, claim_generator_info, actions, provenance (allowlisted
      tortoise.provenance assertion fields), warnings (list of str).
    Raises ValueError if the chunk is present but the JUMBF is
    malformed, or if the data hash cannot be checked at all.
    """
    found = find_c2pa_chunk(data)
    if found is None:
        return {
            "present": False,
            "hash_status": "unavailable",
            "alg": None,
            "claim_generator_info": None,
            "actions": [],
            "provenance": {},
            "warnings": [],
        }
    _header, payload = found
    if len(payload) < 8 or payload[4:8] != b"jumb":
        raise ValueError("C2PA chunk present but is not a JUMBF manifest store")
    boxes = _walk_jumbf(payload)

    claim = None
    hash_assertion = None
    provenance = {}
    actions = []
    for label, value in boxes:
        if not isinstance(label, str) or not isinstance(value, dict):
            continue
        if label.startswith("c2pa.claim"):
            claim = value
        elif label == "c2pa.hash.data":
            hash_assertion = value
        elif label == "tortoise.provenance":
            provenance = _allowlisted(value)
        elif label == "c2pa.actions.v2":
            for action in value.get("actions", []) or []:
                if isinstance(action, dict) and "action" in action:
                    actions.append({
                        "action": action["action"],
                        "digitalSourceType": action.get("digitalSourceType"),
                    })
    if claim is None:
        raise ValueError("C2PA manifest contains no claim")

    generator_info = claim.get("claim_generator_info")
    if isinstance(generator_info, dict):
        generator_info = {
            key: generator_info[key]
            for key in ("name", "version") if key in generator_info
        }
    else:
        generator_info = None

    warnings = []
    if hash_assertion is None:
        hash_status, alg = "unavailable", None
        warnings.append("C2PA manifest has no c2pa.hash.data assertion; "
                        "audio integrity was not checked")
    else:
        alg = hash_assertion.get("alg")
        expected = hash_assertion.get("hash")
        exclusions = hash_assertion.get("exclusions") or []
        if alg != "sha256" or not isinstance(expected, (bytes, bytearray)) \
                or not isinstance(exclusions, list):
            hash_status = "unavailable"
            warnings.append("unsupported or malformed c2pa.hash.data "
                            "assertion; audio integrity was not checked")
        else:
            ranges = []
            valid = True
            for exclusion in exclusions:
                if not isinstance(exclusion, dict) \
                        or not isinstance(exclusion.get("start"), int) \
                        or not isinstance(exclusion.get("length"), int) \
                        or exclusion["start"] < 0 or exclusion["length"] < 0 \
                        or exclusion["start"] + exclusion["length"] > len(data):
                    valid = False
                    break
                ranges.append((exclusion["start"],
                               exclusion["start"] + exclusion["length"]))
            if not valid:
                hash_status = "unavailable"
                warnings.append("c2pa.hash.data exclusions are out of "
                                "range; audio integrity was not checked")
            else:
                ranges.sort()
                digest = hashlib.sha256()
                cursor = 0
                for start, end in ranges:
                    if start < cursor:
                        valid = False
                        break
                    digest.update(data[cursor:start])
                    cursor = end
                if not valid:
                    hash_status = "unavailable"
                    warnings.append("overlapping c2pa.hash.data exclusions; "
                                    "audio integrity was not checked")
                else:
                    digest.update(data[cursor:])
                    hash_status = ("ok" if digest.digest() == bytes(expected)
                                   else "mismatch")

    return {
        "present": True,
        "hash_status": hash_status,
        "alg": alg,
        "claim_generator_info": generator_info,
        "actions": actions,
        "provenance": provenance,
        "warnings": warnings,
    }


def inspect_bytes(data):
    """Inspect WAV bytes. Returns a dict:

      status: "found", "no_mark", "invalid" (C2PA hash mismatch),
              or "error"
      mark: allowlisted TORT fields, or None
      mark_format: raw TORT "format" value, or None
      c2pa: inspect_c2pa() result, or None if the file is not a WAV
      error: error message, or None
      warnings: list of human-readable warnings
    """
    result = {
        "status": "error",
        "mark": None,
        "mark_format": None,
        "c2pa": None,
        "error": None,
        "warnings": [],
    }
    try:
        payload = find_tort_chunk(data)
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    if payload is not None:
        try:
            raw_mark = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            result["error"] = "TORT chunk present but not valid JSON: %s" % exc
            return result
        if not isinstance(raw_mark, dict):
            result["error"] = "TORT chunk present but not a JSON object"
            return result
        result["mark"] = {key: raw_mark[key] for key, _label in FIELDS
                          if key in raw_mark}
        result["mark_format"] = raw_mark.get("format")

    try:
        result["c2pa"] = inspect_c2pa(data)
    except ValueError as exc:
        if result["mark"] is None:
            result["error"] = "C2PA manifest present but malformed: %s" % exc
            return result
        result["warnings"].append("C2PA manifest present but malformed: %s"
                                  % exc)

    if result["mark"] is None and not (result["c2pa"] or {}).get("present"):
        result["status"] = "no_mark"
        return result
    c2pa = result["c2pa"] or {}
    if c2pa.get("hash_status") == "mismatch":
        result["status"] = "invalid"
        result["error"] = ("C2PA data hash mismatch: the audio differs "
                           "from what was signed")
        result["warnings"] = list(c2pa.get("warnings", []))
        return result
    result["warnings"] = list(c2pa.get("warnings", []))
    if result["mark"] is not None and not c2pa.get("present"):
        result["warnings"].append("no C2PA manifest found; only the "
                                  "self-reported TORT chunk is present")
    if result["mark"] is not None and result["mark_format"] not in (
            None, "tortoise-provenance/1"):
        result["warnings"].append("unrecognized mark format: %r"
                                  % result["mark_format"])
    result["status"] = "found"
    return result


def _print_c2pa(c2pa):
    if not c2pa or not c2pa.get("present"):
        return
    print("  C2PA manifest: present (signature not verified; "
          "self-signed root is untrusted)")
    if c2pa.get("claim_generator_info"):
        info = c2pa["claim_generator_info"]
        print("    Generator: %s" % info.get("name", "unknown"))
        if "version" in info:
            print("    Generator version: %s" % info["version"])
    for action in c2pa.get("actions", []):
        line = "    Action: %s" % action["action"]
        if action.get("digitalSourceType"):
            line += " (%s)" % action["digitalSourceType"]
        print(line)
    for key, label in FIELDS:
        if key in c2pa.get("provenance", {}):
            print("    %s: %s" % (label, c2pa["provenance"][key]))
    if c2pa.get("hash_status") == "ok":
        print("    Data hash (%s): matches the signed audio"
              % (c2pa.get("alg") or "sha256"))
    elif c2pa.get("hash_status") == "mismatch":
        print("    Data hash: MISMATCH -- audio differs from signed audio")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify the tortoise.cpp provenance marks in a WAV file."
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

    result = inspect_bytes(raw)
    if result["status"] == "error":
        print("error: %s: %s" % (args.source, result["error"]), file=sys.stderr)
        return 2
    if result["status"] == "no_mark":
        print(NO_MARK_MESSAGE)
        return 1
    if result["status"] == "invalid":
        if result["mark"] is not None:
            print("tortoise.cpp provenance mark found in %s" % args.source)
        _print_c2pa(result["c2pa"])
        sys.stdout.flush()  # keep stdout/stderr ordering sane when piped
        print("error: %s: %s" % (args.source, result["error"]), file=sys.stderr)
        return 2

    if result["mark"] is not None:
        print("tortoise.cpp provenance mark found in %s" % args.source)
        for key, label in FIELDS:
            if key in result["mark"]:
                print("  %s: %s" % (label, result["mark"][key]))
    if result["c2pa"] and result["c2pa"].get("present"):
        _print_c2pa(result["c2pa"])
    for warning in result["warnings"]:
        print("  warning: %s" % warning)
    return 0


if __name__ == "__main__":
    sys.exit(main())
