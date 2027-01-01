#!/usr/bin/env python3
"""Local web verifier for tortoise.cpp provenance marks.

Usage:
    python3 server.py [--host 127.0.0.1] [--port 8080]

    Browser:  http://127.0.0.1:8080/            (upload a WAV or paste a URL)
    API:      POST http://127.0.0.1:8080/api/verify
              (raw WAV bytes in the request body, JSON result)
              GET  http://127.0.0.1:8080/api/verify?url=<http(s) URL>

Stdlib-only, binds to loopback by default, and processes uploads in
memory only: nothing is written to disk, no filenames or URLs are
logged, and no personal information is ever output (only the
allowlisted provenance fields from verify.inspect_bytes).
"""

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from verify import FIELDS, NO_MARK_MESSAGE, inspect_bytes

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_FEEDBACK_URL = (
    "https://github.com/balisujohn/tortoise.cpp/issues/new"
    "?template=verifier-feedback.md"
)
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def validate_bind(host, allow_remote):
    """Loopback only unless --allow-remote is given explicitly."""
    if host in LOOPBACK_HOSTS or host.startswith("127."):
        return
    if not allow_remote:
        raise ValueError(
            "refusing to bind non-loopback host %r without --allow-remote" % host
        )


def fetch_url_capped(url, max_bytes, timeout=30):
    """Fetch a http(s) URL into memory, refusing oversize responses."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    with urllib.request.urlopen(url, timeout=timeout) as response:
        chunks = []
        total = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("response exceeds size limit")
            chunks.append(chunk)
    return b"".join(chunks)


def parse_multipart(body, content_type):
    """Minimal multipart/form-data parser (binary-safe, no disk).

    Returns {field_name: (filename_or_None, bytes)}. Text fields are
    decoded as UTF-8 with replacement; file parts stay as bytes.
    """
    match = re.search(r'boundary=("[^"]+"|[^;]+)', content_type)
    if not match:
        raise ValueError("missing multipart boundary")
    boundary = match.group(1).strip('"').encode("utf-8")
    parts = {}
    for raw_part in body.split(b"--" + boundary):
        part = raw_part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        if part.endswith(b"--"):
            part = part[:-2].rstrip(b"\r\n")
        header_blob, sep, content = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = ""
        for line in header_blob.decode("latin-1").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disposition = line.split(":", 1)[1].strip()
        name_match = re.search(r'name="([^"]*)"', disposition)
        if not name_match:
            continue
        filename_match = re.search(r'filename="([^"]*)"', disposition)
        filename = filename_match.group(1) if filename_match else None
        if filename is None:
            parts[name_match.group(1)] = (None, content.decode("utf-8", "replace"))
        else:
            parts[name_match.group(1)] = (filename, content)
    return parts


def _page(body, feedback_url):
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>tortoise.cpp provenance verifier</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:42em;"
        "margin:2em auto;padding:0 1em}table{border-collapse:collapse}"
        "th,td{border:1px solid #888;padding:.3em .6em;text-align:left}"
        "</style></head><body>\n" + body + "\n"
        '<p>Report verifier problems: <a href="'
        + html.escape(feedback_url)
        + '">pre-filled feedback issue</a>. '
        "Please do not attach files containing personal information.</p>\n"
        "<p>This verifier runs locally on your machine. Files are "
        "processed in memory only and are not saved or sent anywhere.</p>"
        "</body></html>"
    )


def _index_page(feedback_url):
    body = (
        "<h1>tortoise.cpp provenance verifier</h1>"
        "<p>Upload a WAV file, or paste a URL to one. Only the provenance "
        "mark is reported; the audio is not played, saved, or logged.</p>"
        '<form method="post" action="/verify" enctype="multipart/form-data">'
        '<p><label>File: <input type="file" name="file" accept=".wav,audio/wav"></label></p>'
        '<p><label>or URL: <input type="url" name="url" size="50"></label></p>'
        '<p><button type="submit">Verify</button></p>'
        "</form>"
    )
    return _page(body, feedback_url)


def _c2pa_rows(c2pa):
    if not c2pa or not c2pa.get("present"):
        return ""
    rows = []
    info = c2pa.get("claim_generator_info") or {}
    if info.get("name"):
        rows.append(("C2PA generator", info["name"]))
    if info.get("version"):
        rows.append(("C2PA generator version", info["version"]))
    for action in c2pa.get("actions", []):
        rows.append(("C2PA action", action["action"]))
    for key, label in FIELDS:
        if key in c2pa.get("provenance", {}):
            rows.append(("C2PA " + label, c2pa["provenance"][key]))
    if c2pa.get("hash_status") == "ok":
        rows.append(("C2PA data hash", "matches the signed audio"))
    elif c2pa.get("hash_status") == "mismatch":
        rows.append(("C2PA data hash",
                     "MISMATCH -- audio differs from signed audio"))
    return "".join(
        "<tr><th>%s</th><td>%s</td></tr>" % (html.escape(k), html.escape(str(v)))
        for k, v in rows
    )


def _result_page(result, feedback_url):
    status = result["status"]
    if status == "found":
        rows = "".join(
            "<tr><th>%s</th><td>%s</td></tr>"
            % (html.escape(label), html.escape(str(result["mark"][key])))
            for key, label in FIELDS
            if result["mark"] and key in result["mark"]
        )
        body = (
            "<h1>Provenance mark found</h1>"
            "<p>This mark is self-reported metadata embedded in the file; "
            "its presence does not prove who created the audio.</p>"
            "<table>%s%s</table>"
            % (rows, _c2pa_rows(result["c2pa"]))
        )
    elif status == "invalid":
        body = (
            "<h1>C2PA data hash mismatch</h1>"
            "<p>The audio differs from what was signed. This file should "
            "not be trusted as unedited.</p><table>%s</table>"
            % _c2pa_rows(result["c2pa"])
        )
    elif status == "no_mark":
        body = "<h1>No mark found</h1><p>%s</p>" % html.escape(NO_MARK_MESSAGE)
    else:
        body = (
            "<h1>Could not verify</h1><p>%s</p>"
            % html.escape(result["error"] or "The input was not a readable WAV file.")
        )
    for warning in result.get("warnings", []):
        body += "<p><strong>Warning:</strong> %s</p>" % html.escape(warning)
    return _page(body, feedback_url)


def _json_result(result):
    if result["status"] == "found":
        return {
            "found": True,
            "mark": result["mark"],
            "c2pa": {
                "present": bool((result["c2pa"] or {}).get("present")),
                "hash_status": (result["c2pa"] or {}).get("hash_status"),
                "claim_generator_info": (result["c2pa"] or {}).get(
                    "claim_generator_info"),
                "actions": (result["c2pa"] or {}).get("actions", []),
                "provenance": (result["c2pa"] or {}).get("provenance", {}),
            },
            "warnings": result.get("warnings", []),
        }
    if result["status"] == "invalid":
        return {
            "found": False,
            "invalid": True,
            "mark": result["mark"],
            "c2pa": {
                "present": True,
                "hash_status": "mismatch",
                "provenance": (result["c2pa"] or {}).get("provenance", {}),
            },
            "error": result["error"],
            "warnings": result.get("warnings", []),
        }
    if result["status"] == "no_mark":
        return {"found": False, "message": NO_MARK_MESSAGE}
    return {"found": False, "error": result["error"] or "unreadable input"}


def make_handler(max_bytes, feedback_url, verbose=False):
    class VerifierHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tortoise-verify/1.0"

        # -- plumbing -----------------------------------------------------
        def log_message(self, fmt, *args):
            if verbose:
                # Path only: never log query strings or filenames.
                path = urllib.parse.urlparse(self.path).path
                sys.stderr.write(
                    "%s - %s %s\n" % (self.address_string(), fmt % args, path)
                )

        def _send(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "base-uri 'none'; form-action 'self'",
            )
            self.end_headers()
            self.wfile.write(payload)

        def _send_html(self, status, page):
            self._send(status, page.encode("utf-8"), "text/html; charset=utf-8")

        def _send_json(self, status, obj):
            self._send(
                status, json.dumps(obj).encode("utf-8"), "application/json"
            )

        def _read_body(self):
            """Return (body, error_status, error_message)."""
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return None, 400, "missing or invalid Content-Length"
            if length < 0:
                return None, 400, "invalid Content-Length"
            if length > max_bytes:
                self.send_response(413)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return None, 413, "request body exceeds size limit"
            return self.rfile.read(length), None, None

        def _inspect_and_answer(self, data, as_json):
            result = inspect_bytes(data)
            bad = result["status"] in ("error", "invalid")
            if as_json:
                self._send_json(400 if bad else 200, _json_result(result))
            else:
                self._send_html(400 if bad else 200,
                                _result_page(result, feedback_url))

        # -- routes -------------------------------------------------------
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self._send_html(200, _index_page(feedback_url))
                return
            if parsed.path == "/api/verify":
                query = urllib.parse.parse_qs(parsed.query)
                url = (query.get("url") or [""])[0]
                if not url:
                    self._send_json(400, {"found": False,
                                          "error": "missing ?url= parameter"})
                    return
                try:
                    data = fetch_url_capped(url, max_bytes)
                except (OSError, urllib.error.URLError, ValueError) as exc:
                    self._send_json(400, {"found": False,
                                          "error": "could not fetch URL: %s" % exc})
                    return
                self._inspect_and_answer(data, as_json=True)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/api/verify":
                body, err_status, err_msg = self._read_body()
                if body is None:
                    if err_status != 413:
                        self._send_json(err_status, {"found": False, "error": err_msg})
                    return
                self._inspect_and_answer(body, as_json=True)
                return
            if self.path == "/verify":
                body, err_status, err_msg = self._read_body()
                if body is None:
                    if err_status != 413:
                        self._send_html(400, _result_page(
                            {"status": "error", "mark": None,
                             "mark_format": None, "c2pa": None,
                             "error": err_msg, "warnings": []},
                            feedback_url))
                    return
                content_type = self.headers.get("Content-Type", "")
                if not content_type.startswith("multipart/form-data"):
                    self._send_html(400, _result_page(
                        {"status": "error", "mark": None,
                         "mark_format": None, "c2pa": None,
                         "error": "expected multipart/form-data upload",
                         "warnings": []},
                        feedback_url))
                    return
                try:
                    fields = parse_multipart(body, content_type)
                except ValueError as exc:
                    self._send_html(400, _result_page(
                        {"status": "error", "mark": None,
                         "mark_format": None, "c2pa": None,
                         "error": "malformed upload: %s" % exc,
                         "warnings": []}, feedback_url))
                    return
                file_field = fields.get("file")
                if file_field and file_field[1]:
                    self._inspect_and_answer(file_field[1], as_json=False)
                    return
                url_field = fields.get("url")
                url = url_field[1].strip() if url_field and url_field[0] is None else ""
                if url:
                    try:
                        data = fetch_url_capped(url, max_bytes)
                    except (OSError, urllib.error.URLError, ValueError) as exc:
                        self._send_html(400, _result_page(
                            {"status": "error", "mark": None,
                             "mark_format": None, "c2pa": None,
                             "error": "could not fetch URL: %s" % exc,
                             "warnings": []}, feedback_url))
                        return
                    self._inspect_and_answer(data, as_json=False)
                    return
                self._send_html(400, _result_page(
                    {"status": "error", "mark": None,
                     "mark_format": None, "c2pa": None,
                     "error": "Choose a WAV file or enter a URL.",
                     "warnings": []}, feedback_url))
                return
            self._send_json(404, {"error": "not found"})

    return VerifierHandler


def create_server(host, port, max_bytes=DEFAULT_MAX_BYTES,
                  feedback_url=DEFAULT_FEEDBACK_URL, verbose=False,
                  allow_remote=False):
    validate_bind(host, allow_remote)
    server = ThreadingHTTPServer(
        (host, port),
        make_handler(max_bytes, feedback_url, verbose=verbose),
    )
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Local web verifier for tortoise.cpp provenance marks."
    )
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="bind address (loopback only unless --allow-remote)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
                        help="maximum upload / fetched size in bytes")
    parser.add_argument("--feedback-url", default=DEFAULT_FEEDBACK_URL)
    parser.add_argument("--allow-remote", action="store_true",
                        help="allow binding a non-loopback address")
    parser.add_argument("--verbose", action="store_true",
                        help="log requests (paths only, never query strings)")
    args = parser.parse_args(argv)

    try:
        validate_bind(args.host, args.allow_remote)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.max_bytes, args.feedback_url, verbose=args.verbose),
    )
    server.daemon_threads = True
    print(
        "tortoise.cpp provenance verifier: http://%s:%d/ "
        "(loopback-only unless --allow-remote; files processed in memory "
        "only, nothing saved or logged)" % (args.host, args.port)
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
