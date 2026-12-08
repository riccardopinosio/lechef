"""Look at a trace in the browser: a local page that replays an episode step by
step, with what every layer computed (:mod:`lechef.records.trace`).

    lechef-view episode.trace.jsonl.gz          # or: python -m lechef.records.viewer ...
    lechef-view traces/                          # every trace in a folder
    lechef-view episode.trace.jsonl.gz --video episode.mp4 --port 8765 --no-open
    lechef-view episode.trace.jsonl.gz --summary             # rule by rule, in the terminal; no page
    lechef-view episode.trace.jsonl.gz --export episode.html # one file to send to someone

Serves on 127.0.0.1 only, with the standard library, and opens the page in the
browser. A trace is written by :meth:`lechef.GuidedPolicy.start_trace`
(a LIBERO session does it for one episode: ``session.run(chef, trace=...)``). The
episode's video is found from the trace (``video`` in its summary) or beside
it (the same name ending ``.mp4``) unless ``--video`` is given; frame ``i`` is
what the policy saw at step ``i``. If the port is taken the next free one is used.

The page opens on a summary, one line per rule: kept or broken, as commanded
and as measured, and where guidance and the shield acted for it
(:mod:`lechef.records.summary`); below it, the replay.

``--export`` writes the page, the trace and the video into a single HTML file
that opens without a server and without this package (:func:`export`): for a
bug report, or to show an episode to someone.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import mimetypes
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .summary import summarize, summary_text
from .trace import load_trace

PAGE = Path(__file__).with_name("viewer.html")
SUFFIXES = (".trace.jsonl", ".trace.jsonl.gz", ".jsonl", ".jsonl.gz")


def find_traces(target: Path) -> dict[str, Path]:
    """Trace files by name: ``target`` itself, or every trace under it."""
    if target.is_file():
        return {target.name: target}
    files = sorted(p for p in target.rglob("*") if p.is_file() and p.name.endswith(SUFFIXES))
    return {str(p.relative_to(target)): p for p in files}


@lru_cache(maxsize=8)
def _payload(path: Path, mtime: float) -> bytes:
    """What the page is given: the trace, and its rules one by one (``rules``: :func:`lechef.records.summary.summarize`)."""
    trace = load_trace(path)
    trace["rules"] = summarize(trace)
    return json.dumps(trace, separators=(",", ":")).encode()


EMBED_AT = "<script>"            # the page's one script: an exported page carries its data just before it
MAX_VIDEO = 60 * 2 ** 20         # bytes; a larger video is left out of an exported page


def export(trace: str | Path, out: str | Path, *, video: str | Path | None = None, with_video: bool = True) -> Path:
    """Write ``trace`` (one trace file) as a single HTML file, ``out``: the page, the trace and, unless
    ``with_video`` is false or it is over 60 MB, the episode's video, all inside. It opens from disk in a
    current browser, with no server and without this package. The same as ``lechef-view TRACE --export OUT``."""
    trace, out = Path(trace), Path(out)
    if not trace.is_file():
        raise SystemExit(f"--export takes one trace file, and {trace} is not one")
    data = {"name": trace.name, "trace": base64.b64encode(gzip.compress(_payload(trace, trace.stat().st_mtime))).decode()}
    film = video_of(trace, Path(video) if video is not None else None) if with_video else None
    if film is not None and film.stat().st_size <= MAX_VIDEO:
        data["video"] = base64.b64encode(film.read_bytes()).decode()
        data["video_type"] = mimetypes.guess_type(film.name)[0] or "video/mp4"
    page = PAGE.read_text(encoding="utf-8")
    if page.count(EMBED_AT) != 1:
        raise RuntimeError("the page has changed: export expects exactly one <script> tag in it")
    block = '<script id="embedded" type="application/json">' + json.dumps(data).replace("</", "<\\/") + "</script>\n"
    out.write_text(page.replace(EMBED_AT, block + EMBED_AT), encoding="utf-8")
    return out


def video_of(path: Path, override: Path | None) -> Path | None:
    if override is not None:
        return override
    trace = load_trace(path)
    for source in ((trace["summary"] or {}).get("final") or {}, (trace["header"] or {}).get("meta") or {}):
        v = source.get("video")
        if v:
            p = Path(v)
            p = p if p.is_absolute() else path.parent / p
            if p.is_file():
                return p
    beside = path.with_name(path.name.split(".trace.")[0].split(".jsonl")[0] + ".mp4")
    return beside if beside.is_file() else None


def handler(traces: dict[str, Path], video: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # quiet
            pass

        def _send(self, body: bytes, kind: str, status=HTTPStatus.OK, headers=()):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _trace(self, query) -> Path | None:
            name = (query.get("name") or [None])[0]
            return traces.get(name) if name is not None else None

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/traces":
                body = [{"name": n, "video": video_of(p, video) is not None} for n, p in traces.items()]
                return self._send(json.dumps(body).encode(), "application/json")
            if url.path == "/api/trace":
                path = self._trace(query)
                if path is None:
                    return self._send(b"unknown trace", "text/plain", HTTPStatus.NOT_FOUND)
                return self._send(_payload(path, path.stat().st_mtime), "application/json")
            if url.path == "/video":
                path = self._trace(query)
                v = video_of(path, video) if path is not None else None
                if v is None:
                    return self._send(b"no video", "text/plain", HTTPStatus.NOT_FOUND)
                return self._video(v)
            return self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def _video(self, v: Path):
            size = v.stat().st_size
            kind = mimetypes.guess_type(v.name)[0] or "video/mp4"
            ranged = self.headers.get("Range", "")
            if not ranged.startswith("bytes="):
                return self._send(v.read_bytes(), kind, headers=[("Accept-Ranges", "bytes")])
            first, _, last = ranged[len("bytes="):].split(",")[0].partition("-")
            start = int(first) if first else max(0, size - int(last))
            end = min(int(last), size - 1) if first and last else size - 1
            if start >= size:
                return self._send(b"", kind, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                                  [("Content-Range", f"bytes */{size}")])
            with open(v, "rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self._send(body, kind, HTTPStatus.PARTIAL_CONTENT,
                       [("Accept-Ranges", "bytes"), ("Content-Range", f"bytes {start}-{end}/{size}")])

    return Handler


def serve(target: Path, port: int = 8765, video: Path | None = None) -> ThreadingHTTPServer:
    traces = find_traces(target)
    if not traces:
        raise SystemExit(f"no trace files in {target}")
    for candidate in range(port, port + 20):                 # the port, or the next free one
        try:
            return ThreadingHTTPServer(("127.0.0.1", candidate), handler(traces, video))
        except OSError:
            continue
    raise SystemExit(f"no free port between {port} and {port + 19}")


def view(trace: str | Path, *, video: str | Path | None = None, port: int = 8765, open_browser: bool = True) -> None:
    """Look at a trace (a file, or a folder of them) in the browser: serves the page on this machine until
    interrupted (ctrl-c). The same as the ``lechef-view`` command."""
    server = serve(Path(trace), port, Path(video) if video is not None else None)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"serving {trace} at {url}  (ctrl-c to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace", type=Path, help="a trace file, or a folder of them")
    p.add_argument("--video", type=Path, default=None, help="the episode's video, if the trace does not name it")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="do not open the page in the default browser")
    p.add_argument("--open", action="store_true", help=argparse.SUPPRESS)      # accepted and ignored: it is the default
    p.add_argument("--summary", action="store_true", help="print each trace rule by rule and stop: no page")
    p.add_argument("--export", type=Path, default=None, metavar="PAGE.html",
                   help="write one trace as a single HTML file (the page, the trace and the video inside) and stop")
    p.add_argument("--no-video", action="store_true", help="with --export: leave the video out")
    args = p.parse_args(argv)
    if args.summary:
        traces = find_traces(args.trace)
        if not traces:
            raise SystemExit(f"no trace files in {args.trace}")
        for name, path in traces.items():
            print((f"== {name}\n" if len(traces) > 1 else "") + summary_text(path) + "\n")
        return
    if args.export is not None:
        out = export(args.trace, args.export, video=args.video, with_video=not args.no_video)
        print(f"wrote {out} ({out.stat().st_size / 2 ** 20:.1f} MB)")
        return
    view(args.trace, video=args.video, port=args.port, open_browser=not args.no_open)


if __name__ == "__main__":
    main()
