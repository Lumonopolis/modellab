"""The labelling page: one gold set, served on 127.0.0.1 to a person answering its questions.

Standard library only. The page (modellab/page/) asks the task's questions about each item
and posts answers here; each answer is checked against the task and appended to the set's
labels.jsonl as a new revision under a file lock. A stale page cannot replace a newer answer.

Only this machine can reach the server. It answers only requests addressed to it by name
(the Host header), so a web page elsewhere cannot reach it through DNS rebinding, and it
accepts answers only with a header that a page from another site cannot send. The page may
load nothing from elsewhere and may not be framed; media are served sandboxed, under names
made with a secret this server keeps, so an SVG or HTML file cannot act as the page.
"""

import datetime
import difflib
import fcntl
import hashlib
import hmac
import ipaddress
import json
import mimetypes
import random
import re
import secrets
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import gold

PAGE = Path(__file__).parent / "page"
_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")
_PREFIX_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_PORT = re.compile(r"[1-9]\d{0,4}")
PAGE_POLICY = ("default-src 'self'; img-src 'self'; media-src 'self'; object-src 'none'; base-uri 'none'; "
               "form-action 'none'; frame-ancestors 'none'")
MEDIA_POLICY = "sandbox; default-src 'none'"


def normalize_prefix(raw):
    """Return '' for root or '/a/b' for a validated URL path prefix."""
    if raw is None or raw in ("", "/"):
        return ""
    if not isinstance(raw, str) or raw.startswith("//"):
        raise ValueError(f"Invalid prefix {raw!r}: use path segments like /feedback or /review/v1.")
    trimmed = raw[1:] if raw.startswith("/") else raw
    if trimmed.endswith("/"):
        trimmed = trimmed[:-1]
    if not trimmed:
        raise ValueError(f"Invalid prefix {raw!r}: use path segments like /feedback or /review/v1.")
    segments = trimmed.split("/")
    for segment in segments:
        if segment in ("", ".", "..") or not _PREFIX_SEGMENT.fullmatch(segment):
            raise ValueError(f"Invalid prefix {raw!r}: segments may use letters, digits, '_', '.' or '-' only.")
    return "/" + "/".join(segments)


def normalize_host(raw):
    """Validate and case-fold an HTTP Host header value (hostname or IP, optional :port)."""
    if not isinstance(raw, str) or not raw or any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in raw):
        raise ValueError(f"Invalid host {raw!r}: use a hostname or IP (optional :port), without scheme or path.")
    port = None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            raise ValueError(f"Invalid host {raw!r}: malformed IPv6 literal.")
        addr_text, rest = raw[1:end], raw[end + 1:]
        try:
            addr = ipaddress.IPv6Address(addr_text)
        except ValueError as error:
            raise ValueError(f"Invalid host {raw!r}: {error}") from None
        if addr.scope_id is not None:
            raise ValueError(f"Invalid host {raw!r}: IPv6 zone IDs are not allowed.")
        if addr.is_unspecified:
            raise ValueError(f"Invalid host {raw!r}: unspecified address is not allowed.")
        host = f"[{addr.compressed}]"
        if rest:
            if not rest.startswith(":"):
                raise ValueError(f"Invalid host {raw!r}: unexpected text after IPv6 address.")
            port = _parse_port(rest[1:], raw)
        return f"{host}:{port}" if port else host
    if "[" in raw or "]" in raw:
        raise ValueError(f"Invalid host {raw!r}: unexpected brackets.")
    if ":" in raw:
        host_text, port_text = raw.rsplit(":", 1)
        if ":" in host_text:
            raise ValueError(f"Invalid host {raw!r}: bracket IPv6 literals.")
        port = _parse_port(port_text, raw)
    else:
        host_text = raw
    lowered = host_text.lower()
    try:
        addr = ipaddress.IPv4Address(lowered)
    except ValueError:
        if not lowered or len(lowered) > 253:
            raise ValueError(f"Invalid host {raw!r}: use a hostname or IP (optional :port).")
        labels = lowered.split(".")
        if labels[-1].isdigit() or not all(_HOST_LABEL.fullmatch(label) for label in labels):
            raise ValueError(f"Invalid host {raw!r}: use a hostname or IP (optional :port).")
        host = lowered
    else:
        if addr.is_unspecified:
            raise ValueError(f"Invalid host {raw!r}: unspecified address is not allowed.")
        host = str(addr)
    return f"{host}:{port}" if port else host


def _parse_port(text, raw):
    if not _PORT.fullmatch(text) or int(text) > 65535:
        raise ValueError(f"Invalid host {raw!r}: port must be between 1 and 65535.")
    return text


class LabelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder, labeller, port=0, *, prefix="", allow_hosts=()):
        if isinstance(allow_hosts, (str, bytes)):
            raise TypeError("allow_hosts must be an iterable of host strings, not a bare string")
        self.folder = Path(folder)
        self.labeller = labeller
        self.prefix = normalize_prefix(prefix)
        self.allow_hosts = tuple(dict.fromkeys(normalize_host(host) for host in allow_hosts))
        self.task = gold.load_task(self.folder)
        self.items = gold.read_items(self.folder / "items.jsonl")
        self.by_id = {item["id"]: item for item in self.items}
        self.secret = secrets.token_bytes(32)  # media names cannot be guessed from their paths
        self.media = {}  # token -> file, for every file an item names
        for item in self.items:
            for value in item.values():
                if (path := gold.media_path(self.folder, value)) is not None:
                    self.media[self.token(path)] = path
        self.plugins = {}  # published path -> file, for plugin page parts only
        for kind in self.task["plugins"].get("kinds", {}).values():
            self.plugins[kind["page"]] = self.folder / kind["page"]
        for file in self.task["plugins"].get("displays", {}).values():
            self.plugins[file] = self.folder / file
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}", *self.allow_hosts}

    # What the page asks for

    def task_view(self):
        questions = [{key: value for key, value in question.items() if key != "plugin_check"}
                     for question in self.task["questions"]]
        instructions = None
        if self.task["instructions"]:
            instructions = (self.folder / self.task["instructions"]).read_text()
        return {**self.task, "questions": questions, "instructions": instructions, "labeller": self.labeller,
                "plugins": sorted(self.plugins)}

    def queue(self):
        """This labeller's items, in the task's order, each with the latest answer given here."""
        newest = gold.latest(gold.read_labels(self.folder / "labels.jsonl"))
        queue = self.task["queue"]
        wanted = queue["labellers"]
        items = []
        for item in self.items:
            mine = newest.get((item["id"], self.labeller))
            others = sum(1 for (item_id, who), record in newest.items()
                         if item_id == item["id"] and who != self.labeller and not record.get("skip"))
            if mine is None and others >= wanted:
                continue  # enough other people answered it already
            items.append(self.item_view(item, mine))
        order = queue["order"]
        if order == "random":
            random.Random(f"{queue['seed']}:{self.labeller}").shuffle(items)
        elif order.startswith("field:"):
            field = order.split(":", 1)[1]
            items.sort(key=lambda view: (str(self.by_id[view["id"]].get(field, "")), view["id"]))
        return items

    def item_view(self, item, record):
        blind = self.task["queue"]["blind"]
        fields = {}
        for pane in self.task["panes"]:
            if blind and pane["target"]:
                continue  # never sent, so it cannot be seen before answering
            value = item.get(pane["field"])
            path = gold.media_path(self.folder, value)
            if path is not None:
                fields[pane["field"]] = {"url": f"{self.prefix}/media/{self.token(path)}{path.suffix.lower()}"}
            elif pane["show"] in ("image", "video", "audio"):
                fields[pane["field"]] = None  # only files the set names; never an address from elsewhere
            else:
                fields[pane["field"]] = value
            if pane["show"] == "diff":
                fields[pane["field"]] = {"diff": _diff(item.get(pane["against"]), value)}
        shuffle = self.task["queue"]["shuffle"]
        order = [pane["field"] for pane in self.task["panes"] if not (blind and pane["target"])]
        if shuffle:
            mixed = [field for field in shuffle if field in order]  # never a target that blind mode withholds
            random.Random(f"{item['id']}:{self.labeller}").shuffle(mixed)
            slots = iter(mixed)
            order = [next(slots) if field in shuffle else field for field in order]
        return {"id": item["id"], "fields": fields, "order": order,
                "revision": record["revision"] if record else 0,
                "answer": None if record is None else {"skip": True} if record.get("skip") else record["answers"]}

    def token(self, path):
        return hmac.new(self.secret, str(Path(path).resolve()).encode(), hashlib.sha256).hexdigest()[:32]

    def save(self, item_id, body):
        """Append an answer. (status, reply)."""
        if item_id not in self.by_id:
            return HTTPStatus.NOT_FOUND, {"error": f"There is no item {item_id!r}."}
        if not isinstance(body, dict) or not isinstance(body.get("revision"), int):
            return HTTPStatus.BAD_REQUEST, {"error": "The answer must name the revision it replaces."}
        record = {"item": item_id, "labeller": self.labeller}
        if body.get("skip") is True:
            record["skip"] = True
        else:
            answers = body.get("answers")
            if not isinstance(answers, dict):
                return HTTPStatus.BAD_REQUEST, {"error": "The answer must hold answers or a skip."}
            if problems := gold.check_answers(self.task, answers, self.by_id[item_id]):
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "The answer does not fit the task: " + "; ".join(problems)}
            record["answers"] = answers
        if isinstance(body.get("order"), list):
            record["order"] = [str(field) for field in body["order"]]
        path = self.folder / "labels.jsonl"
        with open(path, "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            current = gold.latest(gold.read_labels(path)).get((item_id, self.labeller))
            revision = current["revision"] if current else 0
            if body["revision"] != revision:
                return HTTPStatus.CONFLICT, {"error": "This item was answered elsewhere since this page loaded it.",
                                             "revision": revision}
            record = {**record, "revision": revision + 1,
                      "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        return HTTPStatus.OK, {"revision": record["revision"]}


class Handler(BaseHTTPRequestHandler):
    server: LabelServer

    def log_message(self, format, *args):  # quiet; errors reach the page
        pass

    def allowed(self):
        hosts = self.headers.get_all("Host")
        host = None
        if hosts and len(hosts) == 1:
            try:
                host = normalize_host(hosts[0])
            except ValueError:
                host = None
        if host not in self.server.hosts:
            message = "This host is not allowed." if self.server.allow_hosts else "This server answers only on 127.0.0.1."
            self.reply(HTTPStatus.FORBIDDEN, {"error": message})
            return False
        self.request_host = host
        return True

    def _origin_allowed(self):
        origins = self.headers.get_all("Origin")
        if origins is None:
            return True
        if len(origins) != 1:
            return False
        raw = origins[0]
        if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in raw) or "?" in raw or "#" in raw:
            return False
        parsed = urlsplit(raw)
        if (parsed.scheme not in ("http", "https") or not parsed.netloc
                or parsed.username is not None or parsed.password is not None
                or parsed.path or parsed.query or parsed.fragment):
            return False
        try:
            origin_host = normalize_host(parsed.netloc)
        except ValueError:
            return False
        default_port = "443" if parsed.scheme == "https" else "80"
        candidates = {origin_host, f"{origin_host}:{default_port}"}
        suffix = f":{default_port}"
        if origin_host.endswith(suffix):
            candidates.add(origin_host[:-len(suffix)])
        return bool(candidates & self.server.hosts)

    def _raw_path(self):
        """The request target path before query, using the raw request line so leading '//' is not collapsed."""
        words = (self.requestline or "").split()
        target = words[1] if len(words) >= 2 else self.path
        return target.split("?", 1)[0]

    def _inner_path(self, raw_path):
        """Strip the configured prefix from a raw request path, or return None if outside it."""
        if raw_path.startswith("//"):
            return None
        prefix = self.server.prefix
        if not prefix:
            return raw_path if raw_path.startswith("/") else None
        if raw_path.startswith(prefix + "/"):
            return raw_path[len(prefix):]
        return None

    def redirect(self, location):
        self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.guard_headers(PAGE_POLICY)
        self.end_headers()

    def do_GET(self):
        if self.allowed():
            self.answering(self.get)

    def do_POST(self):
        if self.allowed():
            self.answering(self.post)

    def answering(self, handle):
        """Run a handler; a failure is answered with its reason, and logged, not dropped."""
        try:
            handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser left, as it does when a video seeks elsewhere
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"The server failed: {type(error).__name__}: {error}"})

    def get(self):
        raw_path = self._raw_path()
        if self.server.prefix and raw_path == self.server.prefix:
            return self.redirect(f"{self.server.prefix}/")
        inner = self._inner_path(raw_path)
        if inner is None:
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "not found"})
        path = unquote(inner)
        if path in ("/", "/index.html"):
            return self.file(PAGE / "label.html")
        if path.startswith("/page/") and "/" not in path[6:] and ".." not in path[6:] and (PAGE / path[6:]).is_file():
            return self.file(PAGE / path[6:])
        if path.startswith("/plugins/") and path[9:] in self.server.plugins:
            return self.file(self.server.plugins[path[9:]])
        if path.startswith("/media/"):
            token = path[7:].split(".", 1)[0]
            if token in self.server.media:
                return self.file(self.server.media[token], ranged=True)
        if path == "/api/task":
            return self.reply(HTTPStatus.OK, self.server.task_view())
        if path == "/api/items":
            return self.reply(HTTPStatus.OK, {"items": self.server.queue()})
        self.reply(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def post(self):
        if (self.headers.get("X-ModelLab") != "1"
                or self.headers.get("Content-Type") != "application/json"
                or not self._origin_allowed()):
            return self.reply(HTTPStatus.FORBIDDEN, {"error": "Answers come only from the ModelLab page."})
        raw_path = self._raw_path()
        inner = self._inner_path(raw_path)
        match = re.fullmatch(r"/api/answer/([^/]+)", inner) if inner is not None else None
        if not match:
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except (ValueError, json.JSONDecodeError):
            return self.reply(HTTPStatus.BAD_REQUEST, {"error": "The answer is not JSON."})
        status, reply = self.server.save(match.group(1), body)
        self.reply(status, reply)

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.guard_headers(PAGE_POLICY)
        self.end_headers()
        self.wfile.write(body)

    def guard_headers(self, policy):
        self.send_header("Content-Security-Policy", policy)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def file(self, path, ranged=False):
        size = path.stat().st_size
        start, end = 0, size - 1
        match = _RANGE.match(self.headers.get("Range", "")) if ranged else None
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start, end = int(match.group(1)), int(match.group(2)) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if match and (match.group(1) or match.group(2)) else HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if match and (match.group(1) or match.group(2)):
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, max-age=3600" if ranged else "no-store")  # media only; a plugin may change
        self.guard_headers(PAGE_POLICY if ranged is False else MEDIA_POLICY)
        self.end_headers()
        with open(path, "rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := handle.read(min(2**20, remaining))):
                self.wfile.write(chunk)
                remaining -= len(chunk)


def _diff(before, after):
    """Lines as [["=", line] | ["-", line] | ["+", line]], from the `against` field to this one."""
    old, new = str(before or "").splitlines(), str(after or "").splitlines()
    lines = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag == "equal":
            lines += [["=", line] for line in old[i1:i2]]
        else:
            lines += [["-", line] for line in old[i1:i2]] + [["+", line] for line in new[j1:j2]]
    return lines


def serve(folder, labeller, port=0, ready=None, *, prefix="", allow_hosts=()):
    """Serve until interrupted. `ready(url)` is called once the server listens."""
    server = LabelServer(folder, labeller, port, prefix=prefix, allow_hosts=allow_hosts)
    url = f"http://127.0.0.1:{server.server_port}{server.prefix}/"
    if ready:
        ready(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
