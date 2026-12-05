"""Read safetensors checkpoints from a local directory or a Hugging Face repo (via HTTP range requests)."""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import struct
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass

HF = "https://huggingface.co"
SMALL_FILE = 64 << 20  # files above this are not hashed for the file comparison


@dataclass(frozen=True)
class TensorInfo:
    file: str
    dtype: str
    shape: tuple
    start: int  # absolute byte offset in the file
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


def git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def readn(f, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise IOError(f"short read: wanted {n}, got {len(buf)}")
        buf += chunk
    return bytes(buf)


class Source:
    label: str

    def __init__(self):
        self._headers = None

    # --- to implement -------------------------------------------------------
    def file_names(self) -> list[str]: ...
    def open_range(self, file: str, start: int, end: int): ...  # file-like, read() up to end
    def digest(self, file: str, kind: str) -> str | None: ...  # kind: "git_oid" | "sha256"

    # --- shared -------------------------------------------------------------
    def read(self, file: str, start: int, n: int) -> bytes:
        for attempt in range(8):
            try:
                with self.open_range(file, start, start + n) as f:
                    return readn(f, n)
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(2 * (attempt + 1))

    def read_parallel(self, file: str, start: int, n: int, parts: int = 8) -> bytearray:
        buf = bytearray(n)
        step = max(1, -(-n // parts))

        def get(i):
            a = i * step
            b = min(n, a + step)
            if a < b:
                buf[a:b] = self.read(file, start + a, b - a)

        with cf.ThreadPoolExecutor(parts) as ex:
            list(ex.map(get, range(parts)))
        return buf

    def shard_files(self) -> list[str]:
        names = self.file_names()
        if "model.safetensors.index.json" in names:
            idx = json.loads(self.read_small("model.safetensors.index.json"))
            return sorted(set(idx["weight_map"].values()))
        return sorted(n for n in names if n.endswith(".safetensors"))

    def read_small(self, file: str) -> bytes:
        with self.open_range(file, 0, None) as f:
            return f.read()

    def headers(self) -> dict[str, TensorInfo]:
        if self._headers is None:
            def one(f):
                n = struct.unpack("<Q", self.read(f, 0, 8))[0]
                h = json.loads(self.read(f, 8, n))
                base = 8 + n
                return {
                    k: TensorInfo(f, t["dtype"], tuple(t["shape"]), base + t["data_offsets"][0], base + t["data_offsets"][1])
                    for k, t in h.items()
                    if k != "__metadata__"
                }

            out = {}
            with cf.ThreadPoolExecutor(8) as ex:
                for part in ex.map(one, self.shard_files()):
                    dup = out.keys() & part.keys()
                    if dup:
                        raise ValueError(f"{self.label}: tensor stored in two shards: {sorted(dup)[:3]}")
                    out.update(part)
            self._headers = out
        return self._headers


class HubSource(Source):
    def __init__(self, repo: str, revision: str = "main", token: str | None = None):
        super().__init__()
        self.repo = repo
        self.token = token
        rev = urllib.parse.quote(revision, safe="")
        info = json.loads(self._get(f"{HF}/api/models/{repo}/revision/{rev}?blobs=true").read())
        self.sha = info["sha"]
        self.label = f"{repo}@{self.sha[:12]}"
        self._files = {
            s["rfilename"]: {"size": s.get("size"), "git_oid": s.get("blobId"), "sha256": (s.get("lfs") or {}).get("sha256")}
            for s in info["siblings"]
        }

    def _get(self, url: str, headers: dict | None = None):
        req = urllib.request.Request(url, headers=headers or {})
        if self.token:
            # unredirected: the token goes to huggingface.co only, never to the CDN the file redirects to
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return urllib.request.urlopen(req, timeout=120)

    def file_names(self):
        return list(self._files)

    def url(self, file: str) -> str:
        return f"{HF}/{self.repo}/resolve/{self.sha}/{urllib.parse.quote(file)}"

    def open_range(self, file, start, end):
        if end is None:
            return self._get(self.url(file))
        resp = self._get(self.url(file), {"Range": f"bytes={start}-{end - 1}"})
        if resp.status != 206:
            resp.close()
            raise IOError(f"range request not honoured for {file} (HTTP {resp.status})")
        return resp

    def digest(self, file, kind):
        meta = self._files.get(file)
        if meta is None:
            return None
        if kind == "git_oid":
            return meta["git_oid"]
        if meta["sha256"]:
            return meta["sha256"]
        if (meta["size"] or 0) <= SMALL_FILE:
            return hashlib.sha256(self.read_small(file)).hexdigest()
        return None

    def is_lfs(self, file):
        return bool((self._files.get(file) or {}).get("sha256"))


class _Window:
    """A local file opened at [start, end)."""

    def __init__(self, path, start, end):
        self.f = open(path, "rb")
        self.f.seek(start)
        self.left = None if end is None else end - start

    def read(self, n=-1):
        if self.left is not None:
            n = self.left if n < 0 else min(n, self.left)
        data = self.f.read(n)
        if self.left is not None:
            self.left -= len(data)
        return data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()


class LocalSource(Source):
    def __init__(self, root: str):
        super().__init__()
        self.root = os.path.abspath(root)
        self.label = self.root
        self._digests = {}

    def file_names(self):
        out = []
        for d, dirs, files in os.walk(self.root):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            out += [os.path.relpath(os.path.join(d, f), self.root) for f in files]
        return out

    def open_range(self, file, start, end):
        return _Window(os.path.join(self.root, file), start, end)

    def digest(self, file, kind):
        path = os.path.join(self.root, file)
        if not os.path.isfile(path) or os.path.getsize(path) > SMALL_FILE:
            return None
        key = (file, kind)
        if key not in self._digests:
            data = open(path, "rb").read()
            self._digests[key] = git_blob_oid(data) if kind == "git_oid" else hashlib.sha256(data).hexdigest()
        return self._digests[key]

    def is_lfs(self, file):
        return False


def open_source(spec: str, token: str | None = None) -> Source:
    """A local directory, or a Hub repo as ``org/name`` or ``org/name@revision``."""
    if os.path.isdir(os.path.expanduser(spec)):
        return LocalSource(os.path.expanduser(spec))
    repo, _, rev = spec.partition("@")
    if repo.count("/") != 1:
        raise SystemExit(f"not a directory or a Hub repo id: {spec}")
    return HubSource(repo, rev or "main", token or os.environ.get("HF_TOKEN"))
