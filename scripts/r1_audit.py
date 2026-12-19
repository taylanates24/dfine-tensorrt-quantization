"""R1: audit of everything a push would publish: every blob reachable from the local branches (and tags), the whole
history, files that were added and deleted later included. Reads git objects only; changes nothing.

  python scripts/r1_audit.py [--out data/r1_audit.json]

Checks:
  size      blobs over 1 MiB
  binary    weight, engine, ONNX, array, archive, image and cache files by extension, and every other non-text blob
  personal  home folder paths, Windows user paths, the user and machine name, e-mail addresses in file contents
  secrets   key- and token-like strings, "password = ..." style assignments, private key headers
  local     the regular expressions of data/r1_audit_words.txt, one per line, a file outside git
  authors   author and committer names and e-mail addresses of every commit
Each hit lists the paths it occurs in and the first commit (by date) that added it.
The output quotes personal strings with their context, so it goes to data/, outside git.
"""

import argparse
import collections
import getpass
import hashlib
import json
import re
import socket
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS, CACHE = ROOT / "data" / "r1_audit_words.txt", ROOT / "data" / "r1_audit_cache.json"
BINARY_EXT = re.compile(r"\.(pt|pth|ckpt|onnx|engine|plan|trt|npy|npz|safetensors|bin|h5|pkl|pickle|zip|tar|gz|7z|jpg|jpeg|png|bmp|mp4|avi|cache|tflite|pb)$", re.I)


def git(*a, inp=None):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=inp is None or isinstance(inp, str), input=inp, check=True).stdout


def patterns():
    user, host = getpass.getuser(), socket.gethostname()
    return {
        "personal": [re.compile(r"/home/[A-Za-z0-9_.-]+"), re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9_.-]+", re.I),
                     re.compile(rf"\b{re.escape(user)}\b", re.I), re.compile(rf"\b{re.escape(host)}\b", re.I),
                     re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")],
        "secrets": [re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|xox[bp]-[A-Za-z0-9-]{10,})"),
                    re.compile(r"(api[_-]?key|access[_-]?token|auth[_-]?token|passw(or)?d|secret)\s*[:=]\s*['\"]?[^\s'\"]{6,}", re.I),
                    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")],
        "local": [re.compile(x, re.I) for x in (WORDS.read_text().split("\n") if WORDS.exists() else []) if x],
    }


def scan(shas):
    """sha -> [binary content, [[check, match, context], ...]] (at most 3 contexts per match)."""
    pats, out = patterns(), {}
    cat = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for sha in shas:
        cat.stdin.write((sha + "\n").encode())
        cat.stdin.flush()
        data = cat.stdout.read(int(cat.stdout.readline().split()[2]))
        cat.stdout.read(1)
        if b"\0" in data[:8000]:
            out[sha] = [True, []]
            continue
        text, found, seen = data.decode("utf-8", "replace"), [], collections.Counter()
        for k, rxs in pats.items():
            for rx in rxs:
                for m in rx.finditer(text):
                    v = m.group(0)[:80]
                    seen[(k, v)] += 1
                    if seen[(k, v)] <= 3:
                        found.append([k, v, text[max(0, m.start() - 50):m.end() + 50].replace("\n", " ")])
        out[sha] = [False, found]
    cat.stdin.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "r1_audit.json"))
    args = p.parse_args()
    refs = git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/tags").split()
    first = {}  # path -> first commit adding it
    for line in git("log", "--reverse", "--format=C %h %ad", "--date=short", "--name-status", *refs).splitlines():
        if line.startswith("C "):
            commit = line[2:]
        elif line[:1] in ("A", "M", "R") and "\t" in line:
            first.setdefault(line.split("\t")[-1], commit)
    objs = git("rev-list", "--objects", *refs).splitlines()
    paths = {}
    for line in objs:
        sha, _, path = line.partition(" ")
        if path:
            paths.setdefault(sha, set()).add(path)
    info = git("cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)", inp="\n".join(paths) + "\n").splitlines()
    blobs = [(s, int(n)) for s, t, n in (x.split() for x in info) if t == "blob"]
    pats = patterns()
    key = hashlib.sha256(repr([(k, [r.pattern for r in v]) for k, v in pats.items()]).encode()).hexdigest()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    cache = cache["blobs"] if cache.get("key") == key else {}
    todo = [s for s, _ in blobs if s not in cache]
    with ProcessPoolExecutor(8) as pool:  # a blob never changes, so only new blobs are scanned
        for found in pool.map(scan, [todo[i::32] for i in range(32)]):
            cache.update(found)
    CACHE.write_text(json.dumps({"key": key, "blobs": cache}))
    hits = {k: collections.defaultdict(set) for k in pats}
    big, binary = [], []
    for sha, size in blobs:
        ps, (is_bin, found) = sorted(paths[sha]), cache[sha]
        if size > 2 ** 20:
            big.append({"paths": ps, "mib": round(size / 2 ** 20, 2)})
        if is_bin or any(BINARY_EXT.search(x) for x in ps):
            binary.append({"paths": ps, "mib": round(size / 2 ** 20, 3), "binary_content": is_bin})
        for k, v, c in found:
            hits[k][v].update((x, c) for x in ps)
    report = {"refs": refs, "commits": int(git("rev-list", "--count", *refs).strip()), "blobs": len(blobs),
              "blob_mib_total": round(sum(s for _, s in blobs) / 2 ** 20, 1),
              "large": sorted(big, key=lambda x: -x["mib"]),
              "binary": [b | {"first_added": first.get(b["paths"][0])} for b in sorted(binary, key=lambda x: x["paths"])],
              "authors": sorted(set(git("log", "--format=author %an <%ae>%ncommitter %cn <%ce>", *refs).splitlines()))}
    for k, d in hits.items():
        report[k] = {v: {"paths": sorted({x for x, _ in pc}), "first_added": sorted({first.get(x) for x, _ in pc if first.get(x)}, key=lambda c: c.split()[1])[:3],
                         "context": sorted({c for _, c in pc})[:3]} for v, pc in sorted(d.items())}
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
