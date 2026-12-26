"""Fetch only the folders we benchmark on (HTTP range reads into the official zips)."""

import io, os, sys, time, zipfile, urllib.request, concurrent.futures as cf, threading

OUT = sys.argv[1]
DRY = len(sys.argv) > 2


class H(io.RawIOBase):
    def __init__(s, url):
        s.url = url
        s.p = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        s.n = int(r.headers["Content-Length"])

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else (s.p + o if w == 1 else s.n + o)
        return s.p

    def readinto(s, b):
        if s.p >= s.n:
            return 0
        e = min(s.p + len(b), s.n) - 1
        for k in range(6):
            try:
                d = urllib.request.urlopen(
                    urllib.request.Request(s.url, headers={"Range": f"bytes={s.p}-{e}"}), timeout=60
                ).read()
                break
            except Exception:
                if k == 5:
                    raise
                time.sleep(1 + k)
        b[: len(d)] = d
        s.p += len(d)
        return len(d)


IN = {"room", "counter", "kitchen", "bonsai"}


def want360(n):
    q = n.split("/")
    return len(q) > 2 and (q[1] == "sparse" or q[1] == ("images_2" if q[0] in IN else "images_4"))


B = "https://storage.googleapis.com/gresearch/refraw360/"
J = [
    (B + "360_v2.zip", want360),
    (B + "360_extra_scenes.zip", want360),
    ("https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip", lambda n: True),
]
tl = threading.local()


def get(url, i):
    if getattr(tl, "u", None) != url:
        tl.u = url
        tl.z = zipfile.ZipFile(io.BufferedReader(H(url), 1 << 20))
    p = os.path.normpath(os.path.join(OUT, i.filename))
    assert p.startswith(os.path.abspath(OUT) + os.sep)
    if os.path.exists(p) and os.path.getsize(p) == i.file_size:
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(tl.z.read(i))


OUT = os.path.abspath(OUT)
for url, w in J:
    L = [i for i in zipfile.ZipFile(io.BufferedReader(H(url), 1 << 20)).infolist() if not i.is_dir() and w(i.filename)]
    print(url, len(L), "files", sum(i.file_size for i in L) / 1e9, "GB", flush=True)
    if DRY:
        continue
    with cf.ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda i: get(url, i), L))
print("ALL DONE")
