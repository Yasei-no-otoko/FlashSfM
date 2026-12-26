"""Blind copy of a scene: random names, random order, all metadata stripped (pixels untouched). Name map goes elsewhere."""

import sys, os, json, random, struct

src, dst, mp = sys.argv[1:]
os.makedirs(dst, exist_ok=True)
random.seed(12345)
M = {}
for n in sorted(os.listdir(src)):
    b = open(f"{src}/{n}", "rb").read()
    o, i = b[:2], 2
    while b[i + 1] != 0xDA:
        L = struct.unpack(">H", b[i + 2 : i + 4])[0]
        mk = b[i + 1]
        if not (0xE1 <= mk <= 0xEF and mk != 0xEE or mk == 0xFE):
            o += b[i : i + 2 + L]
        i += 2 + L
    k = "%016x.jpg" % random.getrandbits(64)
    open(f"{dst}/{k}", "wb").write(o + b[i:])
    M[k] = n
json.dump(M, open(mp, "w"))
