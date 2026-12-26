"""Tanks and Temples comes with databases made by the authors of FastMap, so the time for features and matching is unknown. This builds an equivalent
database for every scene (COLMAP on the GPU, 8192 SIFT features, all pairs, as for the other sets), keeps only the time, and adds it to the results of
the methods that start from a database. Their accuracy still comes from the published databases.   .venv/bin/python benchmarks/sfm/matching_time.py tnt"""

import sys, os, json, shutil, run
from data import *

if __name__ == "__main__":
    run.WORK += "/timing"
    p = OUT + "/matching_time.json"
    T = json.load(open(p)) if os.path.exists(p) else {}
    for key in [k for s in sys.argv[1:] for k in scenes(s)]:
        if key not in T:
            o = load(key)
            o.db = None
            T[key] = run.database(o)[1]
            json.dump(T, open(p, "w"), indent=1)
            shutil.rmtree(f"{run.WORK}/db/{key}")
            print("matching_time", key, len(o.names), T[key], flush=True)
    for m in ("glomap", "fastmap", "instantsfm"):
        f = f"{OUT}/{m}.json"
        D = json.load(open(f))
        for k in T:
            for e in D.get(k, []):
                e["time"].update(T[k], rebuilt=1)
        json.dump(D, open(f + ".tmp", "w"), indent=1)
        os.replace(f + ".tmp", f)
