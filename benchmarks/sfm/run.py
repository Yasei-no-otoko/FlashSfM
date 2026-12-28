"""Run the solvers that start from a COLMAP database on any scene of data.py. Every solver of a scene reads the same database.
  .venv/bin/python benchmarks/sfm/run.py glomap|fastmap|instantsfm m360 [eth3d_known tnt/trng_Barn ...] [--rep 3] [--redo]
Times (s): features and matching (COLMAP on the GPU, 8192 SIFT features, exhaustive pairs; the 100 most similar photos for web collections), solver (what the program itself reports), wall (the whole solver process)."""

import os, sys, re, time, json, shutil, argparse, sqlite3, subprocess as sp, numpy as np
from data import *

T = os.environ.get("ISFM_HOME", H + "/toolchain/instantsfm") + "/mamba/envs"
COL = T + "/colmap/bin/colmap"
WORK = os.environ.get("SFM_WORK", H + "/results/work")
IG = H + "/toolchain/igs"
FMP = os.environ.get("FASTMAP_PKGS", H + "/toolchain/fastmap")
IENV = {**os.environ, "PATH": T + "/instantsfm/bin:" + os.environ["PATH"], "CONDA_PREFIX": T + "/instantsfm"}


def sh(log, c, env=None, cwd=None, limit=7200):
    t = time.time()
    try:
        rc = sp.run(
            [str(x) for x in c], env=env or IENV, cwd=cwd, stdout=log, stderr=sp.STDOUT, timeout=limit
        ).returncode
    except sp.TimeoutExpired:
        rc = "timeout"
    return time.time() - t, rc


def database(o, rep=0):
    """-> path of the scene's database (built once, kept) and the seconds spent on features and matching"""
    if o.db:
        return o.db, {}
    d = f"{WORK}/db/{o.key}" + (f"_rep{rep}" if rep else "")  # not "_2": ETH3D has scenes relief and relief_2
    db, meta = d + "/database.db", d + "/time.json"
    if os.path.exists(meta):
        return db, json.load(open(meta))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    log = open(d + "/log.txt", "w")
    g = {}
    for i, n in enumerate(o.names):
        g.setdefault(
            (Image.open(f"{o.img}/{n}").size, tuple(np.round(o.known[i], 6)) if o.known is not None else None), []
        ).append(n)
    if not o.shared:
        g = {None: o.names}  # else one camera per photo size (and per known calibration)
    te = 0
    one = int(o.shared)
    for k, ns in g.items():
        open(d + "/list.txt", "w").write("\n".join(ns))
        cam = ["--ImageReader.camera_model", o.model] + (
            ["--ImageReader.camera_params", ",".join(map(str, k[1]))] if k and k[1] else []
        )
        t, rc = sh(
            log,
            [
                COL,
                "feature_extractor",
                "--image_path",
                o.img,
                "--database_path",
                db,
                "--image_list_path",
                d + "/list.txt",
                "--ImageReader.single_camera",
                one,
                "--SiftExtraction.max_num_features",
                4096 if o.web else 8192,
                "--FeatureExtraction.use_gpu",
                1,
                *cam,
            ],
        )
        te += t
        assert rc == 0, d + "/log.txt"
    if o.focal is not None:
        set_focals(db, dict(zip(o.names, o.focal)))
    tm, rc = sh(
        log,
        [
            COL,
            "vocab_tree_matcher",
            "--database_path",
            db,
            "--FeatureMatching.use_gpu",
            1,
            "--VocabTreeMatching.num_images",
            100,
        ]
        if o.web
        else [COL, "exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", 1],
        limit=20000,
    )
    assert rc == 0, d + "/log.txt"
    tt = dict(features=te, matching=tm)
    json.dump(tt, open(meta, "w"))
    return db, tt


def old_layout(db, out):
    """FastMap reads the table layout of COLMAP 3.x: same content without the columns that COLMAP 4 added"""
    c = sqlite3.connect(out)
    c.execute("attach ? as a", (db,))
    new = lambda t: [r[1] for r in c.execute(f"pragma a.table_info({t})")]
    for t, cols in dict(
        cameras="camera_id model width height params prior_focal_length",
        images="image_id name camera_id",
        keypoints="image_id rows cols data",
        descriptors="image_id rows cols data",
        matches="pair_id rows cols data",
        two_view_geometries="pair_id rows cols data config F E H qvec tvec",
    ).items():
        n = new(t)
        q = ", ".join(x if x in n else f"null as {x}" for x in cols.split())
        c.execute(f"create table {t} as select {q} from a.{t}" + (" where 0" if t == "descriptors" else ""))
    c.commit()
    c.close()


def set_focals(db, foc):
    c = sqlite3.connect(db)
    for n, cam in c.execute("select name, camera_id from images").fetchall():
        if foc[n] > 0:
            p = np.frombuffer(
                c.execute("select params from cameras where camera_id=?", (cam,)).fetchone()[0], np.float64
            ).copy()
            p[0] = foc[n]
            c.execute("update cameras set params=?, prior_focal_length=1 where camera_id=?", (p.tobytes(), cam))
    c.commit()
    c.close()


def solve(m, o, db, W, log):
    known = o.known is not None
    if m == "glomap":
        os.makedirs(W + "/sparse")
        return (
            [COL, "global_mapper", "--database_path", db, "--image_path", o.img, "--output_path", W + "/sparse"]
            + (
                ["--GlobalMapper.ba_refine_focal_length", 0, "--GlobalMapper.ba_refine_extra_params", 0]
                if known
                else ["--GlobalMapper.ba_refine_principal_point", 1]
                if o.off_centre
                else []
            ),
            None,
            None,
        )
    if m == "fastmap":
        if not o.db:
            old_layout(db, W + "/old.db")
            db = W + "/old.db"
        env = {**os.environ, "PYTHONPATH": FMP, "CUDA_HOME": IG}
        return (
            [
                IG + "/bin/python",
                "run.py",
                "--headless",
                "--database",
                db,
                "--output_dir",
                W + "/out",
                *(["--pinhole"] if o.model == "PINHOLE" else []),
                *(["--calibrated"] if known else []),
            ],
            env,
            H + "/third_party/fastmap",
        )
    if m.startswith("instantsfm"):
        os.symlink(o.img, W + "/images")
        shutil.copy(db, W + "/database.db")
        return ["ins-sfm", "--data_path", W, *(["--manual_config_name", "calibrated"] if known else [])], None, None
    raise SystemExit(m)


def seconds(m, txt, wall):
    """the time the program reports for itself, without interpreter start-up"""
    if m.startswith("instantsfm"):
        r = re.findall(r"Reconstruction done in ([\d.]+)", txt)
        return float(r[-1]) if r else wall
    if m == "fastmap":
        r = re.findall(r"\| Total +\| +([\d.]+)", txt)
        return float(r[-1]) if r else wall
    return wall  # COLMAP is a native program: start-up is negligible


def calibrate(db, W, log, keep=None):
    """COLMAP 4 estimates unknown focal lengths in a program of its own; the first releases of GLOMAP did it inside the mapper. Its time counts as
    solver time. keep: the result is stored there, so that the second method on the same database does not compute it again (the time is counted for both)"""
    q = W + "/calibrated.db"
    if keep and os.path.exists(keep + ".json"):
        shutil.copy(keep, q)
        return q, json.load(open(keep + ".json"))["seconds"]
    shutil.copy(db, q)
    t, rc = sh(log, [COL, "view_graph_calibrator", "--database_path", q])
    if rc != 0:
        return None, t
    if keep:
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        shutil.copy(q, keep)
        json.dump(dict(seconds=t), open(keep + ".json", "w"))
    return q, t


def run(m, o, rep=0):
    """rep: small sets get a new database for every repetition, because matching is random; the others share one"""
    db, tt = database(o, rep if o.set.startswith("eth3d") else 0)
    W = f"{WORK}/run/{m}"
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    os.makedirs(f"{OUT}/logs/{m}", exist_ok=True)
    lp = f"{OUT}/logs/{m}/{o.key.replace('/', '_')}.txt"
    log = open(lp, "w")
    tc = 0.0
    if m in ("glomap", "instantsfm") and o.known is None:
        k = E("CALIBRATED")
        db, tc = calibrate(db, W, log, f"{k}/{o.key}_rep{rep if o.set.startswith('eth3d') else 0}.db" if k else None)
        if db is None:
            log.close()
            shutil.rmtree(W)
            return dict(auc1=0.0, auc3=0.0, auc5=0.0, reg=0, n=len(o.names), time={**tt, "solver": tc, "wall": tc}, fail="calibration did not finish")
    c, env, cwd = solve(m, o, db, W, log)
    open(db, "rb").read() if os.path.getsize(db) < 4e9 else None  # the database comes from memory, not from the disk
    small = o.set.startswith("eth3d")
    w, rc = sh(log, c, env, cwd, 1200 if small else 7200)
    log.close()
    txt = open(lp, errors="ignore").read()
    P, best = {}, None
    for d, _, f in os.walk(W):  # largest model, if there are several
        if "images.bin" in f:
            p = read_poses(d + "/images.bin")
            if len(p) > len(P):
                P, best = p, d
    e = score(o, {n: v[:2] for n, v in P.items()})
    e.update(time={**tt, "solver": seconds(m, txt, w) + tc, "wall": w + tc, "calibration": tc}, fail=None if P else f"no model ({rc})")
    if best:
        k = f"{OUT}/models/{m}/{o.key}/sparse/0"
        shutil.rmtree(k, ignore_errors=True)
        os.makedirs(k)
        [shutil.copy(f"{best}/{x}", k) for x in os.listdir(best) if x.endswith(".bin")]
    shutil.rmtree(W)
    return None if small and rc == "timeout" else e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    for m in a.method.split(","):
        for key in [k for s in a.scenes for k in scenes(s)]:
            n = 0 if a.redo else done(m, key)
            if n >= a.rep:
                continue
            o = load(key)
            if a.method == "db":
                print(key, database(o)[1], flush=True)
                continue
            for i in range(n, a.rep):
                e = run(m, o, i)
                if e is None:  # FastMap's rotation averaging sometimes iterates for hours on a handful of photos
                    print(m, key, "stopped after 20 minutes, repetition not used", flush=True)
                    continue
                save(m, key, e, a.redo and i == 0)
                print(line(m, key, e), flush=True)
