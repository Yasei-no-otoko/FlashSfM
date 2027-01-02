"""The SfM datasets of the paper behind one interface: photos, camera model, known calibration (if any), reference poses, scoring.
load('m360/garden') -> Scene. The view synthesis scenes are in data/, the others in datasets/ (see download.sh)."""

import os, sys, json, pickle, struct, numpy as np
from types import SimpleNamespace as NS
from PIL import Image

H = os.path.abspath(os.path.dirname(__file__) + "/../..")
sys.path[:0] = [H, H + "/benchmarks"]
E = os.environ.get
ETH3D, SMALL, FM = (
    E("ETH3D", H + "/datasets/eth3d"),
    E("ETH3D_SMALL", H + "/datasets/eth3d_small"),
    E("FASTMAP", H + "/datasets/fastmap"),
)
OUT = E("SFM_OUT", H + "/results/sfm")
SETS = dict(
    m360="bicycle flowers garden stump treehill room counter kitchen bonsai",
    nvs4="tandt/train tandt/truck db/drjohnson db/playroom",
    eth3d="courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains botanical_garden boulders bridge door exhibition_hall lecture_room living_room lounge observatory old_computer statue terrace_2",
    tnt=" ".join(
        ["trng_" + x for x in "Barn Caterpillar Church Courthouse Ignatius Meetingroom Truck".split()]
        + ["intrmdt_" + x for x in "Family Francis Horse Lighthouse M60 Panther Playground Train".split()]
        + ["advn_" + x for x in "Auditorium Ballroom Courtroom Museum Palace Temple".split()]
    ),
    zip="nyc london berlin alameda",
    mill="building rubble",
    web="Madrid_Metropolis Alamo",
)
SETS["eth3d_known"] = SETS["eth3d"]


def scenes(a):
    return [f"{a}/{s}" for s in SETS[a].split()] if a in SETS else [a]


def read_poses(p):
    """images.bin -> {file name: (R, t, camera id)}; also for writers that pycolmap refuses to read"""
    b = open(p, "rb").read()
    o, by = 8, {}
    for _ in range(struct.unpack_from("<Q", b)[0]):
        v = struct.unpack_from("<I7dI", b, o)
        o += 64
        e = b.index(b"\0", o)
        n = b[o:e].decode()
        o = e + 1
        o += 8 + 24 * struct.unpack_from("<Q", b, o)[0]
        w, x, y, z = np.array(v[1:5]) / np.linalg.norm(v[1:5])
        by[n] = (
            np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            ),
            np.array(v[5:8]),
            v[8],
        )
    return by


def load(key):
    """scene description, cached (so that environments without pycolmap can read it)"""
    p = f"{OUT}/scenes/{key}.pkl"
    if not os.path.exists(p):
        o = _load(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pickle.dump(o, open(p, "wb"))
    return pickle.load(open(p, "rb"))


def _load(key):
    """key = dataset/scene. model: PINHOLE for sets that were undistorted beforehand, SIMPLE_RADIAL for raw photos. shared: one camera for all photos.
    known: None or per photo (fx, fy, cx, cy). off_centre: the principal point is unknown and visibly off the image centre, so methods that can refine it do. focal: metadata focal lengths (web photos), 0 = unknown"""
    k, s = key.split("/", 1)
    o = NS(
        key=key,
        set=k,
        scene=s,
        model="PINHOLE",
        shared=True,
        known=None,
        focal=None,
        web=k == "web",
        db=None,
        off_centre=k == "eth3d",
    )
    if k in ("m360", "nvs4"):
        d = os.path.join(E("FLASHSFM_DATA_ROOT", H+"/data"),s)
        o.img = [f"{d}/{x}" for x in ("images_4", "images_2", "images") if os.path.isdir(f"{d}/{x}")][0]
        o.names = sorted(os.listdir(o.img))
        ref = [f"{d}/{x}/images.bin" for x in ("sparse/0", "sparse") if os.path.exists(f"{d}/{x}/images.bin")][0]
        P = read_poses(ref)
    elif k in ("eth3d", "eth3d_known"):
        import pycolmap

        o.img = f"{SMALL}/{s}"
        o.names = sorted(os.listdir(o.img))
        d = f"{ETH3D}/{s}"
        r = pycolmap.Reconstruction(
            [f"{d}/{x}" for x in ("dslr_calibration_undistorted", "sparse/0") if os.path.isdir(f"{d}/{x}")][0]
        )
        P, K = {}, []
        for i in r.images.values():
            T = i.cam_from_world().matrix()
            P[os.path.basename(i.name)] = (T[:, :3], T[:, 3], i.camera_id)
        for n in o.names:
            c = r.cameras[P[n][2]]
            z = Image.open(f"{o.img}/{n}").size[0] / c.width
            K.append([c.focal_length_x * z, c.focal_length_y * z, c.principal_point_x * z, c.principal_point_y * z])
        if k == "eth3d_known":
            o.known = np.array(K)
    elif k in ("tnt", "zip", "mill"):
        f = dict(tnt="tnt_", zip="z_", mill="mill19_")[k] + s
        o.img = f"{FM}/img/{f}"
        o.img += "/" + f if os.path.isdir(f"{o.img}/{f}") else ""
        o.db = f"{FM}/databases/{f}.db"
        o.model = "SIMPLE_RADIAL"
        o.names = sorted(os.path.relpath(os.path.join(a, x), o.img) for a, _, b in os.walk(o.img) for x in b)
        if k == "mill":
            o.ref_json = f"{FM}/ground_truths/{f}.json"
            P = mill(o.ref_json)
        else:
            P = read_poses(f"{FM}/ground_truths/{f}/images.bin")
    elif k == "web":
        import onedsfm_data as O

        o.img, o.names, o.focal, R, t, has, _ = O.load(s)
        o.model = "SIMPLE_RADIAL"
        o.shared = False
        P = {n: (R[i], t[i], 0) for i, n in enumerate(o.names) if has[i]}
    st = lambda n: os.path.splitext(n)[0]
    Q = {st(n): v for n, v in P.items()}
    o.has = np.array([st(n) in Q for n in o.names])
    X = (np.full((3, 3), np.nan), np.full(3, np.nan))
    o.R = np.stack([Q.get(st(n), X)[0] for n in o.names])
    o.t = np.stack([Q.get(st(n), X)[1] for n in o.names])
    return o


def mill(p):
    """Mill-19 reference: camera-to-world matrices"""
    P = {}
    for e in json.load(open(p)):
        T = np.array(e["c2w"])
        R = T[:3, :3].T
        P[e["fname"]] = (R, -R @ T[:3, 3], 1)
    return P


def score(o, poses):
    """poses {file name: (R, t)} -> accuracy against the reference; photos without a pose count as wrong"""
    from flashsfm.evalpose import evaluate

    b = {os.path.splitext(n)[0]: v for n, v in poses.items()}
    q = [b.get(os.path.splitext(n)[0]) for n in o.names]
    reg = np.array([x is not None and np.isfinite(x[0]).all() and np.isfinite(x[1]).all() for x in q])
    if (reg & o.has).sum() < 4:
        return dict(auc1=0.0, auc3=0.0, auc5=0.0, reg=int(reg.sum()), n=len(o.names))
    R = np.stack([x[0] if g else np.eye(3) for x, g in zip(q, reg)])
    t = np.stack([x[1] if g else np.zeros(3) for x, g in zip(q, reg)])
    c = -np.einsum("nji,nj->ni", R, t)
    if o.web:
        import onedsfm_data as O

        e = O.score(R, c, reg, np.where(o.has[:, None, None], o.R, 0), np.where(o.has[:, None], o.t, 0), o.has)
        return {**{k: float(v) for k, v in e.items()}, "reg": int(reg.sum()), "n": len(o.names)}
    e = evaluate(R, c, reg, o.R, o.t)
    return {
        **{k: float(e[k]) for k in ("auc1", "auc3", "auc5", "rot", "ate", "ate_max")},
        "reg": int(reg.sum()),
        "n": len(o.names),
    }


def save(method, key, run, reset=False):
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{method}.json"
    D = json.load(open(p)) if os.path.exists(p) else {}
    D[key] = ([] if reset else D.get(key, [])) + [run]
    json.dump(D, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def done(method, key):
    p = f"{OUT}/{method}.json"
    return len(json.load(open(p)).get(key, [])) if os.path.exists(p) else 0


def line(m, key, e):
    return (
        f"{m:14s} {key:26s} {e['reg']:4d}/{e['n']:<4d} AUC {e['auc1']:5.1f} {e['auc3']:5.1f} {e['auc5']:5.1f} | "
        + " ".join(f"{k} {v:.2f}" for k, v in e["time"].items())
        + (f" | median {e['med']:.2f} m" if "med" in e else "")
        + (f" | {e['fail']}" if e.get("fail") else "")
    )
