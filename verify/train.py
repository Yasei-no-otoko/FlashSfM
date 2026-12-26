"""Train from a folder; optionally black out held-out images right after SfM. Dumps plain Gaussians + cameras for an outside renderer."""

import sys, numpy as np

sys.path.insert(0, ".")
import raw2gs, torch

folder, out, black = sys.argv[1], sys.argv[2], sys.argv[3] == "black"
orig = raw2gs.pipeline.run
keep = {}


def patched(im, **k):
    r = orig(im, **k)
    t = [i for i in range(len(im.names)) if r.reg[i] and i % 8 == 0]
    keep.update(t=t)
    if black:
        im.rgb[torch.tensor(t, device="cuda")] = 0
    return r


raw2gs.pipeline.run = patched
a, sfm, init = raw2gs.preset("fine")
g, r, T, m = raw2gs.run(folder, a, True, sfm, init=init)
t = keep["t"]
n = lambda x: x.detach().float().cpu().numpy()
print("OWN_EVAL", m, "held out", len(t))
np.savez(
    out,
    xyz=n(g.get_xyz),
    op=n(g.get_opacity),
    sc=n(g.get_scaling),
    rot=n(g.get_rotation),
    sh=n(g.get_features),
    R=n(r.R)[t],
    c=n(r.c)[t],
    f=n(r.fxy[r.ci.long()])[t],
    names=np.array(r.names)[t],
    size=r.size[t],
)
