"""Independent timing: plain wall clock around complete runs (no evaluation), ending only when the trained Gaussians are in CPU memory."""

import sys, os, time

t00 = time.time()
sys.path.insert(0, ".")
import raw2gs, torch, contextlib, io


def evict(d):
    for f in os.listdir(d):
        fd = os.open(f"{d}/{f}", os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def once(d):
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        g, r, T, _ = raw2gs.run(d, a, False, sfm, init=init)
        x = [p.detach().cpu() for p in (g.get_xyz, g.get_opacity, g.get_scaling)]
    e = time.time() - t
    assert all(torch.isfinite(p).all() for p in x)
    return e, T, r, len(x[0])


a, sfm, init = raw2gs.preset("fine" if "--fine" in sys.argv else "fastest")
blind, *others = [x for x in sys.argv[1:] if x[:2] != "--"]
print("import %.2f s" % (time.time() - t00))
e, T, r, n = once(blind)
print(f"first run in process: wall {e:.3f} s (own timer {T['TOTAL']:.3f}, sfm {T['load+sfm']:.3f})")
t = time.time()
L = [once(blind) for _ in range(10)]
tot = time.time() - t
print(
    f"10 back-to-back runs: {tot:.2f} s total = {tot / 10:.3f} s each; sfm each",
    [round(x[1]["load+sfm"], 3) for x in L],
)
for d in others + [blind]:
    e, T, r, n = once(d)
    print(f"{d}: wall {e:.3f} sfm {T['load+sfm']:.3f} | {int(r.reg.sum())}/{len(r.reg)} images {n} gaussians")
for k in range(3):
    evict(blind)
    e, T, r, n = once(blind)
    print(f"images evicted from RAM cache: wall {e:.3f} sfm {T['load+sfm']:.3f}")
