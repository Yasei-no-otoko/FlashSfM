"""Video -> frames -> lens-corrected frames. Runs as its own process, so it cannot warm up the timed one.  prepare_video.py <video> <out_dir> <fps>"""

import sys, os, subprocess, shutil, time, glob

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H]
os.chdir(H)
vid, out, fps = sys.argv[1:4]
raw = out + "_raw"
[shutil.rmtree(d, ignore_errors=True) for d in (out, raw)]
os.makedirs(raw)
t = time.time()
ff = shutil.which("ffmpeg") or glob.glob(H + "/.venv/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")[0]
hdr = any(
    x in subprocess.run([ff, "-hide_banner", "-i", vid], capture_output=True, text=True).stderr
    for x in ("arib-std-b67", "smpte2084")
)
vf = (
    f"fps={fps}"
    + (
        ",zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=full"
        if hdr
        else ""
    )
    + ",format=yuv444p"
)
subprocess.run(
    [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        vid,
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-q:v",
        "1",
        "-qmin",
        "1",
        raw + "/%04d.jpg",
    ],
    check=True,
)
print(
    f"  {len(os.listdir(raw))} frames extracted in {time.time() - t:.1f} s" + (" (HDR converted)" if hdr else ""),
    flush=True,
)
t = time.time()
from flashsfm.io import Images
from flashsfm import pipeline

r = pipeline.run(Images(raw), KM=4096, KW=8192, opt_k=True)
f, k = map(float, r.intr[0])
py = H + "/.venv/bin/python"
subprocess.run([py, "tools/undistort.py", raw, out, str(f), str(k)], check=True, stdout=subprocess.DEVNULL)
print(f"  lens distortion measured ({k:+.4f}) and removed in {time.time() - t:.1f} s", flush=True)
