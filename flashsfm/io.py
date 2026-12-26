"""Threaded image loading straight into one pinned buffer."""

import os, numpy as np, torch, simplejpeg
from concurrent.futures import ThreadPoolExecutor

_pool = ThreadPoolExecutor(16)
_one = ThreadPoolExecutor(1)


def list_images(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def _read(p, gray, half=None):
    b = open(p, "rb").read()
    if half is not None:
        return simplejpeg.decode_jpeg(
            b, "GRAY", fastdct=True, fastupsample=True, min_width=int(half[0]), min_height=int(half[1])
        )  # the DCT is evaluated at half size: faster than decoding and shrinking
    if b[:2] == b"\xff\xd8":
        return simplejpeg.decode_jpeg(b, "GRAY" if gray else "RGB", fastdct=True, fastupsample=True)
    import cv2

    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    return im[..., None] if gray else im[..., ::-1]


def _dims(p, b=None):
    if b is None:
        with open(p, "rb") as f:
            b = f.read(1 << 16)
    if b[:2] == b"\xff\xd8":
        try:
            h, w, _, _ = simplejpeg.decode_jpeg_header(b)
            return w, h
        except Exception:
            pass
    from PIL import Image

    return Image.open(p).size


class Images:
    """gray uint8 [N,H,W] pinned, padded to the largest image. Decoding runs in the background; wait(i) blocks for image i.
    JPEGs whose longer side reaches `limit` pixels are decoded at half size."""

    def __init__(s, folder, names=None, limit=4000):
        s.names = names or list_images(folder)
        s.paths = [os.path.join(folder, n) for n in s.names]
        s.size = np.array(list(_pool.map(_dims, s.paths)), np.int32)
        s.half = s.size.max() >= limit and all(p.lower().endswith((".jpg", ".jpeg")) for p in s.paths)
        if s.half:
            s.size = (s.size + 1) // 2
        s.W, s.H = int(s.size[:, 0].max()), int(s.size[:, 1].max())
        s.buf = torch.empty(len(s.names), s.H, s.W, dtype=torch.uint8, pin_memory=True)
        a = s.buf.numpy()

        def job(i):
            w, h = s.size[i]
            a[i, :h, :w] = _read(s.paths[i], True, s.size[i] if s.half else None)[..., 0]

        s.fut = [_pool.submit(job, i) for i in range(len(s.names))]

    def gray(s, a, b):
        s.wait(b)
        return s.buf[a:b].to("cuda", non_blocking=True)

    def wait(s, i=None):
        for f in s.fut if i is None else s.fut[:i]:
            f.result()
        return s


_pin = {}
FAST = bool(int(os.environ.get("FAST_JPEG", 0)))
_nv = None
_hwc = {}
_cs = []
CHUNK = int(os.environ.get("CHUNK", 24))


def _copy_stream():
    if not _cs:
        _cs.append(torch.cuda.Stream())
    return _cs[0]


def _gpu_decoder():
    """nvImageCodec JPEG decoder (Huffman on 16 CPU threads, the rest on the GPU), or None if it is not installed / disabled with GPU_JPEG=0"""
    global _nv
    if _nv is None:
        try:
            if os.environ.get("GPU_JPEG") == "0":
                raise ImportError
            os.environ.setdefault("PYNVIMGCODEC_VERBOSITY", "0")
            import ctypes, glob, nvidia

            p = glob.glob(os.path.join(list(nvidia.__path__)[0], "nvjpeg", "lib", "libnvjpeg.so*"))
            if p:
                ctypes.CDLL(p[0], mode=ctypes.RTLD_GLOBAL)
            from nvidia import nvimgcodec as nv

            _nv = (
                nv.Decoder(
                    max_num_cpu_threads=max(1, min(16, os.cpu_count() - 1)),
                    backends=[nv.Backend(nv.BackendKind.HYBRID_CPU_GPU)],
                ),
                nv,
            )
        except (ImportError, OSError):
            _nv = False
    return _nv


class RGBImages:
    """One decode for the whole pipeline: JPEG -> GPU planar RGB stack (what the GS trainer samples) + gray for SfM.
    Decoding runs in the background, in order; gray(a, b) blocks only for the images it needs, so SIFT overlaps with decoding."""

    def __init__(s, folder, names=None):
        s.names = names or list_images(folder)
        s.paths = [os.path.join(folder, n) for n in s.names]
        N = len(s.names)
        s.luma = torch.tensor([0.299, 0.587, 0.114], device="cuda")[None, :, None, None]
        s.bytes = list(_pool.map(lambda p: open(p, "rb").read(), s.paths))
        s.size = np.array(list(_pool.map(_dims, s.paths, s.bytes)), np.int32)
        s.W, s.H = int(s.size[:, 0].max()), int(s.size[:, 1].max())
        s.rgb = torch.empty(N, 3, s.H, s.W, dtype=torch.uint8, device="cuda")
        s.gpu = _gpu_decoder() if all(b[:2] == b"\xff\xd8" for b in s.bytes) else False
        if s.gpu:
            s.fut = [_one.submit(s._gpu_chunk, i, min(N, i + CHUNK)) for i in range(0, N, CHUNK)]
            return
        k = (N, s.H, s.W, 3)
        if k not in _pin:
            _pin.clear()
            _pin[k] = torch.empty(k, dtype=torch.uint8, pin_memory=True)  # reused between scenes
        s.buf = _pin[k]
        s.fut = [_pool.submit(s._cpu_one, i) for i in range(N)]

    def _cpu_one(s, i):
        w, h = s.size[i]
        b = s.bytes[i]
        a = s.buf.numpy()[i]
        if w == s.W and h == s.H and b[:2] == b"\xff\xd8":
            simplejpeg.decode_jpeg(b, "RGB", fastdct=FAST, fastupsample=FAST, buffer=a)
        else:
            a[:h, :w] = _read(s.paths[i], False)

    def _gpu_chunk(s, a, b):
        dec, nv = s.gpu
        k = (CHUNK, s.H, s.W, 3)
        if k not in _hwc:
            _hwc.clear()
            _hwc[k] = torch.empty(k, dtype=torch.uint8, device="cuda")
        buf = _hwc[k]
        q = _copy_stream()
        dst = [
            nv.as_image(buf[i, :h, :w], q.cuda_stream) for i, (w, h) in enumerate(s.size[a:b])
        ]  # decode into our own memory: no allocation per image, no lifetime surprises
        out = dec.decode(
            [nv.CodeStream(x) for x in s.bytes[a:b]],
            images=dst,
            params=nv.DecodeParams(apply_exif_orientation=False),
            cuda_stream=q.cuda_stream,
        )  # decode and copy must share one stream, or the copy can overtake the decode
        with torch.cuda.stream(q):
            for i, x in enumerate(out):
                w, h = s.size[a + i]
                if x is None:
                    buf[i, :h, :w] = torch.from_numpy(
                        np.ascontiguousarray(_read(s.paths[a + i], False))
                    ).cuda()  # a file the GPU decoder cannot read
                if w < s.W:
                    buf[i, :, w:] = 0
                if h < s.H:
                    buf[i, h:] = 0
            s.rgb[a:b] = buf[: b - a].permute(0, 3, 1, 2)
        q.synchronize()

    def gray(s, a, b):
        if s.gpu:
            for f in s.fut[a // CHUNK : (b - 1) // CHUNK + 1]:
                f.result()
        else:
            for f in s.fut[a:b]:
                f.result()
            s.rgb[a:b] = s.buf[a:b].to("cuda", non_blocking=True).permute(0, 3, 1, 2)
        return (s.rgb[a:b].float() * s.luma).sum(1).add_(0.5).byte()
