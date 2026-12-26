"""Remove one-parameter radial distortion (x_d = x(1+k r^2)) and crop to the valid area"""

import sys, os, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor

src, dst, f, k = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
os.makedirs(dst, exist_ok=True)
n = sorted(os.listdir(src))
H, W = cv2.imread(f"{src}/{n[0]}").shape[:2]
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
D = np.array([k, 0, 0, 0.0])
N, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0, (W, H))
fn = max(N[0, 0], N[1, 1])
N = np.array([[fn, 0, W / 2], [0, fn, H / 2], [0, 0, 1.0]])
m = cv2.initUndistortRectifyMap(K, D, None, N, (W, H), cv2.CV_32FC1)
list(
    ThreadPoolExecutor(16).map(
        lambda x: cv2.imwrite(
            f"{dst}/{x}", cv2.remap(cv2.imread(f"{src}/{x}"), *m, cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 98]
        ),
        n,
    )
)
print("new focal", fn)
