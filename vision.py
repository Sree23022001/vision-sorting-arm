"""Find blocks in an overhead depth image."""
import cv2
import numpy as np

FOVY, CAMERA = 40.0, np.array([0.42, -0.12, 1.1])
LARGE_SIDE = 0.055  # metres; blocks wider than this are "large"
MIN_X = 0.2  # work area starts here; ignores the robot base


def detect(depth):
    """Return [{xy, height, side, size}] in robot coordinates."""
    h, w = depth.shape
    f = 0.5 * h / np.tan(np.radians(FOVY) / 2)
    height = CAMERA[2] - depth
    mask = ((height > 0.015) & (height < 0.12)).astype(np.uint8)
    count, ids = cv2.connectedComponents(mask)
    found = []
    for i in range(1, count):
        v, u = np.nonzero(ids == i)
        if len(u) < 80:
            continue
        top = float(np.percentile(height[v, u], 90))
        face = height[v, u] > top - 0.005  # keep the top face only, not the sides
        z = depth[v[face], u[face]]
        x = CAMERA[0] + (u[face] + 0.5 - w / 2) / f * z
        y = CAMERA[1] - (v[face] + 0.5 - h / 2) / f * z
        (_, _), (a, b), _ = cv2.minAreaRect(np.float32(np.c_[x, y] * 1000))
        side = (a + b) / 2000
        if x.mean() < MIN_X:
            continue
        found.append({"xy": np.array([x.mean(), y.mean()]), "height": top, "side": side,
                      "size": "large" if side > LARGE_SIDE else "small"})
    return found
