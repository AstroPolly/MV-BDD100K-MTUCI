import math, random
import numpy as np
from prepare import key

W, H = 1280, 720


def dist(x, y, b):
    l, t, u, v = b[:4]
    return math.hypot(max(l - x, 0, x - u), max(t - y, 0, y - v))


def valid(x, y, r, others):
    return (
        r <= x <= W - r and r <= y <= H - r and all(dist(x, y, b) >= r for b in others)
    )


def patch(r):
    k = int(r)
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    return xx, yy, np.hypot(xx, yy) / r


def plan(n, boxes, j, A=0.50, I=0.95):
    b = boxes[j]
    others = boxes[:j] + boxes[j + 1 :]
    l, t, u, v = b[:4]
    w, h = u - l, v - t
    r = math.sqrt(A * w * h / math.pi)
    diag = math.hypot(w, h)
    xx, yy, rho = patch(r)
    inside = rho < 1
    dx, dy = xx[inside], yy[inside]
    rng = random.Random(key(n + "/spots"))
    out = {}

    def add(pos, x, y):
        if not valid(x, y, r, others):
            return False
        gap = (dist(x, y, b) - r) / diag
        q = int(((dx + x >= l) & (dx + x < u) & (dy + y >= t) & (dy + y < v)).sum()) / (
            w * h
        )
        if pos == "center" and q < 0.5 * A:
            return False
        if pos == "edge" and not (dist(x, y, b) > 0 and 0.1 * A <= q <= 0.3 * A):
            return False
        if pos == "near" and not (q == 0 and 0 < gap <= 0.25):
            return False
        if pos == "background" and not (q == 0 and gap >= 1):
            return False
        out[pos] = dict(x=x, y=y, r=r, A=A, I=I, q=q, d=max(0, gap), pixels=len(dx))
        return True

    add("center", (l + u) // 2 + 0.5, (t + v) // 2 + 0.5)
    for pos in ["edge", "near"]:
        candidates = set()
        for a in range(1, 11):
            s = a / 11
            for f in range(1, 21):
                z = r * f / 21 if pos == "edge" else r + diag * 0.25 * f / 20
                for x, y in [
                    (l - z, t + h * s),
                    (u + z, t + h * s),
                    (l + w * s, t - z),
                    (l + w * s, v + z),
                ]:
                    candidates.add((math.floor(x) + 0.5, math.floor(y) + 0.5))
        c = sorted(candidates)
        rng.shuffle(c)
        for x, y in c:
            if add(pos, x, y):
                break
    for pos in ["background", "random"]:
        for _ in range(5000):
            if add(pos, rng.randrange(W) + 0.5, rng.randrange(H) + 0.5):
                break
    return out


def apply(im, p, linear=False):
    x, y, r = p["x"], p["y"], p["r"]
    xx, yy, rho = patch(r)
    g = (
        np.maximum(1 - rho, 0)
        if linear
        else (1 + np.cos(np.pi * np.minimum(1, rho))) / 2
    )
    out = im.copy()
    idx = (yy + int(y), xx + int(x))
    a = im[idx].astype(float)
    out[idx] = np.rint(a + (255 - a) * p["I"] * g[:, :, None]).astype("uint8")
    mask = np.zeros(im.shape[:2], "uint8")
    mask[idx] = 255 * (rho < 1)
    assert np.count_nonzero(mask) == p["pixels"]
    return out, mask
