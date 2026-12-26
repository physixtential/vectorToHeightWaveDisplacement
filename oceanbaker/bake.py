"""Turns a sea that pushes points sideways into a plain height map that shows the same surface.

A choppy sea stores, for every resting point u, a push sideways and a lift: the point moves to u + push(u) at height lift(u). A height map
needs the height at fixed places x, so for every pixel the question is which resting point ended up there. On a breaking crest there are
three answers, and the one on top is what anybody sees.

1. The pushed surface is drawn from straight above, keeping the highest triangle at each pixel. This always works, folds included.
2. Newton's method then moves each pixel's resting point to the exact place on the smooth surface between the samples.

Pixel i of a tile n wide sits at (i + 0.5) / n of its side, as in any renderer. The tile repeats in both directions.
"""

from dataclasses import dataclass
import numpy as np

try:
    from numba import njit, prange
except ImportError:  # works without numba, only slower
    prange = range

    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

    FAST = False
else:
    FAST = True


@dataclass
class Baked:
    height: np.ndarray  # row (z), column (x), in the units of the input
    rest_x: (
        np.ndarray
    )  # where each pixel's water came from, less where the pixel is: add to a pixel's place to look up foam or colour
    rest_z: np.ndarray  # that is stored on the resting sea
    squeeze: (
        np.ndarray
    )  # area after the push over area before: 1 calm, near 0 at a sharp crest, below 0 where the surface has turned over
    sheets: np.ndarray  # layers of water above one another: 1, or 3 under a breaking crest
    size: float

    @property
    def folded(self):
        return float((self.sheets > 1).mean())


def smooth(field):
    """Weights of the cubic spline that passes through a repeating field's samples."""
    f = lambda n: (4 + 2 * np.cos(2 * np.pi * np.fft.fftfreq(n))) / 6
    g = lambda n: (4 + 2 * np.cos(2 * np.pi * np.fft.rfftfreq(n))) / 6
    nz, nx = field.shape
    return np.fft.irfft2(np.fft.rfft2(field) / (f(nz)[:, None] * g(nx)[None]), s=field.shape)


@njit(cache=True, fastmath=False)
def draw(px, pz, py, m, mz, best, ux, uz, cover):
    """Draws the pushed surface from above. px, pz: where each sample went, in output pixels; py: its height."""
    n, w = px.shape
    for j in range(n):
        for i in range(w):
            for half in range(2):
                a, b = (0, 0), ((1, 1) if half == 0 else (0, 1))
                c = (1, 0) if half == 0 else (1, 1)  # (row, column) steps of the corners
                # corners, wrapped round the tile
                j1, i1 = (j + b[0]) % n, (i + b[1]) % w
                j2, i2 = (j + c[0]) % n, (i + c[1]) % w
                x0, z0, h0 = px[j, i], pz[j, i], py[j, i]
                x1 = px[j1, i1] + (m if i + b[1] >= w else 0)
                z1 = pz[j1, i1] + (mz if j + b[0] >= n else 0)
                h1 = py[j1, i1]
                x2 = px[j2, i2] + (m if i + c[1] >= w else 0)
                z2 = pz[j2, i2] + (mz if j + c[0] >= n else 0)
                h2 = py[j2, i2]
                area = (x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)
                if area == 0:
                    continue
                s = 1.0 if area > 0 else -1.0
                inv = 1 / area
                lo_x, hi_x = int(np.ceil(min(x0, x1, x2))), int(np.floor(max(x0, x1, x2)))
                lo_z, hi_z = int(np.ceil(min(z0, z1, z2))), int(np.floor(max(z0, z1, z2)))
                for q in range(lo_z, hi_z + 1):
                    for p in range(lo_x, hi_x + 1):
                        e0 = ((x2 - x1) * (q - z1) - (z2 - z1) * (p - x1)) * s
                        e1 = ((x0 - x2) * (q - z2) - (z0 - z2) * (p - x2)) * s
                        e2 = ((x1 - x0) * (q - z0) - (z1 - z0) * (p - x0)) * s
                        # a pixel exactly on a shared edge belongs to one of the two triangles only
                        if e0 < 0 or e1 < 0 or e2 < 0:
                            continue
                        if e0 == 0 and not ((z2 - z1) * s < 0 or ((z2 - z1) == 0 and (x2 - x1) * s > 0)):
                            continue
                        if e1 == 0 and not ((z0 - z2) * s < 0 or ((z0 - z2) == 0 and (x0 - x2) * s > 0)):
                            continue
                        if e2 == 0 and not ((z1 - z0) * s < 0 or ((z1 - z0) == 0 and (x1 - x0) * s > 0)):
                            continue
                        w0, w1, w2 = e0 * s * inv, e1 * s * inv, e2 * s * inv
                        h = w0 * h0 + w1 * h1 + w2 * h2
                        Q, P = q % mz, p % m
                        cover[Q, P] += 1
                        if h > best[Q, P]:
                            best[Q, P] = h
                            ux[Q, P] = i + w1 * b[1] + w2 * c[1] - (p - P) * w / m
                            uz[Q, P] = j + w1 * b[0] + w2 * c[0] - (q - Q) * n / mz


@njit(cache=True, fastmath=False)
def look(cx, cy, cz, u, v, out):
    """Push, lift and slopes of the spline surface at resting place u, v (in samples)."""
    n, w = cx.shape
    i0, j0 = int(np.floor(u)), int(np.floor(v))
    a, b = u - i0, v - j0
    wx = ((1 - a) ** 3 / 6, (4 - 6 * a * a + 3 * a**3) / 6, (1 + 3 * a + 3 * a * a - 3 * a**3) / 6, a**3 / 6)
    dx = (-((1 - a) ** 2) / 2, (3 * a * a - 4 * a) / 2, (1 + 2 * a - 3 * a * a) / 2, a * a / 2)
    wz = ((1 - b) ** 3 / 6, (4 - 6 * b * b + 3 * b**3) / 6, (1 + 3 * b + 3 * b * b - 3 * b**3) / 6, b**3 / 6)
    dz = (-((1 - b) ** 2) / 2, (3 * b * b - 4 * b) / 2, (1 + 2 * b - 3 * b * b) / 2, b * b / 2)
    for k in range(9):
        out[k] = 0.0
    for q in range(4):
        r = (j0 - 1 + q) % n
        for p in range(4):
            c = (i0 - 1 + p) % w
            k0, kx, kz = wx[p] * wz[q], dx[p] * wz[q], wx[p] * dz[q]
            out[0] += cx[r, c] * k0
            out[1] += cy[r, c] * k0
            out[2] += cz[r, c] * k0
            out[3] += cx[r, c] * kx
            out[4] += cx[r, c] * kz
            out[5] += cz[r, c] * kx
            out[6] += cz[r, c] * kz
            out[7] += cy[r, c] * kx
            out[8] += cy[r, c] * kz


@njit(cache=True, parallel=True, fastmath=False)
def polish(cx, cy, cz, best, ux, uz, squeeze, steps, tol):
    """Newton's method from the drawn answer. cx, cz are in samples. A pixel whose step leads away from the drawn surface keeps the drawn answer."""
    n, w = cx.shape
    mz, m = best.shape
    moved = np.zeros(mz)
    for Q in prange(mz):
        o = np.zeros(9)
        worst = 0.0
        for P in range(m):
            tx, tz = (P + 0.5) * w / m - 0.5, (Q + 0.5) * n / mz - 0.5
            u, v = ux[Q, P], uz[Q, P]
            ok = False
            ou, ov = u, v
            for it in range(steps):
                look(cx, cy, cz, u, v, o)
                fx, fz = u + o[0] - tx, v + o[2] - tz
                a, b, c, d = 1 + o[3], o[4], o[5], 1 + o[6]
                det = a * d - b * c
                if abs(fx) + abs(fz) < tol:
                    ok = True
                    break
                if abs(det) < 1e-4:
                    break
                su, sv = (d * fx - b * fz) / det, (a * fz - c * fx) / det
                r = np.sqrt(su * su + sv * sv)
                if r > 0.75:
                    su *= 0.75 / r
                    sv *= 0.75 / r
                u -= su
                v -= sv
            far = abs(u - ou) + abs(v - ov) > 2.5
            if ok and not far:
                ux[Q, P], uz[Q, P] = u, v
                worst = max(worst, abs(o[1] - best[Q, P]))
                best[Q, P] = o[1]
            else:
                look(cx, cy, cz, ou, ov, o)
            squeeze[Q, P] = (1 + o[3]) * (1 + o[6]) - o[4] * o[5]
        moved[Q] = worst
    return moved.max()


def bake(push_x, lift, push_z, size, resolution=None, exact=True, samples=1):
    """push_x, lift, push_z: rows run along z, columns along x, in the same units as size, the side of the tile.
    resolution: pixels along x of the result (as many as the input).  exact: polish on the smooth surface, or keep the drawn triangles.
    samples: average this many by this many finer pixels into each, for maps coarser than the sea."""
    push_x, lift, push_z = [np.asarray(q, float) for q in (push_x, lift, push_z)]
    n, w = lift.shape
    m = int(resolution or w)
    mz = int(round(m * n / w))
    if samples > 1:
        r = bake(push_x, lift, push_z, size, m * samples, exact)
        down = lambda q: q.reshape(mz, samples, m, samples).mean((1, 3))
        return Baked(
            down(r.height),
            down(r.rest_x),
            down(r.rest_z),
            down(r.squeeze),
            r.sheets.reshape(mz, samples, m, samples).max((1, 3)),
            size,
        )
    cell = size / w
    gx, gz = push_x / cell, push_z / cell
    i, j = np.meshgrid(np.arange(w, dtype=float), np.arange(n, dtype=float))
    best = np.full((mz, m), -np.inf)
    ux, uz = np.zeros((mz, m)), np.zeros((mz, m))
    cover = np.zeros((mz, m), np.int32)
    squeeze = np.ones((mz, m))
    draw((i + gx + 0.5) * m / w - 0.5, (j + gz + 0.5) * mz / n - 0.5, lift, m, mz, best, ux, uz, cover)
    if not np.isfinite(best).all():
        raise ValueError("the sea has a hole when seen from above: is one of the channels missing?")
    polish(smooth(gx), smooth(lift), smooth(gz), best, ux, uz, squeeze, 12 if exact else 0, 1e-9)
    P, Q = np.meshgrid(np.arange(m), np.arange(mz))
    return Baked(
        best, (ux - ((P + 0.5) * w / m - 0.5)) * cell, (uz - ((Q + 0.5) * n / mz - 0.5)) * cell, squeeze, cover, size
    )


@njit(cache=True, parallel=True, fastmath=False)
def _at(c, u, v, out):
    for k in prange(len(u)):
        o = np.zeros(9)
        look(c, c, c, u[k], v[k], o)
        out[k] = o[1]


def sample(field, x, z, size):
    """A tile's value at any place, on the smooth surface through its samples."""
    n, w = field.shape
    cell = size / w
    out = np.empty(np.size(x))
    _at(
        smooth(np.asarray(field, float)),
        np.ravel(np.asarray(x, float)) / cell - 0.5,
        np.ravel(np.asarray(z, float)) / cell - 0.5,
        out,
    )
    return out.reshape(np.shape(x))
