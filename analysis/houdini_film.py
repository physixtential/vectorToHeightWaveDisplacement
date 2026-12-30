"""Films the comparison: the pushed sea, the wrangle's height map and the baker's, and a slice through a breaking crest.

    python analysis/houdini_film.py work/sea work/frames 1-120        then join the pictures with ffmpeg
"""

import glob, os, sys
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from oceanbaker.files import read_exr

W, H, PW, PH, SS = 1920, 1080, 640, 560, 2
SIDE = 70.0  # metres of sea shown


@njit(cache=True)
def paint(scr, col, m, n, img, zb):
    """Triangles of an m by n sheet of points, nearest wins."""
    for j in range(m - 1):
        for i in range(n - 1):
            for h in range(2):
                a = j * n + i
                b, c = (a + 1, a + n + 1) if h == 0 else (a + n + 1, a + n)
                x0, y0, x1, y1, x2, y2 = scr[a, 0], scr[a, 1], scr[b, 0], scr[b, 1], scr[c, 0], scr[c, 1]
                A = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                if abs(A) < 1e-12:
                    continue
                for y in range(max(int(np.ceil(min(y0, y1, y2))), 0), min(int(max(y0, y1, y2)) + 1, img.shape[0])):
                    for x in range(max(int(np.ceil(min(x0, x1, x2))), 0), min(int(max(x0, x1, x2)) + 1, img.shape[1])):
                        u = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / A
                        v = ((x0 - x2) * (y - y2) - (y0 - y2) * (x - x2)) / A
                        w = 1 - u - v
                        if u < 0 or v < 0 or w < 0:
                            continue
                        d = u * scr[a, 2] + v * scr[b, 2] + w * scr[c, 2]
                        if d < zb[y, x]:
                            zb[y, x] = d
                            for k in range(3):
                                img[y, x, k] = u * col[a, k] + v * col[b, k] + w * col[c, k]


def view(P):
    """P: rows, columns, xyz of the shown patch, centred on the origin."""
    m, n = P.shape[:2]
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    N *= np.where(N[..., 1:2] < 0, -1, 1)
    eye = np.array([-46.0, 26.0, 62.0])
    ahead = np.array([0, -5.0, 0]) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    q = P - eye
    d = q @ ahead
    f = 1.42 * PH * SS
    scr = np.stack([PW * SS / 2 + f * (q @ right) / d, PH * SS / 2 - f * (q @ up) / d, d], -1).reshape(-1, 3)
    V = -q / np.linalg.norm(q, axis=-1, keepdims=True)
    sun = np.array([0.55, 0.42, -0.72]) / np.linalg.norm([0.55, 0.42, -0.72])
    c = np.clip((N * V).sum(-1), 0, 1)
    fres = 0.03 + 0.97 * (1 - c) ** 5
    refl = 2 * (N * V).sum(-1, keepdims=True) * N - V
    sky = np.clip(refl[..., 1:2], 0, 1) ** 0.5 * np.array([0.35, 0.55, 0.85]) + 0.12
    spec = np.clip((refl * sun).sum(-1), 0, 1) ** 60
    deep = np.array([0.02, 0.10, 0.14]) + np.clip((N * sun).sum(-1), 0, 1)[..., None] * np.array([0.05, 0.22, 0.26])
    col = deep * (1 - fres[..., None]) + sky * fres[..., None] + 0.7 * spec[..., None]
    img, zb = np.zeros((PH * SS, PW * SS, 3)), np.full((PH * SS, PW * SS), 1e9)
    paint(scr, np.ascontiguousarray(col.reshape(-1, 3)), m, n, img, zb)
    img = np.clip(img, 0, 1) ** (1 / 1.9)
    return (img.reshape(PH, SS, PW, SS, 3).mean((1, 3)) * 255).astype(np.uint8)


def main():
    folder, out, span = sys.argv[1:4]
    a, b = map(int, span.split("-"))
    os.makedirs(out, exist_ok=True)
    font = lambda s: ImageFont.truetype("arial.ttf", s)
    size, n = 200.0, 512
    c = size / n
    # the place where most breaking happens over the whole film, from every tenth frame
    count = np.zeros((n, n))
    for f in sorted(glob.glob(f"{folder}/height_rest.*.exr"))[::10]:
        count += read_exr(f)["G"] < 0.05
    F = np.fft.rfft2(count)
    g = np.exp(-0.5 * (np.minimum(np.arange(n), n - np.arange(n)) * c / 10) ** 2)
    heat = np.fft.irfft2(F * np.fft.rfft2(g[:, None] * g[None]), s=(n, n))
    J, I = np.unravel_index(heat.argmax(), heat.shape)
    half = int(SIDE / 2 / c)
    pad = 24
    row = (J + int(np.argmax(np.convolve(count[(np.arange(-20, 21) + J) % n][:, (np.arange(-60, 61) + I) % n].sum(1), np.ones(3), "same"))) - 20) % n
    gx = (np.arange(-half - pad, half + pad + 1)) * c
    X, Z = np.meshgrid(gx, gx)
    jj, ii = (J + np.arange(-half - pad, half + pad + 1)) % n, (I + np.arange(-half - pad, half + pad + 1)) % n
    at = lambda q: q[np.ix_(jj, ii)].astype(float)
    crop = slice(pad, -pad)
    zrow = ((row - J + n // 2) % n - n // 2) * c
    for k in range(a, b + 1):
        d = np.load(f"{folder}/sea.{k:04d}.npz")
        base = read_exr(f"{folder}/height.{k:04d}.exr")["Y"]
        push = np.stack([X + at(d["push_x"]), at(d["lift"]), Z + at(d["push_z"])], -1)
        maps = [np.stack([X, at(q), Z], -1)[crop, crop] for q in (d["height"], base)]
        page = Image.new("RGB", (W, H))
        D = ImageDraw.Draw(page)
        titles = ("Ocean Evaluate, pushed sideways", "height_from_above.vfl in Houdini", "python -m oceanbaker")
        for i, (P, t) in enumerate(zip([push[crop, crop]] + maps, titles)):
            page.paste(Image.fromarray(view(P)), (i * PW, 50))
            D.text((i * PW + 24, 20), t, font=font(26), fill=(235, 235, 235))
        # slice: height against x at one z, 1:1
        x0, y0, s = 60, 880, 42.0
        wide_x = (W - 2 * x0) / s
        put = lambda x, y: (x0 + (x + wide_x / 2) * s, y0 - y * s)
        clip = lambda x: abs(x) <= wide_x / 2
        big = Image.new("RGB", (W * 2, 460 * 2))
        B = ImageDraw.Draw(big)
        pt = lambda x, y: (2 * put(x, y)[0], 2 * (put(x, y)[1] - 620))
        A, C = push[:-1, :-1].reshape(-1, 3), []
        p00, p01, p10, p11 = push[:-1, :-1], push[:-1, 1:], push[1:, :-1], push[1:, 1:]
        for T in ((p00, p01, p11), (p00, p11, p10)):
            T = np.stack([t.reshape(-1, 3) for t in T], 1)
            side = T[..., 2] > zrow
            for tri in T[side.any(1) & ~side.all(1)]:
                e = []
                for u in range(3):
                    p, q = tri[u], tri[(u + 1) % 3]
                    if (p[2] > zrow) != (q[2] > zrow):
                        w = (zrow - p[2]) / (q[2] - p[2])
                        e.append(p + w * (q - p))
                if len(e) == 2 and clip(e[0][0]) and clip(e[1][0]):
                    B.line([pt(e[0][0], e[0][1]), pt(e[1][0], e[1][1])], fill=(120, 120, 120), width=13)
        r = (row - J + n // 2) % n - n // 2 + half + pad
        for q, colour, wide in ((d["height"], (255, 170, 60), 7), (base, (70, 200, 255), 3)):
            y = at(q)[r]
            B.line([pt(x, h) for x, h in zip(gx, y) if clip(x)], fill=colour, width=wide)
        page.paste(big.resize((W, 460), Image.LANCZOS), (0, 620))
        D = ImageDraw.Draw(page)
        for i, (t, colour) in enumerate((("Slice through the sea, true proportions:", (235, 235, 235)), ("pushed surface", (150, 150, 150)), ("wrangle", (255, 170, 60)), ("baker", (70, 200, 255)))):
            D.text((24 + (0, 500, 720, 860)[i], 632), t, font=font(24), fill=colour)
        D.text((W - 170, 632), f"frame {k}", font=font(24), fill=(235, 235, 235))
        page.save(f"{out}/f.{k:04d}.png")
    print("done", a, b, "centre", J, I, "row", row)


if __name__ == "__main__":
    main()
