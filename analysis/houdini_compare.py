"""Compares the two ways of flattening one Ocean Evaluate sea: the wrangle in Houdini and python -m oceanbaker.

    python analysis/houdini_compare.py exr work/sea                 displacement EXRs (red x, green height, blue z) for the baker
    python -m oceanbaker "work/sea/disp.$F4.exr" --size 200 --out "work/sea/height.$F4.exr" --rest
    python analysis/houdini_compare.py table work/sea               errors, in metres and in percent of the wave height

The truth is the same sea with every wave kept and four times as many samples a side, drawn from above and polished. Needs sea.####.npz from
analysis/houdini_sea.py.
"""

import glob, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from oceanbaker import bake
from oceanbaker.files import read_exr, write_exr


def more(a, times):
    """The same waves on more samples. Sample i stays where it was, at (i + 0.5) of its old width."""
    n = len(a)
    N = n * times
    F = np.fft.fftshift(np.fft.fft2(a))
    F[0] = F[:, 0] = 0  # the shortest wave has no direction
    k = np.arange(-(n // 2), n // 2)
    late = np.exp(2j * np.pi * k * (0.5 / N - 0.5 / n))  # fine sample j sits at (j + 0.5) / N of the side
    G = np.zeros((N, N), complex)
    lo = N // 2 - n // 2
    G[lo : lo + n, lo : lo + n] = F * late[:, None] * late[None]
    return np.fft.ifft2(np.fft.ifftshift(G)).real * times**2


def main():
    do, folder = sys.argv[1:3]
    files = sorted(glob.glob(os.path.join(folder, "sea.*.npz")))
    if do == "exr":
        for f in files:
            d = np.load(f)
            write_exr(f.replace("sea.", "disp.").replace(".npz", ".exr"), {"R": d["push_x"], "G": d["lift"], "B": d["push_z"]})
        return
    ask = [int(q) for q in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    size, rows = 200.0, []
    print("frame  wave  folded%  wrangle-baker rms / 99.9% / worst  | rms from the truth: ignored wrangle baker | worst: wrangle baker | in folds: wrangle baker | finer wrangle")
    for f in files:
        n = int(f.split(".")[-2])
        if ask and n not in ask:
            continue
        d = np.load(f)
        lift = d["lift"].astype(float)
        H = 4 * lift.std()
        w, b = d["height"].astype(float), read_exr(f.replace("sea.", "height.").replace(".npz", ".exr"))["Y"].astype(float)
        t = bake(*(more(d[k].astype(float), 4) for k in ("push_x", "lift", "push_z")), size, 512)
        fold = t.sheets > 1
        rms = lambda q: 100 * np.sqrt(np.mean(q**2)) / H
        top = lambda q: 100 * np.abs(q).max() / H
        fine = f.replace("sea.", "finer.")
        z = np.load(fine)["height"] - t.height if os.path.exists(fine) else None
        r = [H, 100 * fold.mean(), rms(w - b), 100 * np.quantile(np.abs(w - b), 0.999) / H, top(w - b), rms(lift - t.height), rms(w - t.height),
             rms(b - t.height), top(w - t.height), top(b - t.height), rms((w - t.height)[fold]), rms((b - t.height)[fold])]
        rows.append(r)
        print(f"{n:5d}" + " %6.3f" * len(r) % tuple(r) + (f" | {rms(z):.3f} {top(z):.2f}" if z is not None else ""), flush=True)
    print(" mean" + " %6.3f" * len(r) % tuple(np.mean(rows, 0)))
    np.save(os.path.join(folder, f"table_{'part' if ask else 'all'}_{(ask or [0])[0]}.npy"), rows)


if __name__ == "__main__":
    main()
