"""How far off are the usual ways of turning a pushed sea into a height map? Prints the table in README.md. Needs scipy.

The truth is the same sea computed four times finer from its own waves, drawn from above, polished, and read at the same pixels.
"""

import os
import sys
import time
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from oceanbaker import bake, wind_sea, Sea


def steps_back(x, h, z, size, steps):
    """Reads the push where the pixel is, steps back by it, reads again, and so on, with plain straight-line look-ups."""
    n = len(h)
    cell = size / n
    look = lambda f, u, v: map_coordinates(f, [v, u], order=1, mode="grid-wrap")
    i, j = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    u, v = i, j
    for _ in range(steps):
        u, v = i - look(x, u, v) / cell, j - look(z, u, v) / cell
    return look(h, u, v)


def finer(sea, times):
    n = len(sea.waves)
    N = n * times
    keep = np.r_[0 : n // 2, N - n // 2 : N]
    s = Sea(np.zeros((N, N), complex), np.zeros((N, N)), sea.size)
    s.waves[np.ix_(keep, keep)] = sea.waves
    s.turn[np.ix_(keep, keep)] = sea.turn
    return s


def main(size=200.0, n=512):
    bake(*wind_sea(size, 64).at(), size)  # compile first, so the times are fair
    for name, wind, chop in (("Fresh wind", 10, 1.0), ("Strong wind, sharpened", 15, 1.6), ("Breaking storm", 20, 2.6)):
        sea = wind_sea(size, n, wind, 60e3, shortest=1.0)
        d = sea.at(3.0, chop)
        true = bake(*finer(sea, 4).at(3.0, chop), size, n)
        high = sea.wave_height
        rows = []
        for label, make in (
            ("Push ignored", lambda: d[1]),
            ("One step back", lambda: steps_back(*d, size, 1)),
            ("Four steps back", lambda: steps_back(*d, size, 4)),
            ("Drawn from above only", lambda: bake(*d, size, exact=False).height),
            ("Drawn, then polished", lambda: bake(*d, size).height),
        ):
            t = time.time()
            off = np.abs(make() - true.height) / high * 100
            rows.append((label, np.sqrt(np.mean(off**2)), np.quantile(off, 0.99), off.max(), 1e3 * (time.time() - t)))
        print(
            f"\n{name}: {wind} m/s, chop {chop}, waves {high:.2f} m, turned over on {100 * true.folded:.3f}% of the tile. Error in percent of the wave height\n{'':24s}{'average':>9s}{'99 in 100':>11s}{'worst':>8s}{'ms':>7s}"
        )
        for r in rows:
            print(f"{r[0]:24s}{r[1]:9.3f}{r[2]:11.3f}{r[3]:8.1f}{r[4]:7.0f}")


if __name__ == "__main__":
    main()
