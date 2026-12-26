"""python -m oceanbaker "disp.$F4.exr" --size 200 --out "height.$F4.exr\" """

import argparse
import glob
import os
import re
import sys
import time
import numpy as np


def number_in(path, number):
    """Puts a frame number into $F4, ####, or %04d."""
    path = re.sub(r"\$F(\d*)", lambda m: str(number).zfill(int(m.group(1) or 1)), path)
    path = re.sub(r"#+", lambda m: str(number).zfill(len(m.group(0))), path)
    return path % number if re.search(r"%0?\d*d", path) else path


def frames_of(path):
    """(number, file) for each picture of a sequence, or the one file."""
    star = re.sub(r"\$F\d*|#+|%0?\d*d", "*", path)
    if "*" not in star:
        return [(None, path)] if os.path.exists(path) else []
    head, tail = star.split("*")[0], star.split("*")[-1]
    found = [(f[len(head) : len(f) - len(tail)], f) for f in glob.glob(star)]
    return sorted((int(n), f) for n, f in found if n.isdigit())


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m oceanbaker",
        description="Turns displacement maps with sideways push into plain height maps that show the same sea.",
        epilog="Without an input it makes a sea: from film with --sea, or from a wind with --wind.",
    )
    p.add_argument("input", nargs="?", help="displacement EXR or sequence: $F4, #### or %%04d for the frame")
    p.add_argument("--size", type=float, help="side of the tile, in the units of the map")
    p.add_argument("--out", default="height.$F4.exr")
    p.add_argument("--order", default="rgb", help="channels that hold x, height, z (rgb)")
    p.add_argument("--scale", type=float, default=1.0, help="multiplies the map")
    p.add_argument("--flip", action="store_true", help="the top row of the map is the far side")
    p.add_argument("--resolution", type=int, help="pixels a side (as the input)")
    p.add_argument(
        "--samples",
        type=int,
        default=1,
        help="average this many by this many finer pixels, for maps coarser than the sea",
    )
    p.add_argument(
        "--rest",
        action="store_true",
        help="also write where each pixel's water came from (red x, blue z) and how squeezed it is (green), to carry foam and colour along",
    )
    p.add_argument("--sea", help="sea.npz of the Ocean from video project")
    p.add_argument("--wind", type=float, help="wind in m/s for a made up sea")
    p.add_argument("--fetch", type=float, default=200.0, help="km of open water (200)")
    p.add_argument("--height", type=float, help="significant wave height for --wind (what the wind makes)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--chop", type=float, default=1.0, help="for made up and filmed seas: 1 is what water does")
    p.add_argument("--frames", default="1-1", help="for made up and filmed seas, such as 1-240")
    p.add_argument("--fps", type=float, default=24.0)
    q = p.parse_args(argv)
    from . import bake, read_push, write_exr, load_sea, wind_sea

    if q.input:
        jobs = frames_of(q.input)
        if not jobs:
            p.error(f"no pictures found for {q.input}")
        if not q.size:
            p.error("give --size, the side of the tile")
        get = lambda n, f: (read_push(f, q.order, q.scale, q.flip), q.size)
    elif q.sea or q.wind:
        sea = (
            load_sea(q.sea)
            if q.sea
            else wind_sea(q.size or 200.0, q.resolution or 512, q.wind, q.fetch * 1e3, seed=q.seed, height=q.height)
        )
        a, b = (q.frames.split("-") + [q.frames])[:2]
        jobs = [(n, None) for n in range(int(a), int(b) + 1)]
        get = lambda n, f: (sea.at((n - 1) / q.fps, q.chop), sea.size)
        print(f"waves {sea.wave_height:.2f} m high on a tile of {sea.size:g} m")
    else:
        p.error("give a displacement map, --sea or --wind")
    if len(jobs) > 1 and number_in(q.out, 1) == number_in(q.out, 2):
        p.error("--out needs $F4 to hold more than one frame")
    os.makedirs(os.path.dirname(os.path.abspath(q.out)), exist_ok=True)
    t0 = time.time()
    low, high = np.inf, -np.inf
    for n, f in jobs:
        (x, h, z), size = get(n, f)
        r = bake(x, h, z, size, q.resolution, samples=q.samples)
        turn = (lambda a: a[::-1]) if q.flip else (lambda a: a)
        path = number_in(q.out, 1 if n is None else n)
        low, high = min(low, r.height.min()), max(high, r.height.max())
        write_exr(path, {"Y": turn(r.height)})
        if q.rest:
            a, b = os.path.splitext(path)
            a, dot, num = a.rpartition(".") if a.rpartition(".")[2].isdigit() else (a, "", "")
            write_exr(f"{a}_rest{dot}{num}{b}", {"R": turn(r.rest_x), "G": turn(r.squeeze), "B": turn(r.rest_z)})
        wrong = (
            f", without the push it would be wrong by up to {np.abs(r.height - h).max():.3f}"
            if r.height.shape == h.shape
            else ""
        )
        print(
            f"{path}: height {r.height.min():.3f} to {r.height.max():.3f}, turned over on {100 * r.folded:.2f}% of the tile{wrong}",
            flush=True,
        )
    print(
        f"{len(jobs)} frame{'s' * (len(jobs) > 1)} in {time.time() - t0:.1f} s. Range over all frames: {low:.3f} to {high:.3f}"
    )


if __name__ == "__main__":
    main()
