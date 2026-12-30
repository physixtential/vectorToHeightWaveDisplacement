"""One Ocean Evaluate sea in Houdini: its displacement, and what houdini/height_from_above.vfl makes of it.

    hython analysis/houdini_sea.py work/sea --frames 1-120 --chop 1.8
    hython analysis/houdini_sea.py work/sea --frames 1,60,120 --finer 4      the same rays on a sea with 4 by 4 times the points

Writes sea.####.npz (push and lift at the samples, height, rest, missed and turned from the wrangle), or finer.####.npz (height only).
Read by analysis/houdini_compare.py. Points are read from the geometry, because an Apprentice licence stamps its logo into Ocean Evaluate's own EXR.
"""

import argparse, os, sys, time
import hou, numpy as np

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--frames", default="1-120")
p.add_argument("--finer", type=int, default=1)
p.add_argument("--chop", type=float, default=1.8)
p.add_argument("--wind", type=float, default=25)
p.add_argument("--amp", type=float, default=2)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--hip")
q = p.parse_args(sys.argv[1:])
N, S, PAD = 512, 200.0, 32  # samples a side, metres a side, samples of sea beyond the tile
c = S / N
frames = range(int(q.frames.split("-")[0]), int(q.frames.split("-")[1]) + 1) if "-" in q.frames else [int(f) for f in q.frames.split(",")]
os.makedirs(q.out, exist_ok=True)
g = hou.node("/obj").createNode("geo", "sea")


def grid(name, cells, step):
    """Points on Ocean Evaluate's own samples, which sit on -S/2 + i c."""
    k = g.createNode("grid", name)
    k.setParms(dict(sizex=cells * c, sizey=cells * c, rows=round(cells * c / step) + 1, cols=round(cells * c / step) + 1, tx=-c / 2, tz=-c / 2))
    return k


sp = g.createNode("oceanspectrum", "spectrum")
sp.setParms(dict(res=9, gridsize=S, windspeed=q.wind, fetch=60, ampscale=q.amp, chopscale=q.chop, seed=q.seed))
flat = grid("flat", N - 1, c)
wide = grid("wide", N - 1 + 2 * PAD, c / q.finer)
rest = g.createNode("attribwrangle", "rest")
rest.setInput(0, wide)
rest.parm("snippet").set("v@rest = @P;")
sea = g.createNode("oceanevaluate::2.0", "evaluate")
sea.setInput(0, rest)
sea.setInput(1, sp)
sea.parm("time").deleteAllKeyframes()
sea.parm("time").setExpression("($F - 1) / 24")
drop = g.createNode("attribwrangle", "height_from_above")
drop.setInput(0, flat)
drop.setInput(1, sea)
drop.parm("snippet").set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "houdini", "height_from_above.vfl")).read())
if q.hip:
    drop.setDisplayFlag(True)
    hou.playbar.setFrameRange(1, 120)
    hou.hipFile.save(q.hip)
get = lambda n, a, k=3: np.frombuffer(n.geometry().pointFloatAttribValuesAsString(a), np.float32).reshape(-1, k)
whole = lambda n, a: np.array(n.geometry().pointIntAttribValues(a), np.uint8)
m = N + 2 * PAD
for f in frames:
    hou.setFrame(f)
    t0 = time.time()
    sea.geometry()
    t1 = time.time()
    drop.cook(force=True)
    if drop.errors():
        sys.exit(drop.errors())
    t2 = time.time()
    h = get(drop, "P")[:, 1].reshape(N, N)
    missed = whole(drop, "missed").reshape(N, N)
    if q.finer > 1:
        np.savez(f"{q.out}/finer.{f:04d}.npz", height=h)
    else:
        d = (get(sea, "P") - get(sea, "rest")).reshape(m, m, 3)
        repeats = np.abs(d[:PAD] - d[N : N + PAD]).max()
        d = d[PAD : PAD + N, PAD : PAD + N]
        np.savez(f"{q.out}/sea.{f:04d}.npz", push_x=d[..., 0], lift=d[..., 1], push_z=d[..., 2], height=h, missed=missed,
                 turned=get(drop, "turned", 1).reshape(N, N) > 0, rest=get(drop, "rest").reshape(N, N, 3), corner=-S / 2 - c / 2, size=S)
        print(f"{f}: repeats within {repeats:.1e}, largest push {np.abs(d[..., ::2]).max():.2f}, turned {(get(drop, 'turned', 1) > 0).mean():.4f}", end=" ")
    print(f"frame {f}: missed {missed.sum()}, sea {t1 - t0:.2f} s, wrangle {t2 - t1:.2f} s", flush=True)
