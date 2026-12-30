"""Loads the baked height maps back into Houdini and lays them over the wrangle's surface: which way up does Houdini read them?

    hython analysis/houdini_back.py work/sea 1,60,120
"""

import os, sys
import hou, numpy as np

folder, frames = os.path.abspath(sys.argv[1]).replace("\\", "/"), [int(f) for f in sys.argv[2].split(",")]
N, S = 512, 200.0
c = S / N
g = hou.node("/obj").createNode("geo")
k = g.createNode("grid")
k.setParms(dict(sizex=S - c, sizey=S - c, rows=N, cols=N, tx=-c / 2, tz=-c / 2))
w = g.createNode("attribwrangle")
w.setInput(0, k)
for f in frames:
    want = np.load(f"{folder}/sea.{f:04d}.npz")["height"]
    for name, v in (("v along +z", "v"), ("v along -z", "1 - v")):
        w.parm("snippet").set(
            f'float u = (@P.x + {S / 2 + c / 2}) / {S}, v = (@P.z + {S / 2 + c / 2}) / {S};\n'
            f'vector q = colormap("{folder}/height.{f:04d}.exr", u, {v}, "filter", "point"); @P.y = q.x;'
        )
        if w.errors():
            sys.exit(w.errors())
        have = np.frombuffer(w.geometry().pointFloatAttribValuesAsString("P"), np.float32).reshape(N, N, 3)[..., 1]
        print(f"frame {f}, {name}: {100 * np.sqrt(np.mean((have - want) ** 2)) / 5.56:.3f}% of the wave height from the wrangle", flush=True)
