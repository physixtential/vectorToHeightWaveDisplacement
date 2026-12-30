# Ocean baker

Sharp wave crests come from pushing water sideways, and a height map cannot store a push. This finds the height map that shows the same
sea anyway, breaking crests included, so renderers, terrain systems and games that only take heights get the sharp shape too.

![Left half: the push ignored, floats hang off the surface. Right half: baked, floats sit on it](docs/slab.jpg)

Both halves are plain height maps. The floats ride the real, pushed water. Open `page/index.html` in a browser for the live version.

## Use it

```
pip install -r requirements.txt

# a displacement EXR sequence (Houdini, or any package): x in red, height in green, z in blue
python -m oceanbaker "disp.$F4.exr" --size 200 --out "height.$F4.exr" --rest

# a sea recovered from film by the Ocean from video project (spectrumExtraction)
python -m oceanbaker --sea sea/sea.npz --frames 1-240 --out "height.$F4.exr"

# a made up sea: 12 m/s of wind, 3 m waves
python -m oceanbaker --wind 12 --height 3 --size 200 --frames 1-240 --out "height.$F4.exr"
```

| Option | What it does |
|---|---|
| `--rest` | also writes where each pixel's water came from (red x, blue z) and how squeezed it is (green, near 0 at a sharp crest). Foam and colour painted on the resting sea can then follow the water |
| `--order rbg` | height is in blue |
| `--flip` | the top row of the map is the far side |
| `--resolution`, `--samples` | another size for the result; average several finer pixels into each when it is coarser than the sea |
| `--chop` | for made up and filmed seas: 1 is what water does |

From Python:

```python
from oceanbaker import bake, wind_sea
sea = wind_sea(size=200, n=512, wind=12)
push_x, lift, push_z = sea.at(t=3.0, chop=1.0)
result = bake(push_x, lift, push_z, size=200)      # result.height, rest_x, rest_z, squeeze, sheets
```

A handful of waves given by formula go through `ocean_baker.py`, with the same calls as before.

In real time: `shaders/bake.glsl` holds the same method for WebGL 2 or OpenGL. In Houdini: `houdini/height_from_above.vfl` drops rays onto
the pushed sea.

## Next to Houdini

One Ocean Evaluate sea in Houdini 22.0.508: 25 m/s of wind, 5.6 m waves, chop 1.8, a 200 m tile of 512 by 512, 120 frames. 0.27% of the tile lies under
a breaking crest. Error in percent of the wave height, mean over all frames (film: `docs/houdini_compare.mp4`):

| | Average | Average in the folds | Worst pixel, mean over frames |
|---|---|---|---|
| Push ignored | 13.9 | | |
| `height_from_above.vfl` in Houdini | 0.32 | 2.1 | 20 |
| `python -m oceanbaker` | 0.16 | 2.1 | 20 |
| The two against each other | 0.25 | | 13 |

The truth is the same sea with four times as many samples a side, its waves put back exactly, baked. The worst pixels are the lip of a breaking crest, where
half a pixel decides between top and trough. Both ways are equally good there.

```
hython analysis/houdini_sea.py work/sea --frames 1-120
python analysis/houdini_compare.py exr work/sea
python -m oceanbaker "work/sea/disp.$F4.exr" --size 200 --out "work/sea/height.$F4.exr" --rest
python analysis/houdini_compare.py table work/sea
```

- Ocean Evaluate's samples sit on the grid lines, at -size / 2 + i cells, not in the middle of the cells. Read them there: half a cell off, the
  shortest waves are lost. The tile of the height map then starts half a cell before -size / 2.
- The EXRs above are written from the points (x in red, height in green, z in blue, rows along +z), so they need neither `--order` nor `--flip`.
- Back in Houdini, the first row of a picture is v = 1. For the maps above read `colormap(file, u, 1 - v)` with v along +z; with 1 - v the map lies
  0.25% from the wrangle, without it 32% (`hython analysis/houdini_back.py work/sea 1,60,120`). Or write the displacement with its top row on the far side
  and bake with `--flip`: then v runs along +z.
- Do not use Ocean Evaluate's own "Save to Disk" with an Apprentice licence: it stamps the Houdini logo into the heights. Which `--order` and `--flip`
  that export needs is still open; on this machine it crashed Houdini on four of five tries.

## How far off it is

Error in percent of the wave height, on a 200 m tile of 512 by 512, against the same sea computed four times finer
(`python analysis/compare.py`):

| Method | Fresh wind, average | worst | Breaking storm, average | worst |
|---|---|---|---|---|
| Push ignored | 3.9 | 34 | 10.9 | 65 |
| One step back | 0.43 | 11 | 3.0 | 46 |
| Four steps back (usual in games) | 0.29 | 1.7 | 0.67 | 26 |
| Drawn from above only | 0.32 | 1.9 | 0.22 | 6.7 |
| **Baked: drawn, then polished** | **0.04** | **0.2** | **0.03** | **7.1** |

Average is root mean square. In a breaking storm the worst pixels lie on the drop below a crest, where half a pixel changes everything.
If your sea never breaks, four steps back is good enough and simpler.

One 512 by 512 map takes about 0.13 s on four processor cores.

## How it works

1. The pushed surface is drawn from straight above and the highest triangle wins at each pixel. Folds sort themselves out.
2. Newton's method then moves each pixel to the exact place on the smooth surface between the samples. Doubling the samples cuts the error
   sixteen times.

What a height map cannot hold is the water and air under an overhang. The map takes the top layer and drops down the face.

## Checks

`python -m pytest tests` compares with a steep wave and a breaking wave solved from their formulas, with points of water carried along by the
push, and with the volume of water, which has to stay the same. `python tools/check_shader.py` runs the shader in a headless browser and
compares it with Python: 99 in 100 pixels agree within 0.3% of the wave height, the difference being the simpler curve between samples.

## The March 2026 version

It is in `legacy/`, with its four films. It stopped with an error on any breaking crest (27 of 40 random 3 m storms), took only waves given by
formula, and its Stokes waves counted the second harmonic twice. The old calls still work and now give the right shape.
