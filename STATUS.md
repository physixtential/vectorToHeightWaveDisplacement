---
name: Ocean baker
summary: Turns choppy seas (sideways displacement) into plain height maps that show the same surface, breaking crests included.
state: works, not yet tried in Houdini
updated: 2026-12-25
live: https://claude.ai/artifact/FfZEe1CaAcAaL5VBaaqesU
next: Run houdini/height_from_above.vfl on an Ocean Evaluate sea in Houdini and compare it with python -m oceanbaker.
---
# Status

**Where it stands.** The baking core, the command line for EXR sequences, made up and filmed seas, the WebGL shader and the live page work and
are tested. The March 2026 calls still work through `ocean_baker.py`.

**Next**
1. In Houdini: write an Ocean Evaluate displacement as EXR (x, height, z), bake it, load the height back, and lay both over each other. Note
   which of `--order` and `--flip` your export needs and write it in the README.
2. Run `houdini/height_from_above.vfl` on the same sea.
3. Turn on GitHub Pages for `page/` if the live sea should have a public address.

**Not done.** Nothing was run in Houdini or on a real graphics card (the shader ran in a headless browser on the processor). The shader was not
timed.

**Resume with Claude.** "Read STATUS.md in the ocean baker (repository vectorToHeightWaveDisplacement, branch claude/next-2027) and do the first
item under Next."

## Log
- 2026-12-25: new core that draws from above and polishes, EXR in and out, seas from film, shader, live page, tests, CI. March version moved to
  `legacy/`.
- 2026-03: first version, Newton's method on waves given by formula.
