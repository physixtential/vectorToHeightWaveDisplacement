---
name: Ocean baker
summary: Turns choppy seas (sideways displacement) into plain height maps that show the same surface, breaking crests included.
state: works, checked in Houdini
updated: 2026-12-30
live: https://claude.ai/artifact/FfZEe1CaAcAaL5VBaaqesU
next: Turn on GitHub Pages for page/ if the live sea should have a public address, and time the shader on a graphics card.
---
# Status

**Where it stands.** The baking core, the command line for EXR sequences, made up and filmed seas, the WebGL shader and the live page work and
are tested. The March 2026 calls still work through `ocean_baker.py`.

In Houdini 22 the wrangle and `python -m oceanbaker` give the same surface: 0.25% of the wave height apart on average over 120 frames of a breaking sea,
13% at the worst pixel of an ordinary frame (31% in the worst frame), on the lip of a crest. Loaded back into Houdini the baked map lands in the same place. The film is `docs/houdini_compare.mp4`, the numbers are in `README.md`.

**Next**
1. Turn on GitHub Pages for `page/` if the live sea should have a public address.
2. Time the shader on a real graphics card.
3. With a licence other than Apprentice: does Ocean Evaluate's own "Save to Disk" need `--order` or `--flip`? Apprentice stamps its logo into that file.

**Not done.** The shader has not run on a real graphics card and was not timed. The height field form of the wrangle (its last line) was not run.

**Resume with Claude.** "Read STATUS.md in the ocean baker (repository vectorToHeightWaveDisplacement, branch claude/next-2027) and do the first
item under Next."

## Log
- 2026-12-30: first run in Houdini (22.0.508, Apprentice). The wrangle works unchanged. Compared with the baker on 120 frames, breaking crests
  included. New: `analysis/houdini_sea.py`, `houdini_compare.py`, `houdini_back.py`,
  `houdini_film.py`. Pixels the wrangle marks as `turned` are crests that looped over.
- 2026-12-25: new core that draws from above and polishes, EXR in and out, seas from film, shader, live page, tests, CI. March version moved to
  `legacy/`.
- 2026-03: first version, Newton's method on waves given by formula.
