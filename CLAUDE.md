# Ocean baker

Start with `STATUS.md`, then `README.md`.

- `oceanbaker/bake.py` is the reference. `shaders/bake.glsl` and the copy inside `page/index.html` hold the same method for the graphics card.
  Change both, then run `python tools/check_shader.py` (it fails if the two shader texts differ).
- Conventions: rows run along z, columns along x, pixel i sits at (i + 0.5) / n of the side, tiles repeat. Pushes and heights in the same unit
  as the size.
- `python -m pytest tests` takes a few seconds. After changing the core also run `python analysis/compare.py` and update the table in `README.md`
  and in the page.
- `ocean_baker.py` keeps the March 2026 calls alive; `legacy/test_*.py` check them (run with `PYTHONPATH=.`).
- Seas recovered from film come from the spectrumExtraction repository as `sea.npz`; `load_sea` moves their origin from the middle of the square
  to its corner.
- Say what was measured and what has not been run in Houdini. Writing: no em dashes, plain words.

## Wrapping up

When the owner says "wrap up", and at the end of a longer stretch of work: bring `STATUS.md` up to date, commit and push to a branch.
Then update this project's record in the owner's private Claude artifact "Project hub", document `projects/ocean-baker`: `next`, `state`,
`updated` (the date) and one line in `log`. Say so if you cannot reach it.
