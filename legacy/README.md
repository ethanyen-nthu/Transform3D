# Legacy: the first converter (no AI)

`drawing_to_3d.py` was the first version. It needs no AI model and no download: it inflates a flat drawing
into a soft 3D shape using only numpy, scipy, trimesh and Pillow. It is simpler to set up but rougher than the main converter: it only knows the drawing's outline and
guesses everything else.

```bash
pip install numpy scipy trimesh pillow
python legacy/drawing_to_3d.py sword.png flat
```

Shapes: `puffy` (soft and chunky, default), `round` (spun round a vertical axis: bottles, potions) and
`flat` (a slab with rounded edges: swords, shields). It needs a plain or see-through background. See the
comment at the top of the script for the options. The result is kept here for reference; use `transform3d/`
for anything serious.
