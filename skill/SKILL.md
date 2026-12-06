---
name: picture-to-3d
description: Turn a 2D picture or drawing of an item (sword, dagger, hammer, axe, spear, scythe, staff, potion, shield, chest, new kinds of weapon and so on) into a cartoon-style, hand-held 3D .glb on the person's own computer with Stable Fast 3D, free and in seconds per picture. Use this whenever someone wants a 3D model, game item, prop or weapon made from a picture, sketch, icon or concept art, wants this converter set up on a computer, or says a converted model came out flat, glossy, dark on the sides or the wrong shape, even if they never say "skill" or "Stable Fast 3D".
---

# Picture to 3D item

An AI model (Stable Fast 3D, "SF3D") guesses a shape from one picture. The scripts here then make that
rough result usable: they work out what the item is, give it a fitting depth, paint the original
picture back onto it, and export a matte cartoon `.glb`. It is automatic. Do not hand-model items.

| File | Job |
|---|---|
| `scripts/fast3d.py` | Loads the AI once, converts pictures |
| `scripts/shapes.py` | Recognises the item and sets its front-to-back shape |
| `scripts/toon.py` | Painting, cartoon outline, `.glb` export |
| `scripts/sides.py` | Designs the side surfaces |

Keep the four scripts together in one folder.

## Where it has to run

SF3D must run directly on the person's computer so it can use the graphics chip. A sandbox, virtual
machine or cloud shell cannot do that. If that is all you have, give the person the commands to paste
into their own terminal and read the output they send back.

## Set up (once per computer)

First check whether it is already there: a `stable-fast-3d` folder with a `.venv` inside. If so, skip
to Convert.

The official steps are at https://github.com/Stability-AI/stable-fast-3d and win over this summary,
because they change.

1. Python 3.11 is known to work. Mac and Linux:
   ```bash
   cd ~
   git clone https://github.com/Stability-AI/stable-fast-3d
   cd stable-fast-3d
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -U setuptools==69.5.1 wheel
   pip install torch torchvision
   pip install -r requirements.txt scipy
   ```
   A Mac also needs the OpenMP runtime, and Windows (experimental) needs Visual Studio 2022 and a
   PyTorch build that matches its CUDA version. The SF3D page explains both.
2. The model is gated. The person requests access at
   https://huggingface.co/stabilityai/stable-fast-3d, creates a read token, and runs
   `huggingface-cli login`. They type the token into their own terminal. Never ask them to paste it
   into a chat.
3. Copy the four scripts to a folder that will stay put, for example `~/draw3d/`.

The first run downloads about 6 GB of model files. On a slow connection it may stop with a
`ReadTimeout`; run it again with `HF_HUB_DOWNLOAD_TIMEOUT=60` and it carries on.

## Convert

Keep it open for many pictures (loading takes about half a minute, then each picture is quick):

```bash
~/stable-fast-3d/.venv/bin/python ~/draw3d/fast3d.py
```

Wait for `Ready`, drag a picture in, press Enter. `q` quits.

Or convert and exit, which suits you when you can run commands yourself:

```bash
~/stable-fast-3d/.venv/bin/python ~/draw3d/fast3d.py /path/to/picture.png
```

On Windows the interpreter is `.venv\Scripts\python.exe`. If SF3D lives elsewhere, set `SF3D_DIR` to
its folder. The result is `<picture name>_3d.glb` next to the picture, replacing any earlier one.

## Check the shape it chose

Each picture prints a line such as `looks like: a sword -> blade shape`. Read it. If the guess is
wrong, convert again with the right word after the picture.

| Word | Shape | Typical items |
|---|---|---|
| `sword` | sharp edges, raised middle, round grip, flat guard | sword, dagger, knife, katana |
| `hammer` | square head, round handle | hammer, mallet |
| `axe` | sharp cutting edge, thick by the shaft | axe, pickaxe |
| `weapon` | nothing much thicker than its own shaft; used when unsure | spear, scythe, trident, flail, whip, crossbow, gun, invented weapons |
| `round` | round all the way through | wand, staff, bottle, cup, fruit, bow |
| `flat` | thin with soft edges | shield, coin, key, amulet |
| `box` | flat faces, square edges | book, chest, crate |
| `other` | gentle puff | creature, hat, clothing, plant |

Weapon thickness is worked out from the width of the item's own handle, so a new kind of weapon still
gets sensible proportions. A thick black outline round the drawing is replaced by the model's own
outline, so it does not smear across the sides.

The sides are their own surface, built from the front picture at true scale: thick parts keep the
picture's rims and middle (so gems and straps carry round), round parts continue the cross-section
with a cel highlight, and square parts get a bevel and framed panels. This is a designed guess from
one front view, not what the real back or side of the item looks like.

Other words: `thick` or `thin` change the depth, `asis` keeps the AI's own depth, `noback` stops the
front picture being copied to the back (use it for faces, characters or lettering). `cpu` runs
without the graphics chip.

## Pictures that work best

One item, all of it visible, seen straight from the front, drawn upright, on a plain or see-through
background. Upright is still the safest. The back is a copy of the front, because the picture shows
nothing else.

## Using the .glb

Open it in any glTF viewer to check it from the side as well as the front. Materials are unlit, so it
looks flat-coloured in any lighting. The dark edge is a separate part named `outline`; delete it if a
game shows it as a black shell. The file has no skeleton or animation.

## When something goes wrong

| What happens | What to do |
|---|---|
| Hangs after `After Remesh`, or stops after 120 s | Add `cpu` to the command (slower, reliable) |
| 401 or 403 while downloading | Model access not granted yet, or not logged in (setup step 2) |
| `item recognition is off` | Conversion still works; type the shape word each time and note the error |
| Too flat or too fat | `thick`, `thin`, or a different shape word |
| Wrong or busy detail on the sides | Try the right shape word; trim and panels are set in `sides.py` |
| Background ends up on the model | Use a picture with a plainer background, or remove it first |

## Changing the look

`INK` and `OUTLINE` at the top of `toon.py` set the outline. Depths for each shape are in
`wanted_depth` in `shapes.py`; the item names it recognises are in `THINGS`. Edits to depths and
painting apply to the next picture; changes to `THINGS` need a restart. Keep changes general to a
kind of item, not tuned to one picture.

## What is and isn't proven

- Measured with an earlier version of the styling step on a 32 GB Apple-silicon Mac: ready in about
  30 s, then about 5 s per picture, using the graphics chip. The current styling step does more work
  and took about 2.5 to 3 s in a cloud test; it has not been timed on a Mac.
- Shapes and sides were tested on one real AI dagger shape, one real ornate item and several simple
  stand-in shapes, not on a wide set. How often the item is recognised correctly has not been
  measured, so check the `looks like` line.
- Windows and Linux have not been tried with these scripts.
- SF3D has its own licence (Stability AI Community License). Personal use is free; commercial use is
  free under US$1M yearly revenue but requires registering. Check it before selling anything:
  https://stability.ai/community-license
