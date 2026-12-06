# Transform3D

Turn one 2D picture of an item (a sword, hammer, staff, shield, a weapon nobody has invented yet) into a
cartoon-style 3D model you can hold in a game, as a `.glb` file. It runs on your own computer, it is free,
and it aims for a few seconds per picture.

![A dagger, an ornate cup, a scythe and a spear, made from flat pictures](examples/images/results.png)

*Left to right: a dagger (front, angled), an ornate cup (front, angled), and a scythe and a spear that were
drawn only to test new kinds of weapon.*

## What it does

An AI model, [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) (SF3D), guesses a rough 3D
shape from the picture. On its own the result is often puffy, glossy and shapeless. Transform3D's scripts
then make it usable, automatically and the same way for every kind of item:

1. **Works out what the item is** (sword, hammer, axe, staff, shield, box, creature, or "some other weapon")
   and gives it a fitting thickness: sharp edges and a raised middle on a blade, a square head on a hammer,
   round handles, flat shields. Thickness is measured from the item's own handle, so new kinds of weapon
   still get sensible proportions.
2. **Paints your original picture** on the front and back, so the detail stays sharp.
3. **Designs the sides** as their own surface, at true scale (trim, panels, the item's own details), instead
   of smearing the front picture round the edge.
4. **Gives it a cartoon finish**: matte, unlit colour and a thin dark outline as a separate part.

Nothing is tuned to one picture and nothing is hand-modelled.

## Stable Fast 3D alone vs Transform3D

![The same cup picture: Stable Fast 3D's own output next to Transform3D's result](examples/images/cup_sf3d_vs_transform3d.png)

*One picture, two results. Middle: the model Stable Fast 3D makes by itself, shown with lighting. Right: the
Transform3D result, which is unlit. The cup is the hardest example here: in the angled view its side still
shows stretched swirls.*

| | Stable Fast 3D alone | Transform3D |
|---|---|---|
| Shape | Its own depth guess, often puffy, for every kind of item | Recognises the item type and sets a thickness that suits it |
| Colours | Its own texture, which comes out soft and blurry | Your original picture painted on, so detail stays sharp |
| Sides | Whatever the AI guesses | Designed from the item's outline at true scale |
| Look | Shiny, metallic-looking material | Matte, flat colour with a dark outline |
| Speed | Its standard script loads the AI on every run | Loads the AI once and keeps it for the next pictures |

Stable Fast 3D alone does two things better. It makes a realistic material that reacts to light, and it guesses
the back itself, while Transform3D copies the front onto the back. If you want its raw depth, add `asis` after
the picture.

## Quick start

Transform3D needs SF3D and its Python environment, because it reuses the AI that SF3D already loads.

1. **Install SF3D.** Follow <https://github.com/Stability-AI/stable-fast-3d> (Python 3.11 is known to work).
   In short:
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
2. **Get access to the model.** It is gated: request access at
   <https://huggingface.co/stabilityai/stable-fast-3d>, create a read token, and run `huggingface-cli login`.
   Type the token into your own terminal; never paste it anywhere else.
3. **Get Transform3D and run it with SF3D's Python:**
   ```bash
   git clone https://github.com/<your-account>/Transform3D
   ~/stable-fast-3d/.venv/bin/python Transform3D/transform3d/fast3d.py
   ```
   Wait for `Ready`, then drag a picture into the terminal and press Enter. `q` quits.
   The result is `<picture name>_3d.glb` next to the picture.

   To convert and exit instead:
   ```bash
   ~/stable-fast-3d/.venv/bin/python Transform3D/transform3d/fast3d.py picture.png
   ```
   If SF3D is not in `~/stable-fast-3d`, set `SF3D_DIR` to its folder. Add `cpu` to skip the graphics chip.

The first run downloads several GB of model files. If it stops with a `ReadTimeout`, run it again with
`HF_HUB_DOWNLOAD_TIMEOUT=60`.

## Choosing the shape

Each picture prints a line like `looks like: a sword -> blade shape`. If the guess is wrong, type the right
word after the picture (for example `hammer`, or `weapon thick`).

| Word | Shape | Typical items |
|---|---|---|
| `sword` | sharp edges, raised middle, round grip, flat guard | sword, dagger, knife, katana |
| `hammer` | square head, round handle | hammer, mallet |
| `axe` | sharp cutting edge, thick by the shaft | axe, pickaxe |
| `weapon` | nothing much thicker than its own shaft; used when unsure | spear, scythe, trident, flail, crossbow, invented weapons |
| `round` | round all the way through | wand, staff, bottle, cup, fruit, bow |
| `flat` | thin with soft edges | shield, coin, key, amulet |
| `box` | flat faces, square edges | book, chest, crate |
| `other` | gentle puff | creature, hat, clothing, plant |

Other words: `thick` / `thin` change the depth, `asis` keeps the AI's own depth, `noback` stops the front
picture being copied onto the back (use it for faces, characters or lettering).

Best input: one item, all of it visible, seen straight from the front, drawn upright, on a plain or
see-through background.

## Using the result

Open the `.glb` in any glTF viewer. The material is unlit, so it looks the same in any lighting. The dark
edge is a separate part called `outline`; delete it if your game shows it as a black shell. There is no
skeleton or animation.

## What is in this repository

| Path | What it is |
|---|---|
| `transform3d/` | The converter: `fast3d.py` (loads the AI, converts pictures), `shapes.py` (recognises the item and sets its thickness), `toon.py` (painting, outline, export), `sides.py` (side surfaces) |
| `docs/HOW_IT_WORKS.md` | The algorithm in more detail, and where the numbers you can tune live |
| `examples/` | Test pictures, finished `.glb` files and comparison images |
| `skill/` | The same converter packaged as a skill for Claude (`picture-to-3d.skill`) with its instructions |
| `legacy/` | An earlier converter that needs no AI (flat drawings only), kept for reference |
| `tests/smoke_test.py` | A quick self-check that needs no AI model and no download |

### About "weights"

This repository contains **no AI model weights** and the project did not train any. The AI parts are other
people's models, downloaded to your own computer when you run it: SF3D and its built-in CLIP (Stability AI,
gated), and the background-removal model from [rembg](https://github.com/danielgatis/rembg). They are large,
have their own licences, and are not ours to redistribute.

What this project does have are hand-set **tuning numbers**: how thick each kind of item is, how sharp a
blade edge is, how wide trim is. They are plain constants in `transform3d/shapes.py` (`THINGS`,
`wanted_depth`) and `transform3d/sides.py`, and the easiest place to improve results.

## Check it works (no AI needed)

```bash
pip install numpy scipy trimesh pillow
python tests/smoke_test.py
```

This builds simple stand-in meshes from drawn pictures and runs the styling step on every shape. It tests
the code in this repo, not SF3D.

## Honest limits

- **One picture cannot show the back or the sides.** The back is a copy of the front, and the sides are a
  designed guess from the front picture, not what the real item looks like. Wide, ornate round items (like
  the cup above) get stretched swirls on their sides.
- **Tested on little.** Shapes and sides were checked on one real AI dagger mesh, one real ornate-item
  mesh, and a handful of simple drawn stand-ins (hammer, scythe, spear, ring, star and similar). How often
  the item is recognised correctly has **not been measured**, so read the `looks like` line.
- **Speed.** On the author's 32 GB Apple-silicon Mac, SF3D was ready in roughly 30 s and took about 5 s per
  picture with an earlier, lighter styling step. The current styling step took about 2.5 to 3 s in a cloud
  test and has **not been timed on a Mac**, so expect roughly 7 to 8 s per picture, not a measured figure.
- **Platforms.** Only an Apple-silicon Mac has been used with these scripts. Windows and Linux have not
  been tried.
- **No game-engine test.** The `.glb` was inspected in a browser viewer, not loaded into a game.

## Ideas for next steps

- Optional lit mode (matte material that reacts to lights) alongside the flat cartoon look.
- Turn engravings and gems into fake bumps that catch light.
- A small depth-estimation model to tell which parts of the front stick out, instead of rules alone.
- Measure shape recognition on a larger set of pictures and tune `THINGS`.

## Licences

- Transform3D's own code is under the [MIT licence](LICENSE).
- SF3D is under the Stability AI Community License. According to its model page it is free for research,
  non-commercial use, and commercial use by organisations and individuals with annual revenue of US$1M or
  less; above that an enterprise licence is needed. Read the current terms before selling anything made
  with it: <https://stability.ai/community-license>. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The pictures in `examples/pictures/` were supplied by the project author for testing, their origin is not recorded here, and they are
  **not** covered by the MIT licence. Only convert pictures you have the right to use.
