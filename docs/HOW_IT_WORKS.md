# How Transform3D works

One picture goes in; a cartoon `.glb` comes out. The AI model is only the first step. Most of what makes
the result look right is plain code in this repository, so it works the same way for any kind of item.

```
picture ──► cut-out ──► SF3D guesses a mesh ──► recognise the item ──► reshape depth
                                                                           │
.glb ◄── cartoon outline ◄── design the sides ◄── paint the picture ◄──────┘
```

| Step | Where | What happens |
|---|---|---|
| 1. Cut-out | `fast3d.py` (rembg) | Removes the background. A picture that is already see-through is used as it is |
| 2. Rough 3D | `fast3d.py` (SF3D) | SF3D predicts a mesh from the cut-out. Its own texture bake runs partly on the CPU so it works on Apple-silicon |
| 3. Recognise | `shapes.py: recogniser` | Reuses the CLIP model SF3D already loaded to compare the picture with a list of descriptions (`THINGS`). If no guess is clearly the best (below `SURE_ENOUGH`), the catch-all `any` shape is used |
| 4. Reshape depth | `shapes.py: reshape` | Keeps the outline seen from the front, and replaces the front-to-back thickness with one that suits the item |
| 5. Paint | `toon.py: paint_from_picture` | The original picture is projected onto the front (and copied to the back) with the same camera SF3D assumes |
| 6. Sides | `sides.py` | The outline is unrolled into a band and filled at true scale as its own texture |
| 7. Finish | `toon.py: toonify` | Unlit material and a slightly larger inside-out dark copy as the outline |

## Step 4 in detail: thickness

SF3D tends to guess a puffy, rounded depth for everything. `reshape` measures the item in a flat 220-cell
map of its own silhouette and sets the depth in each place from that map.

- `half_width` and a distance transform tell how wide the item is at every spot.
- `handle_radius` finds the item's own handle or shaft. Many depths are capped by it ("nothing wider than
  the shaft is thicker than the shaft"), which is why a new kind of weapon still gets sensible proportions.
- Each shape in `wanted_depth` uses a different rule:

| Shape | Rule |
|---|---|
| `blade` | The blade, guard and pommel are found along the main axis. The blade is edged (thin at the rim, raised in the middle), the grip is round, the guard is a flat bar |
| `hammer` | The wide part is a square block with a small bevel; the rest is a round handle |
| `axe` | The wide part is a head that thins towards its cutting edge; the shaft is round |
| `any` | Depth never goes much beyond the shaft's thickness; wide parts are flat with soft edges |
| `round` | The cross-section is a circle everywhere |
| `flat` | A thin plate with soft edges |
| `box` | The whole item is a block with flat faces |
| `other` | A gentle puff that only ever adds depth |
| `asis` | Skips this step and keeps SF3D's own depth |

Flat faces on `blade`, `hammer`, `axe` and `box` are kept crisp by snapping faces that point forward or
back to the front or back plane. The picture's detail (engraving, gems, trim) is turned into a small raised
relief in `relief_map` / `raise_detail`.

## Step 5 in detail: painting

SF3D's own texture is blurry. Instead, every triangle that faces the camera (`visible_faces`) reads its
colour straight from the original picture at full resolution. The texture atlas is `2 × SIZE` square:
the picture at the top left, soft colour tiles for the unseen areas, and the side band below. Colours at
the outline are pulled inside the item (`pull_inside`) so the thick black line drawn on some pictures
does not end up painted onto the sides, and a separate 3D outline replaces it (`outline_ink`).

## Step 6 in detail: sides

A picture shows nothing of the sides, so they are designed from the shape (`sides.py`):

1. `outlines` traces closed paths round every piece and hole of the item.
2. The path is unrolled into a long band: along the band is the way round the edge, across it is front to
   back. The band is filled at true scale, one picture pixel per pixel, so nothing is stretched.
3. Straight edges are straightened (`straightened`, `corners`), so a sword's edge stays straight and a
   hammer head keeps a crisp corner.
4. Each kind of part is finished differently: **round** parts get the picture's cross-section with a soft
   cel highlight and shadow; **square** parts get a bright bevel, an ink groove and framed panels; **thick**
   parts show the middle of the part between true-scale rims, so gems and straps continue round the side.
5. Faces that are steep but still mostly face the camera keep the picture, so the join is not visible.

Very long outlines are paced (`pace`) so speed does not depend on how detailed the outline is.

## Step 7: cartoon finish

The glTF material is unlit (`KHR_materials_unlit`): no shine, no bump map. The outline is a second mesh
named `outline`, pushed out along smoothed normals so the line is even.

## Where the numbers are

| What | Where |
|---|---|
| Descriptions used to recognise items, and which shape each one maps to | `shapes.py: THINGS` |
| How sure the guess must be before it is trusted | `shapes.py: SURE_ENOUGH` |
| Thickness per shape, sharpness, bevel, head and shaft proportions | `shapes.py: wanted_depth` |
| Outline thickness and colour | `toon.py: OUTLINE`, `INK` |
| Texture size | `toon.py: SIZE` |
| Trim width, groove and highlight on the sides | `sides.py` |

Change one number, run `python tests/smoke_test.py`, and look at the picture again. To add a new kind of
item, add descriptions under the closest shape in `THINGS`; to add a new shape, add a branch to
`wanted_depth` and a name to `THINGS`.

## Speed

There is no timing table here on purpose: the numbers depend on the computer. `fast3d.py` prints
`took N s (cut-out, 3D, cartoon)` after each picture. SF3D is loaded once when the script starts and kept
in memory, which is why it is meant to stay open while you feed it pictures.
