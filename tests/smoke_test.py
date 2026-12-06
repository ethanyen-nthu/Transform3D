"""Quick self-check for Transform3D. Needs only numpy, scipy, trimesh and Pillow: no AI model, no download.

It draws a few simple pictures, cuts a thin slab to each picture's outline (a stand-in for the 3D
shape SF3D would guess), runs the styling step in every shape and checks that a valid .glb with the
parts 'item' and 'outline' comes out. It tests the code in this repo, not SF3D and not how good
the results look.

    python tests/smoke_test.py
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transform3d"))
import toon  # noqa: E402

BOARD = 400
GRID = 110


def drawn(kind):
    """A simple upright picture on a plain light background."""
    image = Image.new("RGB", (BOARD, BOARD), (236, 236, 236))
    d = ImageDraw.Draw(image)
    w, h = BOARD, BOARD
    if kind == "sword":
        d.polygon([(w // 2, 20), (w // 2 + 24, 90), (w // 2 + 24, 270), (w // 2 - 24, 270), (w // 2 - 24, 90)],
                  fill=(170, 175, 190))
        d.rectangle([w // 2 - 70, 270, w // 2 + 70, 292], fill=(140, 90, 40))
        d.rectangle([w // 2 - 11, 292, w // 2 + 11, 370], fill=(90, 55, 30))
    elif kind == "hammer":
        d.rectangle([w // 2 - 80, 40, w // 2 + 80, 130], fill=(120, 120, 130))
        d.rectangle([w // 2 - 12, 130, w // 2 + 12, 370], fill=(130, 85, 45))
    elif kind == "axe":
        d.rectangle([w // 2 - 12, 40, w // 2 + 12, 370], fill=(130, 85, 45))
        d.polygon([(w // 2 + 12, 50), (w // 2 + 110, 30), (w // 2 + 110, 170), (w // 2 + 12, 140)],
                  fill=(150, 155, 165))
    elif kind == "spear":
        d.rectangle([w // 2 - 7, 80, w // 2 + 7, 380], fill=(130, 85, 45))
        d.polygon([(w // 2, 15), (w // 2 + 26, 90), (w // 2 - 26, 90)], fill=(175, 180, 190))
    elif kind == "scythe":
        d.rectangle([w // 2 - 8, 30, w // 2 + 8, 380], fill=(130, 85, 45))
        d.arc([w // 2 - 150, 20, w // 2 + 20, 190], 200, 350, fill=(170, 175, 190), width=26)
    elif kind == "shield":
        d.ellipse([60, 60, 340, 340], fill=(150, 60, 50))
        d.ellipse([140, 140, 260, 260], fill=(220, 190, 80))
    elif kind == "box":
        d.rectangle([60, 120, 340, 300], fill=(140, 95, 50))
        d.rectangle([60, 190, 340, 210], fill=(200, 170, 70))
    elif kind == "ring":
        d.ellipse([70, 70, 330, 330], outline=(210, 175, 60), width=40)
    elif kind == "star":
        pts = []
        for i in range(10):
            r = 160 if i % 2 == 0 else 65
            a = np.pi / 2 + i * np.pi / 5
            pts.append((w / 2 + r * np.cos(a), h / 2 - r * np.sin(a)))
        d.polygon(pts, fill=(190, 190, 200))
    else:
        raise ValueError(kind)
    return image


def slab(picture, half=0.02):
    """A thin watertight slab cut to the picture's outline, in SF3D's coordinate frame."""
    alpha = np.asarray(picture.convert("RGBA").resize((GRID, GRID), Image.BILINEAR))[..., 3] > 127
    focal = 0.5 / np.tan(np.radians(20))
    ids, verts, faces = {}, [], []

    def vertex(r, c, side):
        key = (r, c, side)
        if key not in ids:
            ids[key] = len(verts)
            verts.append([(0.5 - c / GRID) * 1.6 / focal, (0.5 - r / GRID) * 1.6 / focal, side * half])
        return ids[key]

    def quad(a, b, c, d):
        faces.extend([[a, b, c], [a, c, d]])

    def inside(r, c):
        return 0 <= r < GRID and 0 <= c < GRID and alpha[r, c]

    for r, c in zip(*np.nonzero(alpha)):
        quad(vertex(r, c, -1), vertex(r + 1, c, -1), vertex(r + 1, c + 1, -1), vertex(r, c + 1, -1))
        quad(vertex(r, c, 1), vertex(r, c + 1, 1), vertex(r + 1, c + 1, 1), vertex(r + 1, c, 1))
        for (dr, dc), p, q in (((-1, 0), (r, c), (r, c + 1)), ((0, 1), (r, c + 1), (r + 1, c + 1)),
                               ((1, 0), (r + 1, c + 1), (r + 1, c)), ((0, -1), (r + 1, c), (r, c))):
            if not inside(r + dr, c + dc):
                quad(vertex(*p, -1), vertex(*q, -1), vertex(*q, 0), vertex(*p, 0))
                quad(vertex(*p, 0), vertex(*q, 0), vertex(*q, 1), vertex(*p, 1))
    mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(mesh.vertices), 2), 0.5),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (60, 60, 60))))
    return mesh


def check(data, label):
    scene = trimesh.load(io.BytesIO(data), file_type="glb", process=False)
    names = set(scene.geometry)
    assert {"item", "outline"} <= names, f"{label}: parts were {sorted(names)}"
    item = scene.geometry["item"]
    assert len(item.faces) > 500, f"{label}: only {len(item.faces)} faces"
    assert np.isfinite(item.vertices).all(), f"{label}: broken vertices"
    size = np.ptp(item.vertices, axis=0)
    assert (size > 0).all(), f"{label}: flat in some direction {size}"
    assert b"KHR_materials_unlit" in data, f"{label}: material is not unlit"
    return size


def main():
    modes = list(toon.STYLES) + ["asis"]
    runs = failures = 0
    started = time.time()
    print(f"styles: {', '.join(modes)}")
    # every picture in the shape that suits it, then one picture in every shape
    plan = [(kind, fits) for kind, fits in (("sword", "blade"), ("hammer", "hammer"), ("axe", "axe"),
                                            ("spear", "any"), ("scythe", "any"), ("shield", "flat"),
                                            ("box", "box"), ("ring", "round"), ("star", "other"))]
    plan += [("sword", mode) for mode in modes if mode != "blade"]
    meshes = {}
    for kind, mode in plan:
        if kind not in meshes:
            picture = toon.frame(drawn(kind))
            meshes[kind] = (picture, slab(picture))
        picture, mesh = meshes[kind]
        runs += 1
        begin = time.time()
        try:
            size = check(toon.toonify(mesh, picture, style=mode), f"{kind}/{mode}")
            print(f"ok    {kind:7s} as {mode:7s} {time.time() - begin:4.1f} s  size {np.round(size, 3)}")
        except Exception as problem:                      # keep going so one failure shows them all
            failures += 1
            print(f"FAIL  {kind:7s} as {mode:7s} {problem!r}")

    # options and edge cases
    picture = toon.frame(drawn("sword"))
    mesh = slab(picture)
    for label, options in (("no outline", {"outline": False}), ("thick", {"thick": 1.5}),
                           ("thin", {"thick": 0.7}), ("no back copy", {"copy_back": False})):
        runs += 1
        try:
            data = toon.toonify(mesh, picture, style="blade", **options)
            scene = trimesh.load(io.BytesIO(data), file_type="glb", process=False)
            assert "item" in scene.geometry
            if options.get("outline") is False:
                assert "outline" not in scene.geometry
            print(f"ok    option: {label}")
        except Exception as problem:
            failures += 1
            print(f"FAIL  option: {label} {problem!r}")

    # a picture with a see-through background instead of a plain one
    runs += 1
    try:
        cut = drawn("sword").convert("RGBA")
        pixels = np.array(cut)
        plain = np.abs(pixels[..., :3].astype(int) - 236).max(axis=2) < 4
        pixels[plain, 3] = 0
        picture = toon.frame(Image.fromarray(pixels))
        check(toon.toonify(slab(picture), picture, style="blade"), "see-through background")
        print("ok    see-through background")
    except Exception as problem:
        failures += 1
        print(f"FAIL  see-through background {problem!r}")

    print(f"\n{runs - failures}/{runs} passed in {time.time() - started:.0f} s")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
