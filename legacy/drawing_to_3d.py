"""Turn a flat drawing into a 3D item (.glb). No AI.

  python drawing_to_3d.py sword.png flat       one drawing
  python drawing_to_3d.py                      stays open: drag drawings in one at a time

Shapes (add the word after the drawing):
  puffy  soft and chunky - animals, food, anything odd-shaped (default)
  round  spun all the way round - bottles, potions, mushrooms, jars (left-right even drawings)
  flat   a slab with rounded edges - swords, shields, keys, badges
Options: --relief 1 (raised detail, 0 = off)  --detail 96 (lower = fewer triangles)
         --thickness 0.7  --size 20 (longest side in cm)
Needs a plain or see-through background.
"""
import argparse, os, shlex, time
import numpy as np, trimesh
from PIL import Image, ImageOps
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def find_shape(path):
    """Return (rgb picture, mask of the drawn item), both cropped to the item."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im.thumbnail((1024, 1024))
    rgba = np.array(im)
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    if (alpha < 128).mean() > 0.01:                       # see-through background
        mask = alpha >= 128
    else:                                                 # plain background, any colour
        px = rgb.astype(np.int16)
        border = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]])
        like_bg = np.abs(px - np.median(border, axis=0)).max(axis=2) < 24
        lab, _ = ndimage.label(like_bg)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        mask = ~np.isin(lab, edge[edge > 0])              # everything the background can't reach
    lab, n = ndimage.label(mask)
    if n:                                                 # keep the biggest piece only
        mask = lab == 1 + np.bincount(lab.ravel())[1:].argmax()
    if not n or mask.mean() < 0.002 or mask.mean() > 0.95:
        raise ValueError("couldn't pick out the drawing - use a plain or see-through background")
    rows, cols = np.nonzero(mask)
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    return rgb[box], mask[box]


SHAPES = ("puffy", "round", "flat")


def paint(rgb, mask):
    """The drawing as a texture, plus a map (0..1) that is low on drawn lines and high inside colour areas."""
    h, w = mask.shape
    k = min(1.0, 1024 / max(h, w))
    small = (max(1, round(w * k)), max(1, round(h * k)))
    tex = np.array(Image.fromarray(rgb).resize(small, Image.LANCZOS))
    m = np.array(Image.fromarray(mask).resize(small, Image.NEAREST))
    soft = ndimage.gaussian_filter(tex.astype(np.float32), (1, 1, 0))
    edge = np.max([np.hypot(ndimage.sobel(soft[..., c], 0), ndimage.sobel(soft[..., c], 1)) for c in range(3)], axis=0) / 4
    lines = edge > max(10.0, np.percentile(edge[m], 88))
    reach = 0.03 * max(small)
    t = np.clip(ndimage.distance_transform_edt(np.pad(m & ~lines, 1))[1:-1, 1:-1] / reach, 0, 1)
    relief = ndimage.gaussian_filter(np.sqrt(t * (2 - t)).astype(np.float32), max(small) / 300)

    # spread edge colours outward so neither background nor the outer outline smears down the sides
    dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]   # distance in from the edge
    bad = dist <= 2
    rim = (dist > 0) & (dist <= 3)
    ink = np.median(tex[rim], axis=0) if rim.any() else np.full(3, 255.0)
    if ink.mean() < 100:                                  # drawn with a dark outline
        alike = np.abs(tex - ink).max(axis=2) < 40
        width = 1
        while width < 0.05 * max(small):                  # measure how thick the outline is
            ring = (dist > width) & (dist <= width + 1)
            if not ring.any() or alike[ring].mean() < 0.5:
                break
            width += 1
        bad = dist <= width + 2
    if not bad.all():
        _, idx = ndimage.distance_transform_edt(bad, return_indices=True)
        tex = tex[idx[0], idx[1]]
    return Image.fromarray(tex), relief, k


def spin(mask, relief, k, detail, bumps):
    """Round shape: turn each row of the drawing into a circle. Returns vertices (pixels), uv, faces."""
    h, w = mask.shape
    left = mask.argmax(axis=1)
    right = w - 1 - mask[:, ::-1].argmax(axis=1)
    filled = mask.any(axis=1)
    mid = (left + right) / 2
    cx = np.median(mid[filled]) + 0.5
    rad = np.where(filled, (right - left + 1) / 2, 0)
    rows, N = int(detail * 1.5), max(24, detail // 2)
    ys = np.linspace(0, h, rows)
    r = np.interp(ys, np.arange(h) + 0.5, rad)
    th = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X = cx + r[:, None] * np.cos(th)
    Y = np.repeat(ys[:, None], N, axis=1)
    lift = ndimage.map_coordinates(relief, [Y * k, (cx + 0.96 * r[:, None] * np.cos(th)) * k], order=1, mode="nearest")
    R = r[:, None] + bumps * lift * np.abs(np.sin(th))    # raised detail on the front and back
    V = np.stack([cx + R * np.cos(th), Y, R * np.sin(th)], axis=2).reshape(-1, 3)
    U = np.stack([(cx + 0.96 * (X - cx)) / w, 1 - np.clip(Y, 1, h - 1) / h], axis=2).reshape(-1, 2)
    F = []
    for i in range(rows - 1):
        for j in range(N):
            a, b = i * N + j, i * N + (j + 1) % N
            F += [(a, b, b + N), (a, b + N, a + N)]
    top, bot = len(V), len(V) + 1
    V = np.vstack([V, [cx, ys[0], 0], [cx, ys[-1], 0]])
    U = np.vstack([U, [cx / w, 1 - 1 / h], [cx / w, 1 / h]])
    last = (rows - 1) * N
    for j in range(N):
        F.append((top, (j + 1) % N, j))
        F.append((bot, last + j, last + (j + 1) % N))
    flipped = np.zeros_like(mask)
    src = np.arange(w)
    dst = np.round(2 * cx - 1 - src).astype(int)
    ok = (dst >= 0) & (dst < w)
    flipped[:, dst[ok]] = mask[:, src[ok]]
    even = (mask & flipped).sum() / (mask | flipped).sum()
    return V, U, np.array(F), cx, even


def slab(mask, relief, k, detail, thickness, shape, bumps):
    """Puffy or flat shape. Returns vertices (x, y in pixels, z in grid squares), uv, faces."""
    h, w = mask.shape
    step = max(h, w) / detail                             # picture pixels per grid square

    # sample the shape on a coarse grid; field > 0 means inside (value = distance to the edge)
    pad = int(2 * step) + 2
    big = np.pad(mask, pad)
    sdf = ndimage.distance_transform_edt(big) - ndimage.distance_transform_edt(~big)
    sdf = ndimage.gaussian_filter(sdf.astype(np.float32), step * 0.35)
    gy = np.arange(-1, int(np.ceil(h / step)) + 2) * step
    gx = np.arange(-1, int(np.ceil(w / step)) + 2) * step
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    F = ndimage.map_coordinates(sdf, [Y + pad - 0.5, X + pad - 0.5], order=1)
    F[0] = F[-1] = F[:, 0] = F[:, -1] = -0.5
    inside = F > 0
    if inside.sum() < 4:
        raise ValueError("the shape is too thin - try a higher --detail")

    # puff it up: wide parts get fat, narrow parts stay thin (a circle becomes a ball)
    num = -np.ones(F.shape, int)
    num[inside] = np.arange(inside.sum())
    n = int(inside.sum())
    ii, jj = np.nonzero(inside)
    r, c, v = [np.arange(n)], [np.arange(n)], []
    diag = np.zeros(n)
    here = F[ii, jj]
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = num[ii + di, jj + dj]
        there = F[ii + di, jj + dj]
        reach = np.clip(here / np.where(nb >= 0, 1, here - there), 0.1, 1)   # how far to the rim
        diag += np.where(nb >= 0, 1, 1 / reach)
        r.append(np.arange(n)[nb >= 0]); c.append(nb[nb >= 0]); v.append(-np.ones((nb >= 0).sum()))
    A = sparse.csc_matrix((np.concatenate([diag] + v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))
    depth = thickness * np.sqrt(np.maximum(spsolve(A, np.full(n, 4.0)), 0))
    if shape == "flat":
        cap = 0.045 * detail * thickness / 0.7
        depth = cap * np.tanh(depth / cap)
    depth = depth + bumps * ndimage.map_coordinates(relief, [Y[inside] * k, X[inside] * k], order=1, mode="nearest")

    # build the surface: front and back share the rim, so the item is closed
    pts, ids = [], {}

    def vert(key, make):
        if key not in ids:
            ids[key] = len(pts)
            pts.append(make())
        return ids[key]

    front, back = [], []
    for i in range(F.shape[0] - 1):
        for j in range(F.shape[1] - 1):
            corners = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            if not any(inside[p] for p in corners):
                continue
            poly = []                                     # (kind, a, b)
            for k in range(4):
                a, b = corners[k], corners[(k + 1) % 4]
                if inside[a]:
                    poly.append(("in", a, a))
                if inside[a] != inside[b]:
                    poly.append(("rim", min(a, b), max(a, b)))
            first = next(k for k, p in enumerate(poly) if p[0] == "in")
            poly = poly[first:] + poly[:first]
            f_ids, b_ids = [], []
            for kind, a, b in poly:
                if kind == "in":
                    d = depth[num[a]]
                    f_ids.append(vert(("f", a), lambda: (X[a], Y[a], d)))
                    b_ids.append(vert(("b", a), lambda: (X[a], Y[a], -d)))
                else:
                    t = F[a] / (F[a] - F[b])
                    rim = vert(("r", a, b), lambda: (X[a] + t * (X[b] - X[a]), Y[a] + t * (Y[b] - Y[a]), 0.0))
                    f_ids.append(rim); b_ids.append(rim)
            for k in range(1, len(poly) - 1):
                front.append((f_ids[0], f_ids[k + 1], f_ids[k]))
                back.append((b_ids[0], b_ids[k], b_ids[k + 1]))

    P = np.array(pts, float)                              # x, y in picture pixels, z in grid squares
    uv = np.column_stack([np.clip(P[:, 0] / w, 0, 1), 1 - np.clip(P[:, 1] / h, 0, 1)])
    return P, uv, np.array(front + back)


def convert(path, shape="puffy", thickness=0.7, detail=96, size_cm=20.0, relief_amount=1.0):
    rgb, mask = find_shape(path)
    h, w = mask.shape
    step = max(h, w) / detail
    texture, relief, k = paint(rgb, mask)
    unit = size_cm / 100 / detail                         # metres per grid square
    note = ""
    if shape == "round":
        bumps = 0.008 * max(h, w) * relief_amount         # in pixels
        P, uv, faces, cx, even = spin(mask, relief, k, detail, bumps)
        V = np.column_stack([(P[:, 0] - cx) / step, (h / 2 - P[:, 1]) / step, P[:, 2] / step]) * unit
        if even < 0.85:
            note = "  (not left-right even, so 'round' may look odd - try puffy)"
    else:
        bumps = 0.016 * detail * relief_amount            # in grid squares
        P, uv, faces = slab(mask, relief, k, detail, thickness, shape, bumps)
        V = np.column_stack([(P[:, 0] - w / 2) / step, (h / 2 - P[:, 1]) / step, P[:, 2]]) * unit

    mesh = trimesh.Trimesh(V, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        name="drawing", baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=0.8))
    mesh.vertex_normals                                   # compute so they get saved
    out = os.path.splitext(path)[0] + ".glb"
    mesh.export(out, include_normals=True)
    return out, mesh, note


def main():
    ap = argparse.ArgumentParser(description="flat drawing -> 3D item")
    ap.add_argument("drawings", nargs="*", help="drawings, plus optionally: puffy, round or flat")
    ap.add_argument("--thickness", type=float, default=0.7)
    ap.add_argument("--detail", type=int, default=96)
    ap.add_argument("--size", type=float, default=20.0)
    ap.add_argument("--relief", type=float, default=1.0)
    args = ap.parse_args()

    def run(words):
        shape = next((x.lower() for x in words if x.lower() in SHAPES), "puffy")
        paths = [os.path.expanduser(x) for x in words if x.lower() not in SHAPES]
        for path in paths:
            start = time.perf_counter()
            try:
                out, mesh, note = convert(path, shape, args.thickness, args.detail, args.size, args.relief)
            except (OSError, ValueError) as e:
                print(f"{path}: {e}")
                continue
            print(f"{out}  ({shape}, {len(mesh.faces)} triangles, {time.perf_counter() - start:.2f} s){note}")

    if args.drawings:
        run(args.drawings)
        return
    while True:
        try:
            run(shlex.split(input("drag a drawing here (add round or flat after it if you like), then Enter: ")))
        except (EOFError, KeyboardInterrupt):
            break
        except ValueError as e:
            print(e)


if __name__ == "__main__":
    main()
