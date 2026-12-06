"""Turn an SF3D .glb into a sharp, flat cartoon item.

    python toon.py model.glb picture.png    paints the original picture onto the shape (sharpest)
    python toon.py model.glb                only cleans up the model's own colours

Automatic, no per-item tuning:
  * the original picture goes on the front (and is copied to the back)
  * the sides are designed as their own surface from the picture: trim, panels, details (sides.py)
  * the depth suits what the item is: sharp blade, square hammer head, round staff (shapes.py)
  * matte "unlit" material (no shine, no bump map) and a dark cartoon outline
The outline is its own part called "outline"; delete it if your game shows it as a black shell.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageFilter
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

import sides
from shapes import STYLES, reshape, samples

SIZE = 1024                    # each half of the texture
CAM_DISTANCE, CAM_FOV = 1.6, 40.0     # the camera SF3D assumes the picture was taken with
OUTLINE = 0.0045               # outline thickness, as a share of the item's size
INK = (38, 30, 40)


def smooth_shape(vertices, faces, rounds):
    """Taubin smoothing (removes lumps without shrinking). Returns positions and normals."""
    # texture seams duplicate vertices, so join them by position first
    _, first, back = np.unique(np.round(vertices, 5), axis=0, return_index=True, return_inverse=True)
    back = back.reshape(-1)
    pts = vertices[first].astype(np.float64)
    tri = back[faces]
    n = len(pts)
    a = tri[:, [0, 1, 2]].ravel()
    b = tri[:, [1, 2, 0]].ravel()
    adj = sparse.coo_matrix((np.ones(len(a) * 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    adj.data[:] = 1
    degree = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)[:, None]
    for _ in range(rounds):
        for step in (0.5, -0.53):
            pts += step * (adj @ pts / degree - pts)
    face_n = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
    normals = np.zeros_like(pts)
    for k in range(3):
        np.add.at(normals, tri[:, k], face_n)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return pts[back], normals[back]


def finer(vertices, faces, target=10000):
    """Join duplicated points and split triangles until there are enough to hold detail."""
    _, first, joined = np.unique(np.round(vertices, 5), axis=0, return_index=True, return_inverse=True)
    pts, tri = vertices[first], joined.reshape(-1)[faces]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    while len(tri) < target:
        pts, tri = trimesh.remesh.subdivide(pts, tri)
    return np.asarray(pts, np.float64), np.asarray(tri)


def match_outline(pts, faces, picture, reach=12):
    """The AI's outline is a bit off the drawing (blunt tips, soft corners): nudge it onto it."""
    res = 512
    alpha = np.asarray(picture.convert("RGBA").resize((res, res), Image.BILINEAR))[..., 3] > 127
    at = np.clip((seen_from_camera(samples(faces, pts, 8)) * res).astype(int), 0, res - 1)
    own = np.zeros((res, res), bool)
    own[at[:, 1], at[:, 0]] = True
    own = ndimage.binary_closing(own, iterations=2) | own
    border = lambda m: m & ~ndimage.binary_erosion(m)
    mine, theirs = border(own), border(alpha)
    if not mine.any() or not theirs.any():
        return pts
    total, weight = np.zeros((res, res, 2)), np.zeros((res, res))
    # each of my edge points looks for the drawing's edge, and the other way round (for tips)
    for source, target, sign in ((mine, theirs, 1), (theirs, mine, -1)):
        dist, near = ndimage.distance_transform_edt(~target, return_indices=True)
        rows, cols = np.nonzero(source & (dist <= reach))
        to_r, to_c = near[0][rows, cols], near[1][rows, cols]
        move = np.stack([to_r - rows, to_c - cols], axis=1) * sign
        spot = (rows, cols) if sign > 0 else (to_r, to_c)
        np.add.at(total, spot, move)
        np.add.at(weight, spot, 1)
    averaged = np.where(weight[..., None] > 0, total / np.maximum(weight, 1)[..., None], 0)
    known = (weight > 0).astype(float)
    smooth = ndimage.gaussian_filter(known, 5)
    field = np.stack([ndimage.gaussian_filter(averaged[..., k] * known, 5) for k in (0, 1)])
    field /= np.maximum(smooth, 1e-6)
    fade = np.exp(-(ndimage.distance_transform_edt(~mine) / 14.0) ** 2)    # only near the edge
    field *= fade

    spots = seen_from_camera(pts) * res - 0.5
    move = np.stack([ndimage.map_coordinates(field[k], spots[:, ::-1].T, order=1, mode="nearest")
                     for k in (0, 1)], axis=1)
    focal = 0.5 / np.tan(np.radians(CAM_FOV) / 2)
    per_pixel = (pts[:, 2] + CAM_DISTANCE) / focal / res
    out = pts.copy()
    out[:, 0] -= move[:, 1] * per_pixel                  # picture right is -x
    out[:, 1] -= move[:, 0] * per_pixel                  # picture down is -y
    return out


def relief_map(rgba):
    """Heights taken from the drawing itself: its thin dark lines become grooves, so the plates
    between them stand out, and small bright-coloured spots (gems) bulge. 0 = unchanged."""
    solid = ndimage.binary_erosion(rgba[..., 3] > 200, iterations=6)
    rgb = rgba[..., :3].astype(np.float32)
    luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    lines = (ndimage.grey_closing(luma, size=11) - luma > 38) & solid
    grooves = np.clip(ndimage.distance_transform_edt(~lines) / 5.0, 0, 1) - 1      # -1 in a line
    grooves[~solid] = 0

    vivid = (rgb.max(axis=2) - rgb.min(axis=2) > 110) & (rgb.max(axis=2) > 130) & solid
    vivid = ndimage.binary_opening(ndimage.binary_closing(vivid, iterations=3), iterations=2)
    label, count = ndimage.label(vivid)
    gems = np.zeros(luma.shape)
    if count:
        sizes = np.bincount(label.ravel())
        small = (sizes > 150) & (sizes < 0.07 * max(solid.sum(), 1))     # big areas are paint, not gems
        small[0] = False
        chosen = small[label]
        inward = ndimage.distance_transform_edt(chosen)
        gems = np.sqrt(np.clip(inward / 12.0, 0, 1)) * chosen
    return (ndimage.gaussian_filter(grooves.astype(np.float32), 1.2),
            ndimage.gaussian_filter(gems.astype(np.float32), 1.5))


def raise_detail(pts, normals, flat_pts, half, relief, length):
    """Push the front and back in and out by the drawing's relief."""
    grooves, gems = relief
    spots = (seen_from_camera(flat_pts) * grooves.shape[0] - 0.5)[:, ::-1].T
    read = lambda a: ndimage.map_coordinates(a, spots, order=1, mode="nearest")
    height = 0.005 * length * read(grooves) + 0.006 * length * read(gems)
    height = np.maximum(height, -0.35 * half)              # never cut through a thin part
    facing = np.clip((np.abs(normals[:, 2]) - 0.4) / 0.4, 0, 1)
    out = pts.copy()
    out[:, 2] += np.sign(normals[:, 2]) * height * facing
    return out


def rasterize(uv, faces, values, size):
    """Spread per-vertex values over the texture (all triangles at once)."""
    out = np.zeros((size, size, values.shape[1]), np.float32)
    covered = np.zeros((size, size), bool)
    tri = np.stack([uv[:, 0] * size - 0.5, (1.0 - uv[:, 1]) * size - 0.5], axis=1)[faces]
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    d = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
    lo = np.maximum(np.floor(tri.min(axis=1)).astype(int), 0)
    hi = np.minimum(np.ceil(tri.max(axis=1)).astype(int), size - 1)
    span = np.maximum((hi - lo + 1).max(axis=1), 1)
    box = 2 ** np.ceil(np.log2(span)).astype(int)
    usable = (np.abs(d) > 1e-9) & (hi >= lo).all(axis=1)
    for s in np.unique(box[usable]):
        group = np.nonzero(usable & (box == s))[0]
        step = max(1, 400_000 // (s * s))
        gy, gx = np.mgrid[0:s, 0:s]
        for start in range(0, len(group), step):
            i = group[start:start + step]
            x = lo[i, 0, None, None] + gx
            y = lo[i, 1, None, None] + gy
            col = lambda a: a[i, None, None]
            w0 = (col(p1[:, 1] - p2[:, 1]) * (x - col(p2[:, 0])) + col(p2[:, 0] - p1[:, 0]) * (y - col(p2[:, 1]))) / col(d)
            w1 = (col(p2[:, 1] - p0[:, 1]) * (x - col(p2[:, 0])) + col(p0[:, 0] - p2[:, 0]) * (y - col(p2[:, 1]))) / col(d)
            w2 = 1.0 - w0 - w1
            inside = ((w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
                      & (x <= col(hi[:, 0])) & (y <= col(hi[:, 1])))
            n, iy, ix = np.nonzero(inside)
            w = np.stack([w0[n, iy, ix], w1[n, iy, ix], w2[n, iy, ix]], axis=1)
            out[y[n, iy, ix], x[n, iy, ix]] = np.einsum("pc,pcv->pv", w, values[faces[i[n]]])
            covered[y[n, iy, ix], x[n, iy, ix]] = True
    return out, covered


def spreader(keep):
    """Returns a function that copies `keep` pixels outwards, so edges never pick up background."""
    near = ndimage.distance_transform_edt(~keep[::2, ::2], return_distances=False, return_indices=True)
    rows, cols = (np.repeat(np.repeat(n * 2, 2, axis=0), 2, axis=1) for n in near)   # half size: 4x faster
    own = np.nonzero(keep)
    rows[own], cols[own] = own
    return lambda image: image[rows, cols]


def frame(picture):
    """Cut out and centre a picture the same way SF3D does (item fills 85% of a square)."""
    rgba = np.array(picture.convert("RGBA"))
    if (rgba[..., 3] < 128).mean() <= 0.01:               # plain background, any colour
        px = rgba[..., :3].astype(np.int16)
        border = np.concatenate([px[2], px[-3], px[:, 2], px[:, -3]])
        like = np.abs(px - np.median(border, axis=0)).max(axis=2) < 24
        label, _ = ndimage.label(like)
        edge = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
        mask = ~np.isin(label, edge[edge > 0])
        label, count = ndimage.label(mask)
        if count:
            sizes = np.bincount(label.ravel())
            sizes[0] = 0
            mask = sizes[label] >= 0.01 * sizes.max()
        rgba[..., 3] = mask * 255
    rows, cols = np.nonzero(rgba[..., 3] > 127)
    side = int(max(np.ptp(rows), np.ptp(cols)) / 0.85)
    top = int((rows.min() + rows.max()) / 2 - side / 2)
    left = int((cols.min() + cols.max()) / 2 - side / 2)
    return Image.fromarray(rgba).crop((left, top, left + side, top + side))


def seen_from_camera(points):
    """Where each 3D point lands in the framed picture (0..1, measured from top-left)."""
    focal = 0.5 / np.tan(np.radians(CAM_FOV) / 2)
    depth = points[..., 2] + CAM_DISTANCE
    return np.stack([0.5 - focal * points[..., 0] / depth, 0.5 - focal * points[..., 1] / depth], axis=-1)


def visible_faces(surface, pts, faces, normals, lean=0.55):
    """Which triangles the picture can be painted on (from the front, from behind), and which are sides."""
    res = 256
    cell = lambda p: np.clip((seen_from_camera(p) * res).astype(int), 0, res - 1)
    c = cell(surface)
    flat = c[:, 1] * res + c[:, 0]
    corners = pts[faces]
    probes = np.concatenate([corners * 0.9 + corners.mean(axis=1, keepdims=True) * 0.1,
                             corners.mean(axis=1, keepdims=True)], axis=1)
    pc = cell(probes)
    here = pc[..., 1] * res + pc[..., 0]
    # neighbouring triangles, to tidy up lone ones afterwards
    _, joined = np.unique(np.round(pts, 5), axis=0, return_inverse=True)
    tri = joined.reshape(-1)[faces]
    share = sparse.coo_matrix((np.ones(tri.size), (np.repeat(np.arange(len(tri)), 3), tri.ravel()))).tocsr()
    touch = (share @ share.T).tocsr()
    touch.data[:] = 1
    degree = np.asarray(touch.sum(axis=1)).ravel()
    result = []
    for towards in (-1.0, 1.0):          # the front camera sits on -z, the back one on +z
        nearest = np.full(res * res, np.inf)
        np.minimum.at(nearest, flat, -towards * surface[:, 2])
        facing = towards * normals[faces].mean(axis=1)[:, 2]
        seen = (-towards * probes[..., 2] <= nearest[here] + 0.018).all(axis=1) & (facing > 0.45)
        for _ in range(2):
            share_seen = (touch @ seen.astype(float)) / degree
            seen = np.where(share_seen > 0.7, True, np.where(share_seen < 0.35, False, seen))
        result.append(tidy(seen, touch))
    nz = normals[faces].mean(axis=1)
    nz = np.abs(nz[:, 2]) / np.maximum(np.linalg.norm(nz, axis=1), 1e-9)
    flank = nz < lean
    for _ in range(2):
        share_flank = (touch @ flank.astype(float)) / degree
        flank = np.where(share_flank > 0.65, True, np.where(share_flank < 0.35, False, flank))
    result.append(tidy(flank, touch))
    return result


def tidy(chosen, touch, smallest=0.004):
    """Remove little islands (specks of the wrong paint) from a choice of triangles."""
    chosen = chosen.copy()
    pairs = touch.tocoo()
    for value in (True, False):
        same = (chosen[pairs.row] == value) & (chosen[pairs.col] == value)
        graph = sparse.coo_matrix((np.ones(same.sum()), (pairs.row[same], pairs.col[same])), shape=touch.shape)
        _, label = connected_components(graph, directed=False)
        sizes = np.bincount(label)
        chosen[(chosen == value) & (sizes[label] < smallest * len(chosen))] = not value
    return chosen


def patch_unpainted(faces, uv, texture):
    """The AI sometimes leaves tiny triangles unpainted (black specks): find a painted spot."""
    h, w = texture.shape[:2]
    corners = uv[faces]
    centre = corners.mean(axis=1, keepdims=True)
    probes = np.concatenate([centre, (corners + centre) / 2], axis=1)
    x = np.clip((probes[..., 0] * w).astype(int), 0, w - 1)
    y = np.clip(((1 - probes[..., 1]) * h).astype(int), 0, h - 1)
    bright = texture[y, x].max(axis=2)
    return (bright < 12).sum(axis=1) >= 2


def lively(rgb, contrast, colour):
    luma = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    tone = (luma - 128) * contrast + 128
    return np.clip(tone + (rgb - luma) * colour, 0, 255)


def add_unlit(glb):
    """Mark every material as unlit (no reflections, same flat look in any viewer)."""
    length = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + length])
    rest = glb[20 + length:]
    doc.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
    for material in doc.get("materials", []):
        material.setdefault("extensions", {})["KHR_materials_unlit"] = {}
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    total = 12 + 8 + len(head) + len(rest)
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(head), b"JSON") + head + rest


def part(pts, faces, normals, uv, image):
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicFactor=0.0, roughnessFactor=1.0)
    mesh = trimesh.Trimesh(vertices=pts, faces=faces, vertex_normals=normals, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def side_colours(rgba, size=512):
    """Soft flat colours taken from inside the picture, leaving out any drawn black outline."""
    solid = rgba[..., 3] > 200
    depth = ndimage.distance_transform_edt(solid[::2, ::2]) * 2          # distance from the edge
    depth = np.repeat(np.repeat(depth, 2, axis=0), 2, axis=1)
    luma = rgba[..., :3] @ np.array([0.299, 0.587, 0.114])
    inside = solid & (depth > 18) & ~((luma < 35) & (depth < 40))
    if inside.sum() < 0.12 * solid.sum():                              # very thin or very dark item
        inside = solid & (depth > 8)
    if inside.sum() < 0.05 * solid.sum():
        inside = solid
    field = Image.fromarray(spreader(inside)(rgba[..., :3]))
    field = field.resize((size // 2, size // 2), Image.BOX).filter(ImageFilter.MedianFilter(9))
    return np.asarray(field.resize((size, size), Image.BILINEAR), np.float32)


def outline_ink(rgb, solid):
    """The pixels of the line drawn round the item (none if it was drawn without one)."""
    depth = ndimage.distance_transform_edt(solid)
    luma = rgb @ np.array([0.299, 0.587, 0.114])
    width = 0
    for d in range(2, 18):                        # how far in is the edge nearly all black?
        ring = (depth > d - 1) & (depth <= d)
        if not ring.any() or (luma[ring] < 45).mean() < 0.7:
            break
        width = d
    if width < 3 or width == 17:                  # no line, or the whole item is black
        return np.zeros_like(solid)
    ink = (luma < 60) & (depth <= width + 2)      # thin on purpose: dark parts stay dark
    return ndimage.binary_dilation(ink, iterations=2) & solid & (depth <= width + 4)


def calm(pts, faces, normals, rounds):
    """Normals averaged with their neighbours."""
    _, first, joined = np.unique(np.round(pts, 5), axis=0, return_index=True, return_inverse=True)
    joined = joined.reshape(-1)
    tri = joined[faces]
    a, b = tri[:, [0, 1, 2]].ravel(), tri[:, [1, 2, 0]].ravel()
    links = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(first), len(first))).tocsr()
    links = links + links.T
    degree = np.maximum(np.asarray(links.sum(axis=1)).ravel(), 1)[:, None]
    away = normals[first]
    for _ in range(rounds):
        away = (away + links @ away / degree) / 2
        away = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    return away[joined]


def paint_from_picture(picture, flat_pts, pts, normals, faces, about, copy_back, relief):
    """Front (and back) show the picture itself. The sides get a surface of their own, unrolled from
    the outline and finished at true scale (see sides.py). flat_pts decide where on the picture
    each point is; pts is the shape as it will be drawn.
    Returns the texture and a texture spot for each triangle corner."""
    rgba = np.asarray(picture.convert("RGBA").resize((SIZE, SIZE), Image.LANCZOS))
    solid = rgba[..., 3] > 200
    ink = outline_ink(rgba[..., :3], solid)      # the model gets a real outline, so drop the drawn one
    inner = ndimage.binary_erosion(solid, iterations=3) & ~ink
    colours = spreader(inner if inner.any() else solid)(rgba[..., :3])
    clean = Image.fromarray(lively(colours.astype(np.float32), 1.05, 1.1).astype(np.uint8))
    clean = clean.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=3))
    clean = np.asarray(clean, np.float32)

    half, boxy, tube = about["half"], about["square"], about["tube"]
    art = clean
    if relief is not None:                       # light from the upper left on the detail
        height = relief[0]
        slope = ndimage.shift(height, (3, 3), order=1, mode="nearest") - height
        art = art * np.clip(1 - 0.10 * slope, 0.88, 1.12)[..., None]

    # texture (square): picture top left, four small tiles of soft colour (for places the picture
    # says nothing about) top right, and below them the band that is designed for the sides
    field = side_colours(np.dstack([colours, rgba[..., 3]]))
    plain = np.asarray(Image.fromarray(field.astype(np.uint8)).resize((24, 24), Image.BOX)
                       .resize((512, 512), Image.BILINEAR), np.float32) * 0.95
    atlas = Image.new("RGB", (SIZE * 2, SIZE * 2))
    atlas.paste(Image.fromarray(np.clip(art, 0, 255).astype(np.uint8)), (0, 0))

    def paste(tile, x, y, size):
        tile = Image.fromarray(np.clip(tile, 0, 255).astype(np.uint8))
        atlas.paste(tile.resize((size, size), Image.LANCZOS), (x, y))

    soft = [(1536, 512), (1792, 512), (1536, 768), (1792, 768)]
    for (x, y), tile in zip(soft, (field * 1.06, field * 0.9, field * [0.70, 0.70, 0.76], plain)):
        paste(tile, x, y, 256)

    def place(spots, size, where):               # picture spot -> spot inside a tile
        corner = np.array(spots, np.float64)[where]
        inside = np.clip(where_in_picture, 0.002, 0.998)
        u = (corner[:, None, 0] + inside[..., 0] * size) / (SIZE * 2)
        v = 1.0 - (corner[:, None, 1] + inside[..., 1] * size) / (SIZE * 2)
        return np.stack([u, v], axis=-1)

    round_face, box_face = tube[faces].all(axis=1), boxy[faces].all(axis=1)
    front, back, flank = visible_faces(samples(faces, pts, 5), pts, faces, normals,
                                       np.where(round_face, 0.5, 0.55))
    smooth_n = normals[faces].mean(axis=1)
    calm_n = calm(pts, faces, normals, 4)[faces].mean(axis=1)    # even shading, no stripes
    towards_light = calm_n[:, 0] * 0.45 + calm_n[:, 1] * 0.9      # light from the upper left
    shade = np.where(towards_light > 0.4, 0, np.where(towards_light < -0.4, 2, 1))

    seen = seen_from_camera(flat_pts)[faces]     # the surface that is actually drawn
    where_in_picture = seen
    tile = shade.copy()
    if not copy_back:
        rear = smooth_n[:, 2] > 0.35
        tile[rear] = 3
        back = np.zeros_like(front)
    corner_uv = place(soft, 256, tile)

    safe = pull_inside(seen, solid)              # never sample the ragged very edge of the cut-out
    # sharp edges keep the picture right to the tip
    thin = about["sharp"] & (half < 0.016 * np.ptp(flat_pts[:, :2], axis=0).max())
    sharp = thin[faces].sum(axis=1) >= 2
    on_picture = front | back | (sharp & (copy_back | (smooth_n[:, 2] < 0)))
    corner_uv[on_picture] = np.stack([safe[..., 0] * 0.5, 1.0 - safe[..., 1] * 0.5], axis=-1)[on_picture]

    # side faces get their own designed surface
    # only walls near the outline: a steep spot in the middle of the front keeps the picture
    from_outline = ndimage.distance_transform_edt(solid)
    at = np.clip((seen.mean(axis=1) * SIZE).astype(int), 0, SIZE - 1)
    near_edge = from_outline[at[:, 1], at[:, 0]] < 64
    inside = flank & ~near_edge
    corner_uv[inside] = np.stack([safe[..., 0] * 0.5, 1.0 - safe[..., 1] * 0.5], axis=-1)[inside]
    chosen = flank & near_edge & ~sharp
    if chosen.any():
        to_pixels = 0.5 / np.tan(np.radians(CAM_FOV) / 2) / CAM_DISTANCE * SIZE
        sheet, spot = sides.band(art, solid, seen_from_camera(flat_pts) * SIZE, pts[:, 2] * to_pixels,
                                 faces, chosen, round_face, box_face)
        atlas.paste(Image.fromarray(sheet.astype(np.uint8)), (0, SIZE))
        corner_uv[chosen] = np.stack([spot[..., 0] / (SIZE * 2),
                                      1.0 - (SIZE + spot[..., 1]) / (SIZE * 2)], axis=-1)
    atlas.format = "JPEG"
    return atlas, corner_uv


def pull_inside(spots, solid, margin=4.0):
    """Move picture spots that sit on (or beyond) the cut-out's edge a few pixels inwards."""
    depth = ndimage.distance_transform_edt(solid).astype(np.float32)
    outside, near = ndimage.distance_transform_edt(~solid, return_indices=True)
    depth = ndimage.gaussian_filter(depth - outside.astype(np.float32), 2.0)
    down, right = np.gradient(depth)
    size = solid.shape[0]
    at = (spots * size - 0.5)[..., ::-1].reshape(-1, 2).T
    read = lambda a: ndimage.map_coordinates(a, at, order=1, mode="nearest")
    steep = np.stack([read(right), read(down)], axis=1)
    steep /= np.maximum(np.linalg.norm(steep, axis=1, keepdims=True), 1e-6)
    short = np.clip(margin - read(depth), 0, 2 * margin)
    return spots + (steep * short[:, None]).reshape(spots.shape) / size


def clean_ai_colours(mesh, pts, normals, faces, raw_pts):
    """No picture to hand: tidy up the model's own colours."""
    material = mesh.visual.material
    base = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if base is None or mesh.visual.uv is None:
        raise ValueError("this model has no texture to restyle")
    base = np.asarray(base.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))
    uv = np.asarray(mesh.visual.uv, np.float64)

    values = np.concatenate([raw_pts, normals], axis=1).astype(np.float32)
    texels, covered = rasterize(uv, faces, values, SIZE)
    spread = spreader(covered & (base.max(axis=2) >= 12))
    ai = spread(base).astype(np.float32)
    n_map = spread(texels[..., 3:])

    # the AI's colours: remove grain, add a soft two-tone shadow
    ai = Image.fromarray(ai.astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
    ai = lively(np.asarray(ai, np.float32), 1.1, 1.18)
    n_map = n_map / np.maximum(np.linalg.norm(n_map, axis=2, keepdims=True), 1e-9)
    light = np.array([-0.45, 0.65, 0.6])
    light /= np.linalg.norm(light)
    towards = n_map[..., 0] * light[0] + n_map[..., 1] * light[1] + np.abs(n_map[..., 2]) * light[2]
    lit = np.clip((towards - 0.25) / 0.12, 0, 1)[..., None]
    ai = np.clip(ai * (0.82 + 0.2 * lit), 0, 255).astype(np.uint8)
    ai = Image.fromarray(ai).filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=2))

    atlas = ai.copy()
    atlas.format = "JPEG"
    corner_uv = uv[faces]
    unpainted = patch_unpainted(faces, uv, base)
    if unpainted.any():                      # give each speck the colour of the nearest good triangle
        centre = pts[faces].mean(axis=1)
        good = np.nonzero(~unpainted)[0]
        for i in np.nonzero(unpainted)[0]:
            j = good[((centre[good] - centre[i]) ** 2).sum(axis=1).argmin()]
            corner_uv[i] = corner_uv[j].mean(axis=0)

    return atlas, corner_uv


def toonify(mesh, picture=None, copy_back=True, outline=True, thick=1.0, style="any"):
    """SF3D mesh (+ the framed RGBA picture it was made from) -> bytes of a cartoon .glb
    style: what kind of item it is (see shapes.py), or "asis" to keep the AI's own depth.
    thick: 1 = normal, 1.5 = chunkier, 0.7 = slimmer."""
    faces = np.asarray(mesh.faces)
    raw_pts = np.asarray(mesh.vertices, np.float64)
    detailed = picture is not None and style in STYLES
    if detailed:
        raw_pts, faces = finer(raw_pts, faces)
    flat_pts, flat_normals = smooth_shape(raw_pts, faces, 3)
    if detailed:
        flat_pts = match_outline(flat_pts, faces, picture)
        flat_pts, flat_normals = smooth_shape(flat_pts, faces, 1)
    pts, normals = flat_pts, flat_normals
    nothing = np.zeros(len(pts))
    about = {"from_front": nothing, "off_middle": nothing, "half": nothing,
             "square": nothing.astype(bool), "tube": nothing.astype(bool),
             "sharp": nothing.astype(bool)}
    relief = None
    if style in STYLES and thick > 0:
        shaped, about = reshape(flat_pts, faces, flat_normals, style, thick)
        pts, normals = smooth_shape(shaped, faces, 0)
        if detailed:
            relief = relief_map(np.asarray(picture.convert("RGBA").resize((SIZE, SIZE), Image.LANCZOS)))
            length = np.ptp(flat_pts[:, :2], axis=0).max()
            raised = raise_detail(pts, normals, flat_pts, about["half"], relief, length)
            pts, normals = smooth_shape(raised, faces, 0)
    if picture is not None:
        atlas, corner_uv = paint_from_picture(picture, flat_pts, pts, normals, faces,
                                              about, copy_back, relief)
    else:
        atlas, corner_uv = clean_ai_colours(mesh, flat_pts, flat_normals, faces, raw_pts)

    # vertices are shared only where position and texture spot are the same
    keys = np.column_stack([faces.reshape(-1), np.round(corner_uv.reshape(-1, 2), 5)])
    keys, index = np.unique(keys, axis=0, return_inverse=True)
    source = keys[:, 0].astype(int)
    scene = trimesh.Scene()
    scene.add_geometry(part(pts[source], index.reshape(-1, 3), normals[source], keys[:, 1:], atlas),
                       geom_name="item")

    if outline:                              # a slightly bigger, inside-out, dark copy
        _, first, joined = np.unique(np.round(pts, 5), axis=0, return_index=True, return_inverse=True)
        wide = OUTLINE * np.ptp(pts, axis=0).max()
        away = calm(pts, faces, normals, 6)[first]    # even directions give an even line, without teeth
        shell = pts[first] + away * wide
        ink = Image.new("RGB", (4, 4), INK)
        scene.add_geometry(part(shell, joined.reshape(-1)[faces][:, ::-1], -normals[first],
                                np.zeros((len(shell), 2)), ink), geom_name="outline")
    return add_unlit(scene.export(file_type="glb", include_normals=True))


def toon_file(path, picture=None, **options):
    path = Path(path)
    scene = trimesh.load(path, process=False)
    mesh = list(scene.geometry.values())[0] if isinstance(scene, trimesh.Scene) else scene
    target = path.with_name(path.stem + "_toon.glb")
    framed = frame(Image.open(picture)) if picture else None
    target.write_bytes(toonify(mesh, framed, **options))
    return target


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    start = time.time()
    done = toon_file(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"{done}  ({time.time() - start:.1f} s)")
