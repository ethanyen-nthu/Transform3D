"""The sides of an item, designed as their own surface instead of being smeared from the front.

The outline of the picture is "unrolled" into a long band: along the band is the way round the
outline, across it is front to back. The band is filled at true scale (one picture pixel stays one
pixel, so nothing is stretched), then finished like a drawn object:

    thick parts narrower than the part is wide: its two rims keep their real size and the middle
        shows the middle of the part (so gems, straps and plates carry on round the side)
    round parts: the cross-section of the picture, with a soft cel highlight and shadow
    square parts: a bright bevel, an ink groove and framed panels
    every part: light from the upper left
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import cKDTree

from shapes import half_width, samples

ROW = 2048        # width of the texture
TALL = 128        # height of one row of band
LAP = 64          # overlap between rows, wider than any triangle


def outlines(solid):
    """Closed paths of pixel corners (x, y) round every piece and hole of the item."""
    high, wide = solid.shape
    pad = np.pad(solid, 1)
    after = {}
    # for each of the four neighbours: where it is empty, one step of the path (item on one side)
    for (dr, dc), (x0, y0), (x1, y1) in (((-1, 0), (1, 0), (0, 0)), ((0, -1), (0, 0), (0, 1)),
                                         ((1, 0), (0, 1), (1, 1)), ((0, 1), (1, 1), (1, 0))):
        rows, cols = np.nonzero(solid & ~pad[1 + dr:1 + dr + high, 1 + dc:1 + dc + wide])
        start = (rows + y0) * (wide + 1) + cols + x0
        end = (rows + y1) * (wide + 1) + cols + x1
        for a, b in zip(start.tolist(), end.tolist()):
            after.setdefault(a, []).append(b)
    paths = []
    while after:
        first = here = next(iter(after))
        path = []
        while here in after:
            path.append(here)
            ahead = after[here].pop()
            if not after[here]:
                del after[here]
            here = ahead
            if here == first:
                break
        if len(path) >= 24:
            paths.append(np.stack([np.array(path) % (wide + 1), np.array(path) // (wide + 1)], axis=1))
    return paths


def smoothed(path, solid, pace=1.0):
    """A path at even steps (pace pixels apart), with the direction along it and the direction into the item."""
    xy = ndimage.gaussian_filter1d(path.astype(float), 4.0, axis=0, mode="wrap")
    loop = np.vstack([xy, xy[:1]])
    gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))])
    total = max(int(gone[-1] / pace), 8)
    steps = np.arange(total) * gone[-1] / total
    xy = np.stack([np.interp(steps, gone, loop[:, i]) for i in (0, 1)], axis=1)
    along = ndimage.gaussian_filter1d(xy, max(7.0 / pace, 1.5), axis=0, order=1, mode="wrap")
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    inward = np.stack([along[:, 1], -along[:, 0]], axis=1)
    probe = np.clip((xy + inward * 5).astype(int), 0, solid.shape[0] - 1)
    if solid[probe[:, 1], probe[:, 0]].mean() < 0.5:
        inward = -inward
    return xy, along, inward


def corners(path, loose=10.0):
    """Indices of the path where it really changes direction (the outline as straight strokes)."""
    far = int(np.argmax(((path - path[0]) ** 2).sum(axis=1)))
    keep = {0, far}
    todo = [(0, far), (far, len(path))]
    while todo:
        a, b = todo.pop()
        if b - a < 8:
            continue
        start, end = path[a], path[b % len(path)]
        line = end - start
        length = max(np.hypot(*line), 1e-9)
        off = np.abs((path[a:b, 0] - start[0]) * line[1] - (path[a:b, 1] - start[1]) * line[0]) / length
        worst = int(off.argmax())
        if off[worst] > loose and 0 < worst < b - a - 1:
            keep.add(a + worst)
            todo += [(a, a + worst), (a + worst, b)]
    return sorted(keep)


def straightened(xy, inward):
    """For looking across the item: each stroke of the outline gets one straight edge and one
    direction, so the side's design runs straight instead of fanning out round bends."""
    foot = xy.copy()
    # short, wiggly strokes get a direction averaged over a long stretch (no mosaic of directions)
    way = ndimage.gaussian_filter1d(inward, 14.0, axis=0, mode="wrap")
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    marks = corners(xy) + [len(xy)]
    for a, b in zip(marks[:-1], marks[1:]):
        start, end = xy[a], xy[b % len(xy)]
        line = (end - start) / max(np.linalg.norm(end - start), 1e-9)
        if b - a < 40 or not line.any():
            way[a:b] = way[a:b]
            continue
        turned = np.array([-line[1], line[0]])
        if turned @ inward[a:b].sum(axis=0) < 0:
            turned = -turned
        foot[a:b] = start + ((xy[a:b] - start) @ line)[:, None] * line
        way[a:b] = turned
    return foot, way


def read(image, spots):
    """Image values at (x, y) pixel positions."""
    cell = np.clip(np.round(spots - 0.5).astype(int), 0, image.shape[0] - 1)
    return image[cell[..., 1], cell[..., 0]]


def band(art, solid, spots, depth, faces, side, round_face, box_face):
    """art: the cleaned picture (pixels). spots: where each point sits on it (pixels).
    depth: each point's front-to-back position (pixels, front is smaller). side: which triangles are
    sides. Returns the band (rows of TALL x ROW, stacked) and, for each side triangle corner, its
    spot (x, y) in the band."""
    size = solid.shape[0]
    rough = outlines(solid)
    pace = max(1.0, sum(len(p) for p in rough) / 7000)     # very long outlines: coarser steps
    paths = [smoothed(p, solid, pace) for p in rough]
    xy, along, inward = (np.concatenate([p[i] for p in paths]) for i in range(3))
    lengths = np.array([len(p[0]) for p in paths])
    begins = np.concatenate([[0], np.cumsum(lengths)])[:-1]
    count = len(xy)
    looks = [straightened(p[0], p[2]) for p in paths]
    foot, way = (np.concatenate([a[i] for a in looks]) for i in range(2))

    # how far straight across the item reaches from each spot of the outline
    reach = np.arange(2, 640, 2.0)
    rays = foot[:, None, :] + way[:, None, :] * reach[None, :, None]
    inside = read(solid, rays)
    inside[:, :4] = True
    # ... but stop where the ray leaves this part for a much thinner one (head -> handle)
    small = ndimage.zoom(solid.astype(np.float32), 0.25, order=1) > 0.5
    edge = ndimage.distance_transform_edt(small)
    thickness = half_width(small, edge) * 4.0
    local = read(thickness, rays / 4.0)
    usual = np.median(local[:, 2:20], axis=1)[:, None]
    inside &= ~((local < 0.45 * usual) & (reach[None, :] > usual))
    across = np.where(inside.all(axis=1), reach[-1], reach[np.argmin(inside, axis=1)])

    # the model's front and back along that same line
    cloud = samples(faces, np.column_stack([spots, depth]), 6)
    cell = np.clip((cloud[:, :2] / 4).astype(int), 0, size // 4 - 1)
    flat = cell[:, 1] * (size // 4) + cell[:, 0]
    near = np.full((size // 4) ** 2, np.inf)
    far = np.full((size // 4) ** 2, -np.inf)
    np.minimum.at(near, flat, cloud[:, 2])
    np.maximum.at(far, flat, cloud[:, 2])
    near = ndimage.minimum_filter(near.reshape(size // 4, -1), 3)
    far = ndimage.maximum_filter(far.reshape(size // 4, -1), 3)
    within = reach[None, :] <= across[:, None]
    front = np.where(within, read(near, rays / 4.0), np.inf).min(axis=1)
    back = np.where(within, read(far, rays / 4.0), -np.inf).max(axis=1)
    lost = ~(np.isfinite(front) & np.isfinite(back))
    front[lost], back[lost] = np.median(depth), np.median(depth) + 1

    def calm(values, middle=15, soft=3.0):
        out = values.copy()
        for begin, n in zip(begins, lengths):
            part = ndimage.median_filter(values[begin:begin + n], middle, mode="wrap")
            out[begin:begin + n] = ndimage.gaussian_filter1d(part, soft, mode="wrap")
        return out

    # which outline spot belongs to each side triangle, and what kind of part is there
    chosen = np.nonzero(side)[0]
    corner = spots[faces[chosen]]
    middle = corner.mean(axis=1)
    _, nearest = cKDTree(xy).query(middle)
    kinds = []
    for flags in (round_face, box_face):
        votes = np.bincount(nearest, weights=flags[chosen].astype(float), minlength=count)
        total = np.bincount(nearest, minlength=count).astype(float)
        spread = [ndimage.gaussian_filter1d(a, 8.0, mode="wrap") for a in (votes, total)]
        kinds.append(spread[0] / np.maximum(spread[1], 1e-9) > 0.5)
    is_round, is_box = kinds

    wall_z = depth[faces[chosen]]
    near_wall, far_wall = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(near_wall, nearest, wall_z.min(axis=1))
    np.maximum.at(far_wall, nearest, wall_z.max(axis=1))
    for begin, n in zip(begins, lengths):                  # fill the gaps between triangles
        for wall, widen in ((near_wall, ndimage.minimum_filter1d), (far_wall, ndimage.maximum_filter1d)):
            part = widen(wall[begin:begin + n], 13, mode="wrap")
            wall[begin:begin + n] = part
    own = np.isfinite(near_wall) & np.isfinite(far_wall) & ~is_round    # round parts keep the whole cross-section
    front, back = np.where(own, near_wall, front), np.where(own, far_wall, back)

    across, front, back = calm(across, 31), calm(front), calm(back)
    deep = np.maximum(back - front, 2.0)

    # fill the band: front to back runs down it
    t = (np.arange(TALL) + 0.5)[:, None] / TALL
    p = t * deep[None, :]                                  # pixels from the front face
    rim = np.minimum(np.minimum(0.3 * deep, 0.3 * across), 40.0)
    sliced = np.where(p < rim, p, np.where(p > deep - rim, across - (deep - p),
                                           across / 2 + (p - deep / 2)))
    x = np.where(deep >= across, p * across / deep, sliced)
    x = np.clip(x, np.minimum(3.0, across / 2), np.maximum(across - 3.0, across / 2))
    where = foot[None, :, :] + way[None, :, :] * x[..., None]
    colour = np.stack([ndimage.map_coordinates(art[..., c], [where[..., 1] - 0.5, where[..., 0] - 0.5],
                                               order=1, mode="nearest") for c in range(3)], axis=-1)
    soft = Image.fromarray(np.clip(colour, 0, 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
    colour = np.asarray(soft, np.float32)

    # finishing, like a drawn object
    outward = -way
    towards = -0.45 * outward[:, 0] - 0.9 * outward[:, 1]          # light from the upper left
    light = 0.72 + 0.22 * np.clip((towards + 0.35) / 0.8, 0, 1)
    shade = np.ones((TALL, count)) * light[None, :]

    def stripe(distance, half):                            # 1 inside a line, soft at its borders
        return np.clip(half + 0.8 - np.abs(distance), 0, 1)

    # round parts: same tone as the front where they meet it, then a cel highlight and shadow
    turn = np.broadcast_to(t, shade.shape)
    into = np.clip((np.minimum(turn, 1 - turn) - 0.16) / 0.16, 0, 1)
    cel = (1 + 0.20 * np.clip((0.09 - np.abs(turn - 0.40)) / 0.03, 0, 1)
           - 0.14 * np.clip((turn - 0.62) / 0.05, 0, 1) * np.clip((0.86 - turn) / 0.05, 0, 1))
    shade = np.where(is_round[None, :], (1 + (shade - 1) * into) * cel, shade)

    flat_side = ~is_round & (deep > 30)
    if flat_side.any():
        edge_wide = np.clip(0.06 * deep, 3.0, 9.0)
        from_edge = np.minimum(p, deep - p)
        bevel = stripe(from_edge - edge_wide / 2, edge_wide / 2)
        groove = stripe(from_edge - edge_wide - 2.0, 1.6)
        finish = shade * (1 + 0.32 * bevel) * (1 - 0.42 * groove)
        framed = is_box & (across - deep > 16) & (deep > 70)       # square parts: framed panels
        inset = np.minimum(np.abs(p - rim), np.abs(p - (deep - rim)))
        finish = np.where(framed, finish * (1 - 0.40 * stripe(inset, 1.5))
                          * (1 + 0.22 * stripe(inset - 3.5, 1.5)), finish)
        shade = np.where(flat_side[None, :], finish, shade)
    colour = np.clip(colour * shade[..., None], 0, 255)

    # lay the band out in rows, each outline padded at both ends so it joins up
    pieces = [colour[:, begin + np.arange(-LAP, n + LAP) % n] for begin, n in zip(begins, lengths)]
    starts = np.concatenate([[0], np.cumsum(lengths + 2 * LAP)])[:-1] + LAP
    strip = np.concatenate(pieces, axis=1)
    step = ROW - 2 * LAP
    squeeze = max(1.0, strip.shape[1] / (step * 8))        # very long outlines: a little coarser
    if squeeze > 1:
        strip = ndimage.zoom(strip, (1, 1 / squeeze, 1), order=1)
    rows = max(1, int(np.ceil(strip.shape[1] / step)))
    sheet = np.zeros((rows * TALL, ROW, 3), np.float32)
    for r in range(rows):
        piece = strip[:, r * step:r * step + ROW]
        sheet[r * TALL:(r + 1) * TALL, :piece.shape[1]] = piece

    # where each corner of each side triangle sits on the sheet
    contour = np.searchsorted(begins, nearest, side="right") - 1
    walked = nearest - begins[contour]
    u = walked[:, None] + ((corner - middle[:, None, :]) * along[nearest][:, None, :]).sum(axis=-1) / pace
    u = (starts[contour][:, None] + np.clip(u, -LAP + 1, lengths[contour][:, None] + LAP - 2)) / squeeze
    row = np.clip((u.min(axis=1) // step).astype(int), 0, rows - 1)
    u = np.clip(u - row[:, None] * step, 0.5, ROW - 0.5)
    v = (depth[faces[chosen]] - front[nearest][:, None]) / deep[nearest][:, None]
    v = row[:, None] * TALL + np.clip(v, 0, 1) * (TALL - 2) + 1
    return sheet, np.stack([u, v], axis=-1)
