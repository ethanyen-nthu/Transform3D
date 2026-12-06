"""Work out what an item is, then give it the right front-to-back shape. Thickness is set
from the item's own handle, so the proportions hold whatever size or kind it is.

    blade  sharp edges, raised middle, flat guard, round grip   (sword, dagger, knife)
    hammer square head with flat faces, round handle            (hammer, mallet)
    axe    sharp cutting edge, thick by the shaft               (axe, pickaxe)
    any    any other weapon: round shaft, wide parts no thicker than the shaft, soft edges
    round  round all the way through                            (wand, staff, bottle, cup, fruit)
    flat   thin plate with soft edges                           (shield, coin, key)
    box    flat faces and square edges                          (book, chest, crate)
    other  gently puffed                                        (creatures, clothing)
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

THINGS = {
    "blade": ["a sword", "a dagger", "a knife", "a katana", "a rapier"],
    "hammer": ["a hammer", "a war hammer", "a mallet"],
    "axe": ["an axe", "a battle axe", "a pickaxe"],
    "any": ["a spear", "a scythe", "a halberd", "a trident", "a flail", "a whip", "a crossbow",
            "a throwing star", "a boomerang", "a claw weapon", "a gun", "a strange fantasy weapon"],
    "round": ["a magic wand", "a wizard staff", "a potion bottle", "a goblet or cup", "a mace or club",
              "a torch", "a piece of fruit", "a ball or orb", "a mushroom", "an archery bow"],
    "flat": ["a shield", "a coin or medallion", "a key", "a ring or amulet"],
    "box": ["a closed book", "a treasure chest", "a box or crate"],
    "other": ["an animal or creature", "a hat", "a piece of clothing", "a plant"],
}
SURE_ENOUGH = 0.45          # below this, don't trust the guess: use the catch-all
STYLES = tuple(THINGS)


def recogniser(model, device):
    """Uses the picture-recognition model SF3D has already loaded (nothing new to download).
    Returns a function: picture -> (style, what it looks like, how sure 0..1)."""
    import open_clip
    import torch
    from PIL import Image

    estimator = model.image_estimator
    clip, preprocess = estimator.model, estimator.preprocess
    names = [(style, thing) for style, things in THINGS.items() for thing in things]
    words = open_clip.get_tokenizer(estimator.cfg.model)([f"a drawing of {thing}" for _, thing in names])
    with torch.no_grad():
        text = clip.encode_text(words.to(device))
        text = text / text.norm(dim=-1, keepdim=True)

    def look(picture):
        card = Image.new("RGBA", picture.size, (255, 255, 255, 255))
        card.alpha_composite(picture.convert("RGBA"))
        with torch.no_grad():
            seen = clip.encode_image(preprocess(card.convert("RGB")).unsqueeze(0).to(device))
            seen = seen / seen.norm(dim=-1, keepdim=True)
            chance = (100.0 * seen @ text.T).softmax(dim=-1)[0].float().cpu().numpy()
        total = {style: 0.0 for style in THINGS}
        for (style, _), p in zip(names, chance):
            total[style] += float(p)
        style = max(total, key=total.get)
        best = max((i for i, (s, _) in enumerate(names) if s == style), key=lambda i: chance[i])
        sure = total[style]
        return style if sure >= SURE_ENOUGH else "any", names[best][1], sure

    return look


def samples(faces, values, steps):
    """Per-vertex values blended at points spread over every triangle."""
    k = np.array([(a, b, steps - a - b) for a in range(steps + 1) for b in range(steps + 1 - a)]) / steps
    return np.matmul(k, values[faces]).reshape(-1, values.shape[1])   # faster than einsum


def half_width(mask, edge):
    """For every spot: half the width of the part of the outline it belongs to."""
    out = edge.copy()
    for level in np.linspace(1, edge.max(), 24):
        core = edge >= level
        if core.any():
            out[mask & (ndimage.distance_transform_edt(~core) <= level)] = level
    return np.maximum(out, edge)


def wide_part(mask, edge, share):
    """The chunky part of an item (hammer or axe head), without its thin handle."""
    limit = share * edge.max()
    return mask & (ndimage.distance_transform_edt(edge < limit) <= limit * 1.42)


def main_axis(mask):
    """Long direction of an outline: how far along and how far across every spot is."""
    rows, cols = np.nonzero(mask)
    at = np.stack([rows, cols], axis=1).astype(float)
    centre = at.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((at - centre).T))
    long, short = vectors[:, 1], vectors[:, 0]
    r, c = np.indices(mask.shape)
    rel = np.stack([r - centre[0], c - centre[1]], axis=-1)
    return rel @ long, rel @ short


def handle_radius(mask, edge, length):
    """Half the width of the handle or shaft: the yardstick for every other thickness.
    (Cut the item into slices along its long direction; the slimmer slices are the handle.)"""
    along, _ = main_axis(mask)
    t, d = along[mask], edge[mask]
    bins = np.clip(((t - t.min()) / max(np.ptp(t), 1) * 40).astype(int), 0, 39)
    widest = np.zeros(40)
    np.maximum.at(widest, bins, d)
    middle = widest[3:37]                      # leave out the pointed ends
    middle = middle[middle > 0]
    radius = np.percentile(middle, 30) if len(middle) else edge.max()
    return float(np.clip(radius, 0.018 * length, 0.055 * length))


def blade_parts(mask):
    """Split a sword-like item. The widest point (the guard) divides it, and the side that is
    wider on the whole is the blade. Returns maps (0..1) of: blade, guard, pommel."""
    along, _ = main_axis(mask)
    t = along[mask]
    low, high = t.min(), t.max()
    length = high - low
    count, edges = np.histogram(t, bins=60, range=(low, high))
    width = ndimage.uniform_filter1d(count.astype(float), 3)
    guard = int(width[3:-3].argmax()) + 3
    below, above = width[:guard], width[guard + 1:]
    nothing = np.zeros(mask.shape)
    if min(len(below), len(above)) < 8:                  # no real handle: blade all over
        return np.ones(mask.shape), nothing, nothing
    towards = 1.0 if np.median(above) >= np.median(below) else -1.0
    start = (edges[guard] + edges[guard + 1]) / 2 + towards * 0.05 * length
    blade = np.clip((along - start) * towards / (0.04 * length) + 0.5, 0, 1)

    grip_side = width[:guard] if towards > 0 else width[guard + 1:]
    grip_width = np.percentile(grip_side, 35)
    wide = np.clip((width / grip_width - 1.3) / 0.3, 0, 1)             # 1 where it flares out
    middles = (edges[:-1] + edges[1:]) / 2
    flare = np.interp(along, middles, wide)
    end = low if towards > 0 else high                                  # far end of the handle
    at_end = np.clip((0.2 * length - np.abs(along - end)) / (0.04 * length) + 0.5, 0, 1)
    return blade, flare * (1 - blade) * (1 - at_end), flare * (1 - blade) * at_end


def balloon(mask):
    """A smooth dome over the outline, zero at the edge (in cells)."""
    count = int(mask.sum())
    index = np.full(mask.shape, -1)
    index[mask] = np.arange(count)
    rows, cols, value = [np.arange(count)], [np.arange(count)], [np.full(count, 4.0)]
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        other = np.roll(index, step, axis=axis)
        pair = mask & (other >= 0)
        rows.append(index[pair])
        cols.append(other[pair])
        value.append(np.full(int(pair.sum()), -1.0))
    system = sparse.csc_matrix((np.concatenate(value), (np.concatenate(rows), np.concatenate(cols))))
    dome = np.zeros(mask.shape)
    dome[mask] = np.sqrt(np.maximum(spsolve(system, np.full(count, 4.0)), 0))
    return dome


def wanted_depth(style, mask, length):
    """Half the depth wanted at every spot (in cells), plus which spots are square and which
    are round like a tube."""
    edge = ndimage.distance_transform_edt(mask)
    rim = np.maximum(edge - 0.8, 0)                      # distance in from the very outline
    width = half_width(mask, edge)
    soft_width = ndimage.gaussian_filter(width, 2.0)
    tube = np.sqrt(np.maximum(rim * (2 * width - rim), 0))
    square = np.zeros(mask.shape, bool)
    rounded = np.zeros(mask.shape, bool)
    sharp = np.zeros(mask.shape, bool)                  # parts that end in a cutting edge
    grip = handle_radius(mask, edge, length)

    if style == "round":
        rounded = mask
        half = np.minimum(tube, 0.3 * length)
    elif style == "flat":
        half = np.minimum(tube, 0.035 * length)
    elif style == "blade":
        blade, guard, pommel = blade_parts(mask)
        edged = np.minimum(0.55 * soft_width, 0.72 * grip) * np.clip(rim / np.maximum(soft_width, 1), 0, 1)
        held = np.minimum(0.92 * tube, grip)
        cross = np.minimum(tube, 0.72 * grip)             # a guard is a flat bar, not a drum
        knob = np.minimum(tube, 1.1 * grip)
        handle = held * np.clip(1 - guard - pommel, 0, 1) + cross * guard + knob * pommel
        half = edged * blade + handle * (1 - blade)
        rounded = mask & (blade < 0.5) & (guard < 0.5)
        sharp = mask & (blade > 0.5)
    elif style in ("hammer", "box"):
        square = wide_part(mask, edge, 0.65) if style == "hammer" else mask
        parts, count = ndimage.label(square)
        half = np.minimum(tube, 1.2 * grip)              # the handle
        rounded = mask & ~square
        bevel = 0.014 * length
        for n in range(1, count + 1):
            here = parts == n
            deep = min((0.86 if style == "hammer" else 0.45) * edge[here].max(), 0.17 * length)
            half[here] = deep * (0.78 + 0.22 * np.clip(rim[here] / bevel, 0, 1))
    elif style == "axe":
        head = wide_part(mask, edge, 0.55)
        shaft = mask & ~head
        _, across = main_axis(shaft if shaft.sum() > 0.08 * mask.sum() else mask)
        away = np.abs(across)
        far = max(away[head].max(), 1) if head.any() else 1
        blade = np.minimum(0.8 * rim, 1.1 * grip * (1 - 0.75 * np.clip(away / far, 0, 1)))
        half = np.where(head, blade, np.minimum(tube, grip))
        rounded = shaft
        sharp = head
    elif style == "any":
        half = np.minimum(tube, 1.1 * grip)               # nothing much thicker than the shaft
        rounded = mask & (soft_width <= 1.3 * grip)
    else:
        limit = 0.055 * length
        half = limit * np.tanh(0.65 * balloon(mask) / limit)
    half = np.where(mask, np.maximum(half, 0.002 * length), half)     # front and back never touch
    return ndimage.gaussian_filter(half, 0.8), square, rounded, sharp


def reshape(pts, faces, normals, style="other", amount=1.0):
    """New positions for the mesh: same outline from the front, depth to suit the item.
    Also returns facts about each point that the painting needs."""
    length = np.ptp(pts[:, :2], axis=0).max()
    cell = length / 220
    low = pts[:, :2].min(axis=0)
    spot = lambda p: (p[:, 1::-1] - low[::-1]) / cell + 4          # (row, column) on a flat map
    shape = tuple(np.ceil(spot(pts).max(axis=0)).astype(int) + 5)
    cloud = samples(faces, pts, 8)
    at = tuple(np.round(spot(cloud)).astype(int).T)
    near, far = np.full(shape, np.inf), np.full(shape, -np.inf)
    np.minimum.at(near, at, cloud[:, 2])
    np.maximum.at(far, at, cloud[:, 2])
    seen = np.isfinite(near)
    mask = ndimage.binary_closing(seen, iterations=2) | seen

    half_cells, square, rounded, sharp = wanted_depth(style, mask, length / cell)
    wanted = half_cells * cell * amount

    fill = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    near, far = near[tuple(fill)], far[tuple(fill)]
    near, far = ndimage.minimum_filter(near, 3), ndimage.maximum_filter(far, 3)
    middle = ndimage.gaussian_filter((near + far) / 2, 2.0)
    now = np.maximum(ndimage.gaussian_filter((far - near) / 2, 1.0), 0.5 * cell)
    if style not in ("round", "other", "any"):                  # made objects are straight: no wobble
        rows, cols = np.nonzero(seen)
        plane = np.linalg.lstsq(np.stack([rows, cols, np.ones(len(rows))], axis=1),
                                middle[seen], rcond=None)[0]
        r, c = np.indices(shape)
        middle = plane[0] * r + plane[1] * c + plane[2]
    if style == "other":                                 # unknown thing: only ever add depth
        wanted = np.maximum(wanted, ndimage.gaussian_filter((far - near) / 2, 2.0))

    where = spot(pts).T
    read = lambda a: ndimage.map_coordinates(a, where, order=1, mode="nearest")
    mid_here, half_here = read(middle), read(wanted)
    rel = np.clip((pts[:, 2] - read(ndimage.gaussian_filter((near + far) / 2, 2.0))) / read(now), -1, 1)
    if style in ("blade", "hammer", "axe", "box"):       # crisp faces
        snap = np.clip((np.abs(normals[:, 2]) - 0.3) / 0.4, 0, 1)
        rel = np.sign(normals[:, 2]) * snap + rel * (1 - snap)
    out = pts.copy()
    out[:, 2] = mid_here + rel * half_here
    return out, {"from_front": (rel + 1) * half_here,     # how far behind the front face
                 "off_middle": np.abs(rel) * half_here,   # how far from the middle slice
                 "half": half_here,                       # half the depth at that spot
                 "square": read(square.astype(float)) > 0.5,
                 "tube": read(rounded.astype(float)) > 0.5,
                 "sharp": read(sharp.astype(float)) > 0.5}
