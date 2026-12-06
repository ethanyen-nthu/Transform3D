"""Picture -> cartoon 3D item (.glb), using Stable Fast 3D (SF3D).

Run it with SF3D's own Python. Either keep it open and drag pictures in:
    <stable-fast-3d>/.venv/bin/python fast3d.py
or convert in one go and exit:
    <stable-fast-3d>/.venv/bin/python fast3d.py sword.png hammer.png
    <stable-fast-3d>/.venv/bin/python fast3d.py thing.png hammer thick

Add "cpu" to use the processor only. If SF3D is not in ~/stable-fast-3d, set SF3D_DIR to its folder.
It works out what each item is and shapes it to suit. Words you can add after a picture:
    sword hammer axe weapon round flat box   pick the shape yourself if it guesses wrong
    thick / thin                      fatter or slimmer
    asis                              keep the AI's own depth
    noback                            don't copy the front picture onto the back (characters, text)
In one-go mode the words apply to every picture named in that command.
"""
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
if "cpu" in sys.argv[1:]:
    os.environ["SF3D_USE_CPU"] = "1"

import faulthandler
import shlex
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

SF3D_DIR = Path(os.environ.get("SF3D_DIR", "~/stable-fast-3d")).expanduser()
GIVE_UP_AFTER = 120  # seconds per picture before reporting where it froze
SHAPE_WORDS = {"sword": "blade", "blade": "blade", "hammer": "hammer", "axe": "axe",
               "round": "round", "flat": "flat", "box": "box", "weapon": "any", "any": "any",
               "other": "other", "asis": "asis"}
OPTION_WORDS = set(SHAPE_WORDS) | {"thick", "thin", "noback"}


def bake_on_cpu(model, device):
    """The colour-painting step froze on the Mac graphics chip, so run just that part
    on the processor and hand the results back."""
    from sf3d.models.mesh import Mesh

    unwrap = Mesh.unwrap_uv

    def unwrap_cpu(mesh, *args, **kwargs):
        mesh.v_pos = mesh.v_pos.cpu().contiguous()
        mesh.t_pos_idx = mesh.t_pos_idx.cpu().contiguous()
        mesh._v_nrm = mesh._v_tng = None
        unwrap(mesh, *args, **kwargs)
        for name in ("v_pos", "t_pos_idx", "_v_tex", "_v_nrm", "_v_tng"):
            setattr(mesh, name, getattr(mesh, name).contiguous().to(device))

    Mesh.unwrap_uv = unwrap_cpu

    def on_cpu(function):
        def run(*args):
            moved = [a.cpu().contiguous() if hasattr(a, "cpu") else a for a in args]
            return function(*moved).to(device)
        return run

    model.baker.rasterize = on_cpu(model.baker.rasterize)
    model.baker.interpolate = on_cpu(model.baker.interpolate)


def load():
    if not SF3D_DIR.is_dir():
        sys.exit(f"Can't find the stable-fast-3d folder at {SF3D_DIR}. Set SF3D_DIR to where it is.")
    sys.path.insert(1, str(SF3D_DIR))
    import rembg
    import torch
    from sf3d.system import SF3D
    from sf3d.utils import get_device

    device = get_device()
    model = SF3D.from_pretrained("stabilityai/stable-fast-3d",
                                 config_name="config.yaml", weight_name="model.safetensors")
    model.to(device)
    model.eval()
    if device == "mps":
        bake_on_cpu(model, device)
    return model, rembg.new_session(), device


def cut_out(image, session):
    """Plain or see-through background: quick colour cut-out. Anything busier: the AI cut-out."""
    import numpy as np
    from PIL import Image
    from sf3d.utils import remove_background

    rgba = np.array(image)
    if rgba[..., 3].min() == 255:
        px = rgba[..., :3].astype(np.int16)
        border = np.concatenate([px[2], px[-3], px[:, 2], px[:, -3]])
        plain = (np.abs(border - np.median(border, axis=0)).max(axis=1) < 24).mean()
        if plain > 0.98:
            from toon import frame
            try:
                quick = frame(image)
                if 0.03 < (np.array(quick)[..., 3] > 127).mean() < 0.9:
                    return quick
            except ValueError:
                pass
    return remove_background(image, session)


def convert(path, model, session, look=None, style=None, thick=1.0, copy_back=True):
    import torch
    from PIL import Image
    import importlib
    import shapes
    import sides
    import toon
    from sf3d.utils import resize_foreground

    importlib.reload(shapes)        # pick up edits without restarting
    importlib.reload(sides)
    importlib.reload(toon)

    start = time.time()
    image = cut_out(Image.open(path).convert("RGBA"), session)
    image = resize_foreground(image, 0.85)
    cut = time.time()
    if style:
        print(f"shape: {style} (your choice)")
    elif look:
        try:
            style, thing, sure = look(image)
            print(f"looks like: {thing} -> {style} shape ({sure:.0%} sure). "
                  "Wrong? Drag it again and type sword, hammer, axe, weapon, round, flat or box after it.")
        except Exception as error:
            print(f"couldn't tell what it is ({type(error).__name__}: {error}); using a plain shape")
    cut_and_looked = time.time()
    with torch.no_grad():
        mesh, _ = model.run_image([image], bake_resolution=384, remesh="none", vertex_count=-1)
    built = time.time()
    target = path.with_name(path.stem + "_3d.glb")
    # the same framed picture the AI saw gets painted onto its shape
    target.write_bytes(toon.toonify(mesh, image, copy_back=copy_back, thick=thick,
                                    style=style or "any"))
    end = time.time()
    print(f"saved {target}")
    print(f"took {end - start:.1f} s  (cut-out {cut - start:.1f}, 3D {built - cut_and_looked:.1f}, "
          f"cartoon {end - built:.1f})")


def dropped_paths(line):
    """What a terminal types when files are dragged in -> list of paths."""
    try:
        if os.name == "nt":                       # Windows paths use backslashes
            parts = [p.strip('"\'') for p in shlex.split(line, posix=False)]
        else:
            parts = shlex.split(line)
    except ValueError:
        parts = [line.strip()]
    return [Path(p).expanduser() for p in parts]


def handle(paths, model, session, look):
    """Convert every picture in the list, using any option words in it. True if all worked."""
    words = [p.name.lower() for p in paths if p.name.lower() in OPTION_WORDS]
    style = next((SHAPE_WORDS[w] for w in words if w in SHAPE_WORDS), None)
    fine = True
    for path in paths:
        if path.name.lower() in OPTION_WORDS and not path.is_file():
            continue
        if not path.is_file():
            print(f"can't find {path}")
            fine = False
            continue
        try:
            if path.suffix.lower() == ".glb":
                from toon import toon_file
                print(f"saved {toon_file(path)}")
                continue
            print("working...", flush=True)
            # if it freezes, print where and stop instead of hanging for ever
            faulthandler.dump_traceback_later(GIVE_UP_AFTER, exit=True)
            convert(path, model, session, look, style,
                    thick=1.5 if "thick" in words else 0.7 if "thin" in words else 1.0,
                    copy_back="noback" not in words)
        except Exception as error:
            print(f"failed: {type(error).__name__}: {error}")
            fine = False
        finally:
            faulthandler.cancel_dump_traceback_later()
    return fine


def main():
    asked = [Path(a).expanduser() for a in sys.argv[1:] if a != "cpu"]
    print("Loading the AI (only once)...", flush=True)
    start = time.time()
    model, session, device = load()
    try:
        import shapes
        look = shapes.recogniser(model, device)
    except Exception as error:
        look = None
        print(f"item recognition is off ({type(error).__name__}: {error}); type the shape yourself")
    print(f"Ready in {time.time() - start:.0f} s, using {device}.")
    if asked:                                     # one-go mode
        sys.exit(0 if handle(asked, model, session, look) else 1)
    while True:
        try:
            line = input("\nDrag a picture here and press Enter (q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line.lower() in ("q", "quit", "exit"):
            return
        handle(dropped_paths(line), model, session, look)


if __name__ == "__main__":
    main()
