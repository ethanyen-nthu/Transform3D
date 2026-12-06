# Third-party software and models

Transform3D does not include or redistribute any of the following. It uses them when you run it, and each
has its own licence. Check the current terms yourself.

| Component | Used for | Licence / terms |
|---|---|---|
| [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) and its weights (Stability AI) | Guessing a 3D shape and texture from a picture | Stability AI Community License. The weights are gated on Hugging Face (<https://huggingface.co/stabilityai/stable-fast-3d>). Per the model page: free for research, non-commercial use, and commercial use by organisations and individuals with annual revenue of US$1M or less; above that an enterprise licence is needed. See <https://stability.ai/community-license>. |
| CLIP (via SF3D's `open_clip`) | Recognising what the item is | Loaded from SF3D's own model; see the open_clip project and SF3D for terms |
| [rembg](https://github.com/danielgatis/rembg) | Removing the picture's background | MIT for the code; its model is downloaded on first use |
| numpy, scipy, trimesh, Pillow, PyTorch | Maths, meshes, images | Their own open-source licences (BSD, MIT or similar) |

The three.js viewer used to make the preview pictures is not part of this repository.

If you sell or distribute anything made with SF3D, read Stability AI's licence first. Whether your use
counts as commercial, and whether the revenue limit applies to you, is for you to decide against their
current text.
