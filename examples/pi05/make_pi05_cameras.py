#!/usr/bin/env python3
"""Build the three Pi0.5 camera frames used by ``curl_pi05.sh`` from red_block.png.

Pi0.5 expects one image per camera — ``num_cameras = 3`` (base, left wrist, right
wrist) in ``mstar/model/pi05/config.py``, each 224x224 (``vit_image_size``). We
only ship one photo of the scene, so the wrist views are synthesized from it: a
quadrilateral warp stands in for a lens sitting low and to one side of the target
cube, with a small exposure offset per camera so the three frames aren't
byte-identical. Good enough to exercise the SigLIP encoder and the full
prefill -> flow-matching path with real image statistics; it is not a substitute
for genuine multi-camera capture.

    python3 examples/pi05/make_pi05_cameras.py
"""

from pathlib import Path

from PIL import Image, ImageEnhance

SIZE = 224  # Pi05Config.vit_image_size
HERE = Path(__file__).parent
SOURCE = HERE / "red_block.png"


def load_scene() -> Image.Image:
    """Load red_block.png, compositing any alpha onto white."""
    img = Image.open(SOURCE)
    if img.mode != "RGBA":
        return img.convert("RGB")
    flat = Image.new("RGB", img.size, (255, 255, 255))
    flat.paste(img, mask=img.split()[-1])
    return flat


def wrist_view(
    scene: Image.Image,
    quad: tuple[int, ...],
    *,
    brightness: float,
    contrast: float,
) -> Image.Image:
    """Map a source quadrilateral (nw, sw, se, ne) onto a SIZE x SIZE frame."""
    view = scene.transform(
        (SIZE, SIZE), Image.QUAD, data=quad, resample=Image.BICUBIC
    )
    view = ImageEnhance.Brightness(view).enhance(brightness)
    return ImageEnhance.Contrast(view).enhance(contrast)


def main() -> None:
    scene = load_scene()
    print(f"source {SOURCE.name}: {scene.size[0]}x{scene.size[1]}")

    # Base camera: the whole scene, as an overhead//third-person view would see it.
    scene.resize((SIZE, SIZE), Image.LANCZOS).save(HERE / "base_cam.png")

    # Left wrist: closes in on the red cube in the left cluster (~x 45-155,
    # y 95-190 in the 545x366 source), skewed as if the lens sits low and left.
    wrist_view(
        scene,
        (8, 55, 0, 300, 300, 255, 255, 85),
        brightness=1.06,
        contrast=1.04,
    ).save(HERE / "left_wrist_cam.png")

    # Right wrist: closes in on the red cube nearer the centre (~x 225-330,
    # y 175-235), skewed from the opposite side.
    wrist_view(
        scene,
        (185, 120, 160, 345, 470, 300, 430, 135),
        brightness=0.94,
        contrast=1.08,
    ).save(HERE / "right_wrist_cam.png")

    for name in ("base_cam.png", "left_wrist_cam.png", "right_wrist_cam.png"):
        path = HERE / name
        print(f"wrote {name} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
