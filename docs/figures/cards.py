"""Crop card thumbnails for the documentation landing page from the figures."""

from __future__ import annotations

from PIL import Image
from style import OUTPUT

# Name of the card, source figure, and crop box as fractions of width and height.
CROPS = {
    "card-concepts": ("concept", (0.365, 0.17, 0.68, 1.0)),
    "card-quickstart": ("hero", (0.38, 0.0, 0.69, 0.86)),
    "card-tutorials": ("physics", (0.02, 0.515, 0.335, 0.995)),
    "card-trust": ("trust", (0.445, 0.0, 1.0, 1.0)),
}
# Parts of neighbouring panels to blank before cropping, in the same fractions.
BLANK = {"card-concepts": [(0.655, 0.44, 0.75, 0.55)]}
SIZE = (640, 400)


def make() -> None:
    """Write one PNG per card, padded with white to a common shape."""
    for name, (source, box) in CROPS.items():
        picture = Image.open(OUTPUT / f"{source}.png").convert("RGB")
        width, height = picture.size

        def pixels(fractions, size=(width, height, width, height)):
            return tuple(round(f * s) for f, s in zip(fractions, size, strict=True))

        for area in BLANK.get(name, []):
            picture.paste("white", pixels(area))
        crop = picture.crop(pixels(box))
        scale = min(SIZE[0] / crop.width, SIZE[1] / crop.height)
        crop = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)),
            Image.Resampling.LANCZOS,
        )
        card = Image.new("RGB", SIZE, "white")
        card.paste(crop, ((SIZE[0] - crop.width) // 2, (SIZE[1] - crop.height) // 2))
        card.save(OUTPUT / f"{name}.png", optimize=True)


if __name__ == "__main__":
    make()
