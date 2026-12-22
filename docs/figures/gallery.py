"""Build the tutorial gallery from ``gallery.json`` and the executed notebooks.

Extracts one figure per notebook as a thumbnail and writes the card grids of
``docs/source/tutorials.rst`` between its two marker comments.
Run: ``python docs/figures/gallery.py``.
"""

from __future__ import annotations

import base64
import io
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
THUMBNAILS = ROOT / "docs" / "source" / "_static" / "gallery"
PAGE = ROOT / "docs" / "source" / "tutorials.rst"
REPOSITORY = "https://github.com/tjkessler/KoopmanGraph/blob/main/examples"
BEGIN, END = ".. gallery-begin\n", ".. gallery-end\n"
WIDTH = 640
WIDEST = 1.9  # width over height; wider figures are cut between their panels


def crop_to_panels(
    picture: Image.Image, span: list[float] | list[list[float]] | None
) -> Image.Image:
    """Trim the margins and keep the panels that make a readable thumbnail.

    ``span`` gives the left and right edge as fractions of the width, or a list of such
    pairs, whose panels are put side by side. Without it, a figure that is too wide is
    cut at a blank column between two panels.
    """
    if span is not None and isinstance(span[0], list):
        parts = [crop_to_panels(picture, pair) for pair in span]
        joined = Image.new(
            "RGB", (sum(p.width for p in parts), max(p.height for p in parts)), "white"
        )
        left = 0
        for part in parts:
            joined.paste(part, (left, 0))
            left += part.width
        return joined
    ink = (np.asarray(picture.convert("L")) < 250).astype(int)
    rows, columns = np.flatnonzero(ink.sum(1)), np.flatnonzero(ink.sum(0))
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    if span is not None:
        columns = columns[
            (columns >= span[0] * picture.width) & (columns <= span[1] * picture.width)
        ]
        left, right = columns[0], columns[-1] + 1
    elif (right - left) / (bottom - top) > WIDEST:
        ends = [
            int(a) + 1
            for a, b in itertools.pairwise(columns)
            if b - a > picture.width / 90 and 1 < (a - left) / (bottom - top) <= WIDEST
        ]
        right = max(ends, default=right)
    pad = 8
    return picture.crop(
        (
            max(int(left) - pad, 0),
            max(int(top) - pad, 0),
            min(int(right) + pad, picture.width),
            min(int(bottom) + pad, picture.height),
        )
    )


def thumbnail(
    notebook: str,
    index: int,
    span: list[float] | list[list[float]] | None = None,
    rows: list[float] | None = None,
) -> str:
    """Save the chosen PNG output of a notebook and return the file name."""
    cells = json.loads((ROOT / "examples" / notebook).read_text())["cells"]
    images = [
        output["data"]["image/png"]
        for cell in cells
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    picture = Image.open(io.BytesIO(base64.b64decode("".join(images[index]))))
    canvas = Image.new("RGB", picture.size, "white")
    canvas.paste(picture, mask=picture.convert("RGBA").getchannel("A"))
    if rows is not None:  # top and bottom edge as fractions of the height
        top, bottom = (int(edge * canvas.height) for edge in rows)
        canvas = canvas.crop((0, top, canvas.width, bottom))
    canvas = crop_to_panels(canvas, span)
    scale = min(WIDTH / canvas.width, 1.0)
    size = (round(canvas.width * scale), round(canvas.height * scale))
    canvas = canvas.resize(size, Image.Resampling.LANCZOS)
    name = f"{notebook.split('_')[0]}.png"
    canvas.quantize(128).save(THUMBNAILS / name, optimize=True)
    return name


def card(entry: dict) -> str:
    """Return the RST of one gallery card."""
    link = f"{REPOSITORY}/{entry['notebook']}"
    name = thumbnail(
        entry["notebook"], entry["image"], entry.get("span"), entry.get("rows")
    )
    return (
        "   .. container:: card\n\n"
        f"      .. image:: _static/gallery/{name}\n"
        f"         :target: {link}\n"
        f"         :alt: Figure from the tutorial: {entry['title']}\n\n"
        f"      `{entry['title']} <{link}>`__\n\n"
        f"      {entry['blurb']}\n\n"
    )


def main() -> None:
    """Rewrite the generated part of the tutorial page."""
    THUMBNAILS.mkdir(parents=True, exist_ok=True)
    groups = json.loads(Path(__file__).with_name("gallery.json").read_text())
    parts = []
    for group in groups:
        parts.append(f"{group['title']}\n{'-' * len(group['title'])}\n\n")
        if group.get("text"):
            parts.append(group["text"] + "\n\n")
        parts.append(".. container:: card-grid wide\n\n")
        parts.extend(card(entry) for entry in group["entries"])
    page = PAGE.read_text()
    head, rest = page.split(BEGIN)
    _, tail = rest.split(END)
    PAGE.write_text(head + BEGIN + "\n" + "".join(parts) + END + tail)


if __name__ == "__main__":
    main()
