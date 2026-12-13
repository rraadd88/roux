"""The assets of the figures: drawings made outside the workflow (e.g. schematics), as the pages of a pdf (e.g.
`to_docs/assets.pdf`), a graphic per page with its name in a text box at the bottom of the page. Each page is saved as
`<assets dir>/<name>.svg`: the name path-neutralised (e.g. `Tumors_dataset`), the text box removed and the canvas shrunk
to the graphic. In a figure, an asset is a plot of a panel in the `figs` of `to_pub.cfg` (`to_docs/assets/<name>.svg`),
composed by `roux/workflow/figs.py` (vector in the pdf and svg figures).

Usage (from the repo root): `roux run-workflow --assets [<pdf>] [<assets dir>] [--force]` (only when the pdf is
newer than its pages' svgs, unless `--force`; `roux run-workflow --figs` runs it too). Other svgs in the assets dir (not
from the pdf) are kept as they are.

Also saved plots that can't be redrawn here (e.g. made with a package not in the environment), as assets: the `plot_assets` of `to_pub.cfg`
({name: the plot's pdf}) -> `<assets dir>/<name>.svg` (`to_plot_assets`; run by `roux run-workflow --figs`).
"""

import argparse
import re
from pathlib import Path


ASSETS_PDF = "to_docs/assets.pdf"
ASSETS_DIR = "to_docs/assets"


def get_name(text: str) -> str:
    """A path-neutral name from a text (runs of other characters than letters, digits, `.`, `-` -> `_`)."""
    name = re.sub(r"[^A-Za-z0-9.-]+", "_", text.strip()).strip("_")
    if not name:
        raise ValueError(f"no name from {text!r}")
    return name


def get_label(page, bottom: float = 0.15) -> tuple:
    """The page's label: its lowest text block within the bottom `bottom` of the page (rect, text)."""
    import pymupdf  ## the optional dependency, imported when used

    H = page.rect.height
    blocks = [
        b for b in page.get_text("blocks") if b[4].strip() and b[1] >= H * (1 - bottom)
    ]
    if not blocks:
        raise ValueError(
            f"page {page.number + 1}: no text box in the bottom {bottom:.0%} of the page (the name)"
        )
    b = max(blocks, key=lambda b: b[3])
    return pymupdf.Rect(b[:4]), " ".join(b[4].split())


def is_visible(d: dict) -> bool:
    """Whether a drawing (`page.get_drawings()`) is visible: a fill or a stroke, with a colour and an opacity > 0."""
    fill = (
        "f" in (d.get("type") or "")
        and d.get("fill") is not None
        and (d.get("fill_opacity") or 0) > 0
    )
    stroke = (
        "s" in (d.get("type") or "")
        and d.get("color") is not None
        and (d.get("stroke_opacity") or 0) > 0
    )
    return fill or stroke


def get_graphic_rect(page, label_rect, pad: float = 1):
    """The extent of the page's graphic: its visible drawings (but a page-sized background and those around the label;
    invisible ones, e.g. the frames of text boxes, skipped), texts (but the label) and images, padded by `pad` pt,
    within the page."""
    import pymupdf  ## the optional dependency, imported when used

    area, rect = page.rect.get_area(), pymupdf.Rect()
    around = pymupdf.Rect(label_rect) + (-6, -6, 6, 6)
    for d in page.get_drawings():
        r = d["rect"] & page.rect
        if (
            r.is_empty
            or r.get_area() >= 0.9 * area
            or around.contains(r)
            or not is_visible(d)
        ):
            continue
        rect |= r
    for b in page.get_text("blocks"):
        r = pymupdf.Rect(b[:4])
        if b[4].strip() and not around.contains(r):
            rect |= r
    for im in page.get_images(full=True):
        rect |= page.get_image_bbox(im)
    if rect.is_empty:
        raise ValueError(f"page {page.number + 1}: no graphic")
    return (rect + (-pad, -pad, pad, pad)) & page.rect


def drop_background(svg: str, page_rect, share: float = 0.9) -> str:
    """An svg (of a pdf page) without its page-sized white rectangles (the page's background: beyond the cropped
    canvas, hidden only by the viewBox; once the svg is inlined into a figure, e.g. by MuPDF, it would cover it): the
    white-filled `M x y H x V y H x Z` paths whose transformed size is at least `share` of the page's."""

    def is_background(m) -> bool:
        tag = m.group(0)
        d = re.search(
            r'\sd="M\s*([-\d.]+)[ ,]([-\d.]+)\s*H\s*([-\d.]+)\s*V\s*([-\d.]+)\s*H\s*[-\d.]+\s*Z"',
            tag,
        )
        if not d or not re.search(r'fill="#(?:fff|ffffff)"', tag, re.IGNORECASE):
            return False
        t = re.search(
            r'transform="matrix\(([-\d.e]+),[-\d.e]+,[-\d.e]+,([-\d.e]+)', tag
        )
        sx, sy = (abs(float(t.group(1))), abs(float(t.group(2)))) if t else (1, 1)
        x0, y0, x1, y1 = map(float, d.groups())
        return (
            abs(x1 - x0) * sx >= share * page_rect.width
            and abs(y1 - y0) * sy >= share * page_rect.height
        )

    return re.sub(
        r"<path\b[^>]*/>", lambda m: "" if is_background(m) else m.group(0), svg
    )


def to_assets(
    pdf_path: str = ASSETS_PDF, output_dir: str = ASSETS_DIR, force: bool = False
) -> list:
    """The pages of the assets pdf as svgs (`<output_dir>/<name>.svg`); the pdf itself unchanged. Only if the pdf is
    newer than the svgs (`is_stale`), unless `force`. Returns the paths written."""
    import pymupdf  ## the optional dependency, imported when used

    if not force and not is_stale(pdf_path, output_dir):
        return []
    doc = pymupdf.open(pdf_path)
    names, paths = {}, []
    for page in doc:
        label_rect, text = get_label(page)
        name = get_name(text)
        if name in names:
            raise ValueError(
                f"pages {names[name]} and {page.number + 1}: the same name {name!r}"
            )
        names[name] = page.number + 1
        rect = get_graphic_rect(page, label_rect)
        page.add_redact_annot(label_rect)  ## the label removed (only in memory)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
        page.set_cropbox(rect)  ## the canvas shrunk to the graphic
        path = Path(output_dir) / f"{name}.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            drop_background(page.get_svg_image(text_as_path=True), page.mediabox)
        )
        paths.append(str(path))
    return paths


def to_plot_assets(
    plots: dict, output_dir: str = ASSETS_DIR, root: str = ".", force: bool = False
) -> list:
    """Saved plots that can't be redrawn here (e.g. made with a package not in the environment) as assets:
    `plots` {name: the plot's pdf, relative to `root`} -> `<output_dir>/<name>.svg` (its first page, text as paths, the
    white page background dropped). Only if the svg is missing or older than the pdf, unless `force`; a missing pdf:
    an error. Returns the paths written."""
    import pymupdf  ## the optional dependency, imported when used

    paths = []
    for name, pdf in (plots or {}).items():
        pdf, path = Path(root) / pdf, Path(output_dir) / f"{get_name(name)}.svg"
        if not pdf.exists():
            raise FileNotFoundError(
                f"the plot asset `{name}`: {pdf} (made by its step)"
            )
        if not force and path.exists() and path.stat().st_mtime >= pdf.stat().st_mtime:
            continue
        page = pymupdf.open(pdf)[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            drop_background(page.get_svg_image(text_as_path=True), page.mediabox)
        )
        paths.append(str(path))
    return paths


def is_stale(pdf_path: str = ASSETS_PDF, output_dir: str = ASSETS_DIR) -> bool:
    """Whether an svg of a page of the assets pdf is missing or older than the pdf (the other svgs of `output_dir`,
    made elsewhere, not considered)."""
    import pymupdf  ## the optional dependency, imported when used

    if not Path(pdf_path).exists():
        return False
    t = Path(pdf_path).stat().st_mtime
    for page in pymupdf.open(pdf_path):
        p = Path(output_dir) / f"{get_name(get_label(page)[1])}.svg"
        if not p.exists() or p.stat().st_mtime < t:
            return True
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        default=ASSETS_PDF,
        help=f"the assets pdf (default {ASSETS_PDF})",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=ASSETS_DIR,
        help=f"the svgs' folder (default {ASSETS_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="all the pages again, also if their svgs are up to date",
    )
    args = parser.parse_args()
    for p in to_assets(args.pdf, args.output_dir, force=args.force):
        print(p)
