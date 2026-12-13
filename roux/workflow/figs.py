"""The composition of the figures from their panels' plots: the plots' areas from the figs layout config
(`to_docs/figs_layout.yaml`, `roux.workflow.figs_layout`), the plots from the `figs` of `to_pub.cfg`. Plots compose
panels (A, B, ...), panels compose the figures. Used by `roux run-workflow --figs`.

A box (area) of the layout is one plot, its id as the review files' (`results/<version>/plots/fig<id>`): the panel and
the plot's number in the panel's `plots` (from 1, e.g. `C1`, `C2`), or the panel alone if it has one plot (e.g. `F`).
A plot's title: centred above its box; the panel's id (at the left) and title (centred over the total width of its
boxes): one line higher (no overlap with the plots' titles). The boxes of the panels without plots in `to_pub.cfg`
are skipped; a panel's plots without a box: listed.

A saved plot (roux `to_plot`: `<plot>/plot.py` + its data and config) is redrawn into its area by roux `read_plot`;
a plot saved only as an image (`.png`) is shown as the image. Each plot gets its area as `ax` and as `fig` (a
subfigure, for the plots of several axes); a `plot.py` that draws into neither leaves its area blank (listed; an
error with `validate=True`), to be fixed later in the step that saves it.

The figure-level edits (`to_docs/figs_edits.yaml`, hand-written): an overlay on the raw plots, applied at each
composition (the raw plots untouched, redrawn from their source each time). {plot path of `to_pub.cfg` (no suffix,
`${tag}` kept): {`kws_plot`: the plot's own params (merged into its config by `read_plot`), `set`: `ax.set` params
(labels, limits, title), `edit`: a `.py` (from the repo root) with `edit(fig, axs)` (e.g. moving texts:
`get_texts`)}}. Visual only: data changes belong in the step. An edit's raw plot (its `plot.py`, config and data) is
pinned at its first use (`<edits>_pins.yaml`, machine-written): a later change of the raw plot is a warning
("re-check the edit"; `validate=True`: an error); to accept it, delete the plot's line there.
"""

import hashlib
import importlib.util
import io
import logging
import os
import re
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from roux.viz.image import plot_image
from roux.viz.io import read_plot

from roux.workflow.figs_layout import MIN_GAP, get_boxes, get_title_defaults

try:
    from contextlib import chdir
except ImportError:  ## python < 3.11

    @contextmanager
    def chdir(path):
        prev = os.getcwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(prev)


FONTSIZE = 10  ## pt: the panels' ids and titles, the plots' titles and labels (as the editor's)
logger = logging.getLogger(__name__)
LABEL_GAP = 0.05  ## in: between a panel's area and its id/title (as the editor's)
FIT_FLOOR = 0.4  ## the fit to a box: the axes' union at least this fraction of the box (else: a warning)
PANEL_TITLE_LINE = 1.3  ## the panels' ids and titles: this many text lines above the plots' titles (as the editor's)


@contextmanager
def set_quiet(verbose: bool = False):
    """Only the warnings and errors (logging >= WARNING), unless `verbose`: the prints (stdout), info logs and
    progress bars of the saved plots' `plot.py`s dropped."""
    if verbose:
        yield
        return
    import roux.global_imports  # noqa: F401 (its first import sets the root logger to INFO: done before the level below)

    root = logging.getLogger()
    level, tqdm = root.level, os.environ.get("TQDM_DISABLE")
    root.setLevel(logging.WARNING)
    os.environ["TQDM_DISABLE"] = "1"
    try:
        with redirect_stdout(io.StringIO()):
            yield
    finally:
        root.setLevel(level)
        if tqdm is None:
            os.environ.pop("TQDM_DISABLE", None)
        else:
            os.environ["TQDM_DISABLE"] = tqdm


def get_plot_kind(plot: str, root: str = ".") -> tuple:
    """The kind of a plot of `to_pub.cfg` ('saved': a roux saved plot, redrawn; 'image'; 'asset': an svg drawing,
    `roux.workflow.figs_assets`) and its path."""
    if Path(plot).suffix == ".svg":
        if not (Path(root) / plot).exists():
            raise FileNotFoundError(
                f"{plot}: the asset not found (`roux run-workflow --assets`)"
            )
        return "asset", str(Path(root) / plot)
    stem = (
        Path(root) / Path(plot).with_suffix("")
        if Path(plot).suffix in [".pdf", ".png"]
        else Path(root) / plot
    )
    if (stem / "plot.py").exists():
        return "saved", str(stem)
    if Path(f"{stem}.png").exists():
        return "image", f"{stem}.png"
    raise FileNotFoundError(f"{plot}: neither a saved plot (`plot.py`) nor a png")


def get_box_plot(box_id: str, panels_cfg: dict) -> tuple:
    """A box's panel and plot (of `panels_cfg`, the figure's panels of `to_pub.cfg`): `C2` -> ('C', the 2nd plot of
    C); `F` -> ('F', its plot, if it has one only). No plots: (panel, None); an invalid id: ValueError."""
    m = re.fullmatch(r"([A-Za-z]+?)(\d*)", box_id or "")
    if not m:
        raise ValueError(
            f"box id {box_id!r}: a panel and its plot's number (e.g. C2), or a panel (e.g. F)"
        )
    panel, i = m.group(1), m.group(2)
    plots = (panels_cfg.get(panel) or {}).get("plots") or []
    if not plots:
        return panel, None
    if not i:
        if len(plots) > 1:
            raise ValueError(
                f"box {box_id}: panel {panel} has {len(plots)} plots: number its boxes ({panel}1, ...)"
            )
        return panel, plots[0]
    if not 1 <= int(i) <= len(plots):
        raise ValueError(f"box {box_id}: panel {panel} has {len(plots)} plot(s)")
    return panel, plots[int(i) - 1]


def get_area_subfig(fig, rect: list, size: list):
    """The area (a subfigure) of a box (`rect`: x, y, width, height from the top-left, in the units of `size`, the
    page): the middle cell of a 3 x 3 grid of the page (its ratios: the margins and the area; a subfigure ignores a
    gridspec's left/right/top/bottom)."""
    x, y, w, h = rect
    W, H = size
    eps = 1e-9  ## a zero margin (ratios must be positive)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[max(x, eps), w, max(W - x - w, eps)],
        height_ratios=[max(y, eps), h, max(H - y - h, eps)],
        wspace=0,
        hspace=0,
    )
    return fig.add_subfigure(gs[1, 1])


def add_label(
    fig,
    x: float,
    y: float,
    size: list,
    text: str,
    ha: str = "left",
    fontsize: float = FONTSIZE,
    name: str | None = None,
):
    """A text above a point (x, y from the top-left of the page, in the units of `size`), `LABEL_GAP` above it;
    `name`: its name in the messages (`get_text_collisions`, e.g. `C (title)`)."""
    W, H = size
    t = fig.text(
        x / W, 1 - (y - LABEL_GAP) / H, text, ha=ha, va="bottom", fontsize=fontsize
    )
    t._figs_name = name
    return t


def get_plot_key(plot: str, tag: str | None = None) -> str:
    """A plot's key (in the figs edits): its path of `to_pub.cfg` without the suffix, the version as `${tag}`."""
    p = (
        plot[: -len(Path(plot).suffix)]
        if Path(plot).suffix in [".pdf", ".png"]
        else plot
    )
    return p.replace(f"/{tag}/", "/${tag}/") if tag else p


def read_figs_edits(path: str | None) -> dict:
    """The figure-level edits ({plot key: edit}; none: {})."""
    if not path or not Path(path).exists():
        return {}
    return {
        get_plot_key(k): v or {}
        for k, v in (yaml.safe_load(Path(path).read_text()) or {}).items()
    }


def get_pins_path(edits_path: str) -> Path:
    """The pins of the edits' raw plots: `<edits>_pins.yaml` next to the edits."""
    p = Path(edits_path)
    return p.with_name(f"{p.stem}_pins.yaml")


def get_fingerprint(plot_dir: str) -> str:
    """A saved plot's fingerprint: its `plot.py`, `config.yaml` and data files (sha256, 12 characters)."""
    h = hashlib.sha256()
    for f in sorted(Path(plot_dir).iterdir()):
        if f.name in ["plot.py", "config.yaml"] or f.stem == "data":
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def get_texts(fig, pattern: str) -> list:
    """The texts of a (sub)figure matching a regex (for the edits' `edit(fig, axs)`)."""
    from matplotlib.text import Text

    return [t for t in fig.findobj(Text) if re.search(pattern, t.get_text())]


def set_edit(subfig, ax, edit: dict, root: str = ".") -> None:
    """Apply an edit's `set` (on the plot's main ax) and `edit` (its `.py`: `edit(fig, axs)`)."""
    if edit.get("set"):
        ax.set(**edit["set"])
    if edit.get("edit"):
        path = Path(root) / edit["edit"]
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.edit(fig=subfig, axs=subfig.axes)


def plot_panel(
    subfigs: list,
    plots: list,
    root: str = ".",
    fontsize: float = FONTSIZE,
    edits: dict | None = None,
    pins: dict | None = None,
    tag: str | None = None,
    plots_cwd: str | None = None,
) -> tuple:
    """Draw a panel's plots into their areas: `read_plot` gets `ax` (one plot area) and `fig` (the subfigure: a plot
    of several axes builds them on it, e.g. `fig.subplot_mosaic`; the unused `ax` is then removed); then their
    figure-level edits (`edits`; their raw plots checked against `pins`, new ones added). Returns the errors (a plot
    not drawn into its area, an edit failed) and the warnings (an edited raw plot changed since its pin)."""
    errors, warnings = [], []
    edits = edits or {}
    for subfig, plot in zip(subfigs, plots):
        subfig.clear()
        ax = subfig.subplots()
        key = get_plot_key(plot, tag)
        edit = edits.get(key) or {}
        try:
            kind, p = get_plot_kind(plot, root)
            if kind == "asset":
                if edit:
                    raise ValueError(
                        "an asset: edit its source (the assets pdf), not here"
                    )
                plot_asset(ax, p)
                continue
            if kind == "image":
                if edit.get("kws_plot") or edit.get("set"):
                    raise ValueError("an image: only an `edit` (.py) applies")
                plot_image(p, ax=ax)
                ax_ = ax
            else:
                nfigs = len(plt.get_fignums())
                ## from `plots_cwd` (relative to the root; None: the root), e.g. one level below the root, as the
                ## step notebooks run (their phase folder): the paths in a plot's config (e.g. `../data/...`) resolve
                ## as when it was saved
                p = str(Path(p).resolve())
                with chdir(Path(root, plots_cwd or ".")):
                    ax_ = read_plot(p, ax=ax, fig=subfig, kws_plot=edit.get("kws_plot"))
                if ax_ is not ax:
                    if ax_.figure is not subfig:
                        for n in plt.get_fignums()[nfigs:]:
                            plt.close(n)
                        raise ValueError(
                            "its plot.py draws neither into the given ax nor fig"
                        )
                    if not ax.has_data():
                        ax.remove()
                set_texts(subfig, fontsize)
        except Exception as e:  # noqa: BLE001 (collected: all the plots not drawn are reported)
            errors.append(f"{plot}: {type(e).__name__}: {e}")
            subfig.clear()  ## its area left blank (nothing half-drawn)
            continue
        if not edit:
            continue
        if pins is not None:
            fp = get_fingerprint(p) if kind == "saved" else get_fingerprint_file(p)
            if key not in pins:
                pins[key] = fp
            elif str(pins[key]) != fp:
                warnings.append(
                    f"{key}: the raw plot changed since its edit was made (pin {pins[key]}, now {fp}): re-check the "
                    "edit, then delete its pin to accept"
                )
        try:
            set_edit(subfig, ax_, edit, root)
        except Exception as e:  # noqa: BLE001 (collected: reported with the plots not drawn)
            errors.append(f"{plot}: its edit failed: {type(e).__name__}: {e}")
    return errors, warnings


def get_fingerprint_file(path: str) -> str:
    """An image plot's fingerprint (sha256 of the file, 12 characters)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def check_figs_edits(edits: dict, figs: dict, tag: str | None = None) -> list:
    """The edits whose plot is in no panel of the `figs` of `to_pub.cfg` (stale or mistyped keys)."""

    def get_plots(v):
        if isinstance(v, dict) and "plots" in v:
            return v["plots"] or []
        return (
            [p for x in (v or {}).values() for p in get_plots(x)]
            if isinstance(v, dict)
            else []
        )

    keys = {get_plot_key(p, tag) for p in get_plots(figs)}
    return sorted(set(edits) - keys)


def to_figure(
    fig_id: str,
    layout: dict,
    figs: dict,
    output_dir: str,
    root: str = ".",
    validate: bool = False,
    fontsize: float = FONTSIZE,
    edits_path: str | None = None,
    tag: str | None = None,
    fit: bool = True,
    min_gap: float = MIN_GAP,
    verbose: bool = False,
    plots_cwd: str | None = None,
    failed: list | None = None,
):
    """Compose a figure (its layout from the figs layout config, its panels' plots from the `figs` of `to_pub.cfg`,
    their figure-level edits from `edits_path`) and save it as `fig<id>.png` and `.svg` (the svg: git-tracked, for the docs; no pdf) in `output_dir`; the
    texts (the panels' ids and titles, the plots' titles and labels) in `fontsize`, normal weight. The panels without
    plots in `to_pub.cfg` are skipped (a warning). The plots not drawn (e.g. a `plot.py` that ignores the given
    ax/fig) or whose edit failed: their areas left blank / unedited and listed (to fix later, rewire-only); an edited
    raw plot changed since its pin: a warning; with `validate=True` both: an error (nothing saved).

    The layout's boxes: the "desired" layout; with `fit` (default), each plot is fitted to its box (`fit_to_box`: the
    box, the outer limit of everything it draws; after its edits): the "adjusted" layout, printed per box; a box too
    small for its plot (the axes at the floor): as a plot not drawn. `fit=False` (`--force-layout`): the plots' own
    margins in their boxes. Boxes closer than `min_gap` (in): a warning only. Only the warnings and errors are shown
    (`set_quiet`), unless `verbose` (also the plots' own output and the adjusted layout)."""
    size = layout["size"]
    boxes = get_boxes(layout)
    for a, b, g in get_close_boxes(boxes, min_gap):
        logger.warning(
            f"figure {fig_id}: boxes {a} and {b} {g} in apart (min_gap {min_gap} in)"
        )
    fits = []
    panels_cfg = (
        figs.get(fig_id)
        or figs.get(int(fig_id) if str(fig_id).isdigit() else fig_id)
        or {}
    )
    ## the titles: the labels of to_pub.cfg (an empty one: no title)
    defaults = get_title_defaults({fig_id: panels_cfg}).get(str(fig_id), {})
    edits = read_figs_edits(edits_path)
    pins_path = get_pins_path(edits_path) if edits_path else None
    pins = (
        yaml.safe_load(pins_path.read_text()) or {}
        if pins_path and pins_path.exists()
        else {}
    )
    pins0 = dict(pins)
    errors, warnings, skipped = [], [], []
    not_drawn = []  ## the errors of the plots not drawn and the edits failed (not the boxes too small)
    drawn = {}  ## panel: [(plot, rect)]
    with set_quiet(verbose), plt.rc_context(get_rc(fontsize)):
        fig = plt.figure(figsize=size)
        for box in boxes:
            try:
                panel, plot = get_box_plot(box.get("id"), panels_cfg)
            except ValueError as e:
                errors.append(str(e))
                not_drawn.append(str(e))
                continue
            if plot is None:
                skipped.append(box.get("id"))
                continue
            drawn.setdefault(panel, []).append((plot, box["rect"]))
            box_title = defaults.get("titles", {}).get(box.get("id"))
            if box_title:
                x, y, w, _ = box["rect"]
                add_label(
                    fig,
                    x + w / 2,
                    y,
                    size,
                    box_title,
                    ha="center",
                    fontsize=fontsize,
                    name=f"{box.get('id')} (title)",
                )
            subfig = get_area_subfig(fig, box["rect"], size)
            subfig._figs_box = box.get(
                "id"
            )  ## its texts' name in the messages (`get_text_collisions`)
            e, w = plot_panel(
                [subfig],
                [plot],
                root,
                fontsize=fontsize,
                edits=edits,
                pins=pins,
                tag=tag,
                plots_cwd=plots_cwd,
            )
            errors += e
            not_drawn += e
            warnings += w
            if (
                fit and not e
            ):  ## the box: the outer limit of everything the plot draws (after its edits)
                f = fit_to_box(subfig)
                if f and any(hasattr(a, "_annot_side_bbox") for a in subfig.axes):
                    ## side labels placed by the plot for its axes' size (roux `annot_side`: wrapped to a column of
                    ## the axes' width; e.g. the volcanos): drawn again with the subfigure's margins at the fitted
                    ## axes, so that they are placed for the final size, then fitted again
                    u = get_axes_union(subfig)
                    subfig.subplots_adjust(left=u[0], bottom=u[1], right=u[2], top=u[3])
                    e, _ = plot_panel(
                        [subfig],
                        [plot],
                        root,
                        fontsize=fontsize,
                        edits=edits,
                        pins=pins,
                        tag=tag,
                        plots_cwd=plots_cwd,
                    )
                    errors += e
                    not_drawn += e
                    f = fit_to_box(subfig) if not e else {}
                if f:
                    x, y, w_, h_ = box["rect"]
                    over = max(
                        max(f["before"][0], f["before"][2]) * w_,
                        max(f["before"][1], f["before"][3]) * h_,
                    )
                    fits.append(
                        f"  {box['id']}: overflow {over:.2f} in before, axes scaled "
                        f"{f['scale'][0]:.0%} x {f['scale'][1]:.0%}"
                        + (" (floor)" if f["floor"] else "")
                    )
                    left = max(
                        max(f["after"][0], f["after"][2]) * w_,
                        max(f["after"][1], f["after"][3]) * h_,
                    )
                    if (
                        f["floor"] and left > 0.02
                    ):  ## more than a hairline (within the gap between boxes)
                        errors.append(
                            f"box {box['id']}: too small for its plot (the axes at the floor, {FIT_FLOOR:.0%} of the "
                            f"box): {left:.2f} in still outside"
                        )
        ## the panel's id (at the left) and title (centred over the total width of its boxes): one line above the
        ## plots' titles (no overlap)
        for panel, prs in drawn.items():
            x0 = min(r[0] for _, r in prs)
            x1 = max(r[0] + r[2] for _, r in prs)
            y = min(r[1] for _, r in prs) - fontsize / 72 * PANEL_TITLE_LINE
            add_label(fig, x0, y, size, panel, fontsize=fontsize, name=f"{panel} (id)")
            title = defaults.get("ptitles", {}).get(panel)
            if title:
                add_label(
                    fig,
                    (x0 + x1) / 2,
                    y,
                    size,
                    title,
                    ha="center",
                    fontsize=fontsize,
                    name=f"{panel} (title)",
                )
            missing = [
                p for p in panels_cfg[panel]["plots"] if p not in {p_ for p_, _ in prs}
            ]
            if missing:
                warnings.append(f"panel {panel}: plots without a box: {missing}")
    if skipped:
        logger.warning(f"figure {fig_id}: skipped (no plots in to_pub.cfg): {skipped}")
    if not drawn:
        ## a layout whose boxes match no plot of to_pub.cfg: an empty figure (S4, 2026-12-06), never written
        plt.close(fig)
        raise ValueError(
            f"figure {fig_id}: no plot drawn, the layout's boxes match none of to_pub.cfg's plots ({skipped}): "
            "drop its layout entry (the plot saved as is) or list its plots per box"
        )
    if fits and verbose:
        print(
            f"figure {fig_id}: fitted to their boxes (the adjusted layout):\n"
            + "\n".join(fits)
        )
    msg = "\n".join(
        [f"figure {fig_id}: plots not drawn, edits failed or boxes too small:"]
        * bool(errors)
        + errors
        + [f"figure {fig_id}: edited raw plots changed or plots without a box:"]
        * bool(warnings)
        + warnings
    )
    if failed is not None:
        failed += [f"figure {fig_id}: {s}" for s in not_drawn]
    if msg:
        if validate:
            plt.close(fig)
            raise ValueError(msg)
        logger.warning(msg)
    if pins_path and pins != pins0:  ## the new pins (machine-written)
        pins_path.write_text(
            "## the pins of the figure-level edits' raw plots (roux/workflow/figs.py; machine-written): delete a line to"
            " accept its raw plot's change\n"
            + yaml.safe_dump(dict(sorted(pins.items())))
        )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    paths = [f"{output_dir}/fig{fig_id}.{ext}" for ext in ["png", "svg"]]
    to_figure_files(fig, paths)
    for s in get_text_collisions(fig):  ## warnings only (also with `validate`)
        logger.warning(f"figure {fig_id}: texts overlap: {s}")
    return fig, paths


def get_text_collisions(fig, min_pt: float = 1.0) -> list:
    """The overlapping pairs of the figure's drawn texts (by more than `min_pt` in both directions), measured on a draw
    at the figure's dpi (not the state a save left). A text named by its box (its subfigure's `_figs_box`, e.g. `C2`)
    or its own `_figs_name` (the composer's, e.g. `C (title)`), and its start; the tick labels of one axis overlapping
    each other: one line per axis, as a box's identical texts (e.g. a column of '$\\approx$'). ["C2 'a' / C3 'b'",
    "C1: 28 y tick labels overlap each other ('ACC', ...)", "C1: 26 '$\\approx$' texts overlap each other"]."""
    from matplotlib.text import Text

    fig.canvas.draw()  ## the positions as saved (a save at another dpi, e.g. the svg's 72, leaves its own)
    r = fig.canvas.get_renderer()

    def owner(a):  ## the box of the (sub)figure an artist is in
        f = a.figure
        while f is not None and not hasattr(f, "_figs_box"):
            f = getattr(f, "_parent", None)
        return getattr(f, "_figs_box", "")

    hidden, ticks = (
        set(),
        {},
    )  ## the tick labels not drawn (axes off, out of the view); the drawn: their axis
    for ax in fig.get_axes():
        for xy, axis in [("x", ax.xaxis), ("y", ax.yaxis)]:
            on = ax.get_visible() and ax.axison and axis.get_visible()
            drawn = set(axis._update_ticks()) if on else set()
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for t in [tk.label1, tk.label2]:
                    if tk in drawn:
                        ticks[t] = (owner(ax), f"{xy} tick labels", id(axis))
                    else:
                        hidden.add(t)
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(Text)
        if t.get_visible()
        and t.get_text().strip()
        and t not in hidden
        and (t.axes is None or t.axes.get_visible())
    ]

    def short(t):
        s = " ".join(t.get_text().split())
        return repr(s[:30] + "..." * (len(s) > 30))

    def box(t):
        return getattr(t, "_figs_name", None) or owner(t)

    def name(t):
        return f"{box(t)} {short(t)}"

    def group(
        t,
    ):  ## a run's key: an axis's tick labels, a box's identical texts (e.g. a column of '$\approx$')
        return ticks.get(t) or (box(t), f"{short(t)} texts", None)

    d = min_pt * fig.dpi / 72
    out, crowded = [], {}  ## crowded: a group -> its texts overlapping each other
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1 :]:
            if (
                min(ba.x1, bb.x1) - max(ba.x0, bb.x0) <= d
                or min(ba.y1, bb.y1) - max(ba.y0, bb.y0) <= d
            ):
                continue
            if group(a) == group(b):
                crowded.setdefault(group(a), {}).update({a: None, b: None})
            else:
                out.append(f"{name(a)} / {name(b)}")
    for (b, kind, axis), ts in crowded.items():
        ls = [short(t) for t in ts]
        out.append(
            f"{b}: {len(ls)} {kind} overlap each other"
            + (f" ({', '.join(ls[:5])}" + ", ..." * (len(ls) > 5) + ")") * bool(axis)
        )
    return out


def to_single_figure(
    plot: str,
    paths: list,
    root: str = ".",
    dpi: int = 300,
    verbose: bool = False,
    plots_cwd: str | None = None,
) -> list:
    """A figure of one file and no layout (no composition; e.g. S2, the letter's R2A): its plot as is, into `paths`
    (`.png`, `.svg`): a saved plot redrawn alone (its own size, margins and fonts), an image placed, an asset (svg)
    copied (its png rendered). Only the warnings and errors shown, unless `verbose` (`set_quiet`)."""
    import shutil

    import pymupdf

    kind, p = get_plot_kind(plot, root)
    for out in paths:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    if kind == "asset":
        for out in paths:
            if Path(out).suffix == ".svg":
                if not Path(out).exists() or not Path(out).samefile(p):
                    shutil.copyfile(p, out)
            else:
                pymupdf.open(p)[0].get_pixmap(dpi=dpi, alpha=True).save(out)
        return paths
    if kind == "image":
        fig, ax = plt.subplots()
        plot_image(p, ax=ax)
    else:
        with (
            set_quiet(verbose),
            chdir(Path(root, plots_cwd or ".")),
        ):  ## as `plot_panel`: the config's paths resolve
            fig = read_plot(str(Path(p).resolve())).figure
    for out in paths:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return paths


## the assets (svg drawings, `roux.workflow.figs_assets`): drawn as rasters (the png), placed as vectors (the pdf, the svg)
def plot_asset(ax, path: str, dpi: int = 300):
    """Draw an asset (an svg) into its ax, as a raster (aspect kept, no axis); marked for its vector placement in the
    pdf and svg figures (`to_figure_files`)."""
    import numpy as np
    import pymupdf

    pix = pymupdf.open(path)[0].get_pixmap(dpi=dpi, alpha=True)
    im = ax.imshow(
        np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    )
    ax.set_axis_off()
    im._figs_asset = path
    return ax


def get_assets(fig) -> list:
    """The assets of a figure: [(their image, their path, their rect in pt from the top-left)] (after a draw)."""
    fig.canvas.draw()
    H, k = fig.bbox.height, 72 / fig.dpi  ## display px -> pt
    out = []
    for im in fig.findobj(lambda o: hasattr(o, "_figs_asset")):
        b = im.axes.get_window_extent()
        out.append(
            (im, im._figs_asset, [b.x0 * k, (H - b.y1) * k, b.x1 * k, (H - b.y0) * k])
        )
    return out


def to_figure_files(fig, paths: list, dpi: int = 300) -> list:
    """Save a figure (`.pdf`, `.png`, `.svg` paths): its assets as rasters in the png; in the pdf and the svg, their
    areas left empty, then the assets placed there as vectors (`set_pdf_assets`, `set_svg_assets`)."""
    assets = get_assets(fig)
    for p in paths:
        vector = Path(p).suffix in [".pdf", ".svg"]
        for im, _, _ in assets:
            im.set_visible(not vector)
        fig.savefig(p, dpi=dpi)
        if vector and assets:
            (set_pdf_assets if p.endswith(".pdf") else set_svg_assets)(
                p, [(a, r) for _, a, r in assets]
            )
    for im, _, _ in assets:
        im.set_visible(True)
    return paths


def set_pdf_assets(path: str, assets: list) -> str:
    """Place the assets (svgs) into a pdf figure as vectors: [(svg path, rect in pt from the top-left)]."""
    import os

    import pymupdf

    doc = pymupdf.open(path)
    for svg, rect in assets:
        src = pymupdf.open("pdf", pymupdf.open(svg).convert_to_pdf())
        doc[0].show_pdf_page(pymupdf.Rect(rect), src, 0)
    tmp = f"{path}.tmp"
    doc.save(tmp, garbage=3, deflate=True)
    doc.close()
    os.replace(tmp, path)
    return path


def set_svg_assets(path: str, assets: list) -> str:
    """Place the assets (svgs) into an svg figure (in pt, as matplotlib writes it) as vectors: each asset's content in a
    group translated and scaled to its rect (from its viewBox; aspect kept, centred), its ids prefixed (unique per
    asset). A group rather than a nested svg: rendered alike by browsers, Inkscape and MuPDF. [(svg path, rect in pt
    from the top-left)]."""
    src = Path(path).read_text()
    groups = []
    for i, (svg, (x0, y0, x1, y1)) in enumerate(assets):
        s = re.sub(r"<\?xml[^>]*\?>\s*", "", Path(svg).read_text())
        ids = set(re.findall(r'\bid="([^"]+)"', s))
        if ids:
            s = re.sub(
                r'(\bid="|#)('
                + "|".join(map(re.escape, sorted(ids, key=len, reverse=True)))
                + r')(?=["\)])',
                rf"\g<1>asset{i}_\g<2>",
                s,
            )
        root = re.search(r"<svg\b[^>]*>", s)
        vb = re.search(r'viewBox="([^"]+)"', root.group(0))
        if vb is None:
            raise ValueError(f"{svg}: no viewBox")
        vx, vy, vw, vh = map(float, vb.group(1).replace(",", " ").split())
        k = min((x1 - x0) / vw, (y1 - y0) / vh)  ## aspect kept, centred in the rect
        tx, ty = (
            x0 + ((x1 - x0) - vw * k) / 2 - vx * k,
            y0 + ((y1 - y0) - vh * k) / 2 - vy * k,
        )
        inner = s[root.end() : s.rstrip().rfind("</svg>")]
        ## the root's namespace declarations (e.g. Inkscape's xmlns:inkscape, xmlns:sodipodi), still used by the content
        xmlns = "".join(
            f" {m}" for m in re.findall(r'\bxmlns:[\w.-]+="[^"]*"', root.group(0))
        )
        ## clipped to its viewBox (as a standalone svg is): e.g. the page's background, beyond the cropped canvas
        clip = f'<clipPath id="asset{i}_viewbox"><rect x="{vx}" y="{vy}" width="{vw}" height="{vh}"/></clipPath>'
        groups.append(
            f'<g id="asset{i}"{xmlns} transform="translate({tx:.4f} {ty:.4f}) scale({k:.6f})"><defs>{clip}</defs>'
            f'<g clip-path="url(#asset{i}_viewbox)">{inner}</g></g>'
        )
    i = src.rstrip().rfind("</svg>")
    out = src[:i] + "\n".join(groups) + "\n" + src[i:]
    Path(path).write_text(out)
    import xml.etree.ElementTree as ET

    try:
        ET.fromstring(out)
    except ET.ParseError as e:
        raise ValueError(f"{path}: not well-formed xml after placing the assets ({e})")
    return path


def get_axes_union(subfig) -> list:
    """The union of a subfigure's visible axes: [left, bottom, right, top], fractions of it (the axes' positions: in
    their subfigure's fractions, as `fit_to_box` sets them)."""
    ps = [a.get_position(original=True) for a in subfig.axes if a.get_visible()]
    return [
        min(p.x0 for p in ps),
        min(p.y0 for p in ps),
        max(p.x1 for p in ps),
        max(p.y1 for p in ps),
    ]


def fit_to_box(
    subfig, max_iter: int = 6, tol: float = 0.005, floor: float = FIT_FLOOR
) -> dict:
    """Fit a plot to its box (its subfigure): the box is the outer limit of everything the plot draws (tick labels,
    legends, titles, texts). All its axes are moved and scaled by one affine map (their arrangement kept) until the
    plot's tight bbox matches the box (shrunk if it overflows, grown if it leaves room), in a few rounds (the texts
    keep their size). The axes' union is kept at least `floor` of the box (else the overflow is left; the other side still fitted). Returns
    {'before': the overflow per side (left, bottom, right, top; fractions of the box, > 0: outside) before, 'after':
    the same after, 'scale': the axes' union's (width, height) after / before, 'floor': hit or not}."""
    axs = [a for a in subfig.axes if a.get_visible()]
    if not axs:
        return {}
    renderer = subfig.figure.canvas.get_renderer()
    to_box = subfig.transSubfigure.inverted()  ## display -> fractions of the box

    def get_overflow():
        (x0, y0), (x1, y1) = to_box.transform(
            subfig.get_tightbbox(renderer).get_points()
        )
        return [
            -x0,
            -y0,
            x1 - 1,
            y1 - 1,
        ]  ## left, bottom, right, top (> 0: outside the box)

    def get_union():
        ps = [a.get_position(original=True) for a in axs]
        return [
            min(p.x0 for p in ps),
            min(p.y0 for p in ps),
            max(p.x1 for p in ps),
            max(p.y1 for p in ps),
        ]

    before = get_overflow()
    u0, hit = get_union(), False
    for _ in range(max_iter):
        o = get_overflow()
        if max(abs(v) for v in o) <= tol:
            break
        u = get_union()
        ## the union, moved in/out by the overflow; the axes themselves within the box (only decorations outside it;
        ## also: an aspect-locked axes, e.g. an image, can't fill it: no runaway growth)
        n = [
            max(u[0] + o[0], 0),
            max(u[1] + o[1], 0),
            min(u[2] - o[2], 1),
            min(u[3] - o[3], 1),
        ]
        for k in [
            0,
            1,
        ]:  ## the floor: at least `floor` of the box, centred on the target
            if n[k + 2] - n[k] < floor:
                c = (n[k] + n[k + 2]) / 2
                n[k], n[k + 2], hit = c - floor / 2, c + floor / 2, True
        if max(abs(a - b) for a, b in zip(n, u)) <= tol / 10:
            break  ## nothing moves (e.g. a side at the floor, the other fitted): the overflow left
        sx, sy = (n[2] - n[0]) / (u[2] - u[0]), (n[3] - n[1]) / (u[3] - u[1])
        for a in axs:
            p = a.get_position(original=True)
            a.set_position(
                [
                    n[0] + (p.x0 - u[0]) * sx,
                    n[1] + (p.y0 - u[1]) * sy,
                    p.width * sx,
                    p.height * sy,
                ],
                which="both",
            )
    u1 = get_union()
    return {
        "before": before,
        "after": get_overflow(),
        "scale": ((u1[2] - u1[0]) / (u0[2] - u0[0]), (u1[3] - u1[1]) / (u0[3] - u0[1])),
        "floor": hit,
    }


def get_close_boxes(boxes: list, min_gap: float) -> list:
    """The pairs of boxes closer than `min_gap` (along both axes; overlaps included): [(id, id, gap)]."""
    out = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            (ax, ay, aw, ah), (bx, by, bw, bh) = a["rect"], b["rect"]
            gx = max(bx - (ax + aw), ax - (bx + bw))  ## > 0: apart horizontally
            gy = max(by - (ay + ah), ay - (by + bh))
            if gx < min_gap - 1e-6 and gy < min_gap - 1e-6:  ## (rounding)
                out.append((a.get("id"), b.get("id"), round(max(gx, gy), 2)))
    return out


def set_texts(fig, fontsize: float = FONTSIZE) -> None:
    """All the texts of a (sub)figure (titles, axis and tick labels, legends, annotations) in `fontsize`, normal
    weight (a plot's `plot.py` may set its own sizes, e.g. by importing `roux.global_imports`)."""
    from matplotlib.text import Text

    for t in fig.findobj(Text):
        t.set_fontsize(fontsize)
        t.set_fontweight("normal")


def get_rc(fontsize: float = FONTSIZE) -> dict:
    """The matplotlib params of the figures: one text size, normal weight (the plots' explicit sizes kept)."""
    return {
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize,
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "figure.titlesize": fontsize,
        "figure.titleweight": "normal",
        "figure.labelsize": fontsize,
        "figure.labelweight": "normal",
        "font.weight": "normal",
    }


## the figures
def get_single_figs(figs: dict) -> dict:
    """The figures of the `figs` of the figs_path with one file (one plot in all): {id: (its panel or '', the plot)}."""
    out = {}
    for k, v in figs.items():
        if not isinstance(v, dict):
            continue
        plots = [("", p) for p in v.get("plots") or []] + [
            (pk, p)
            for pk, pv in v.items()
            if isinstance(pv, dict)
            for p in pv.get("plots") or []
        ]
        if len(plots) == 1:
            out[str(k)] = plots[0]
    return out


def compose_figs(
    cfg: dict,
    figs: list,
    tag: str,
    validate: bool = False,
    force_layout: bool = False,
    verbose: bool = False,
    failed: list | None = None,
) -> list:
    """The figures (`figs`, ids; empty: all those of the figs layout config) composed from their panels' plots
    (`to_figure`): the layouts from `figs_layout_path`, the panels' plots from the `figs` of `figs_path` (of
    the version `tag`), into `figs_output_path` (`fig<n>.{png,svg}`; the latest only). Each plot fitted to its box
    (the "adjusted" layout; `force_layout`: the "desired" one as is, the plots' own margins). First: the review copies
    of their panels as their sources (`check_review`). Only the warnings and errors shown, unless `verbose` (also the
    plots' own output, the assets written and the adjusted layout). The figures of one file and no layout entry
    (`get_single_figs`; e.g. S2): the plot as is, not composed (the letter's, R<n>: into `figs_revision_output_path`,
    if set).
    Returns the paths. The plots redrawn from `plots_cwd` of `cfg` (relative to the root; None: the root). The review
    copies: checked first by `roux run-workflow --figs` (`check_review`). `failed`: a list that gets the errors of
    the plots not drawn and the edits failed (the figures saved with those areas blank or unedited)."""
    import sys

    from roux.workflow.phases import ROOT, status

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(
        0, str(ROOT)
    )  ## the composition and the saved plot scripts import the repository's packages
    from roux.workflow.figs_layout import read_figs_layout
    from roux.workflow.pub import is_asset, read_pub_cfg

    layout_path = ROOT / cfg.get("figs_layout_path", "to_docs/figs_layout.yaml")
    layout_cfg = read_figs_layout(layout_path)
    layouts = layout_cfg["figs"]
    ## the assets (svg drawings, the pages of `figs_assets_source`): (re)extracted if the pdf is newer than them
    from roux.workflow.figs_assets import to_assets

    assets_src = ROOT / cfg.get("figs_assets_source", "to_docs/assets.pdf")
    assets_dir = ROOT / cfg.get("figs_assets_path", "to_docs/assets")
    for p in to_assets(assets_src, assets_dir):
        if verbose:
            print(f"asset: {Path(p).relative_to(ROOT)}")
    kws = read_pub_cfg(ROOT / cfg.get("figs_path", "to_pub.cfg"), tag=tag)
    ## the saved plots that can't be redrawn here (e.g. made with a package not in the environment) as assets: their pdfs (if newer) -> svgs
    from roux.workflow.figs_assets import to_plot_assets

    for p in to_plot_assets(kws.get("plot_assets"), assets_dir, root=str(ROOT)):
        if verbose:
            print(f"asset: {Path(p).relative_to(ROOT)}")

    ## the assets used by no panel of the figs_path (a note, not an error; owner 2026-12-06)
    def get_plots(d):
        if isinstance(d, dict):
            return [
                p for k, v in d.items() for p in (v if k == "plots" else get_plots(v))
            ]
        return []

    used = {Path(p).name for p in get_plots(kws["figs"]) if is_asset(p)}
    unused = sorted(p.name for p in assets_dir.glob("*.svg") if p.name not in used)
    if unused:
        status(
            f"note: {len(unused)} asset(s) used by no panel of {cfg.get('figs_path', 'to_pub.cfg')}: {unused}",
            end="\n",
        )
    ## the figures of one file and no layout entry (e.g. S2; the letter's R<n>): no composition, the plot as is
    singles = {
        k: v for k, v in get_single_figs(kws["figs"]).items() if k not in layouts
    }
    unknown = [f for f in figs if f not in layouts and f not in singles]
    if unknown:
        sys.exit(
            f"error: figure(s) {unknown} neither in {layout_path.relative_to(ROOT)} nor of one file. Figures: "
            f"{list(layouts) + list(singles)}"
        )
    ## the figure-level edits of the raw plots (an overlay; `read_figs_edits`)
    edits_path = ROOT / cfg.get("figs_edits_path", "to_docs/figs_edits.yaml")
    stale = check_figs_edits(read_figs_edits(edits_path), kws["figs"], tag)
    if stale:
        msg = f"{edits_path.relative_to(ROOT)}: edits of plots in no panel of the figs_path: {stale}"
        if validate:
            sys.exit(f"error: {msg}")
        print(f"warning: {msg}")
    out = ROOT / cfg.get(
        "figs_output_path", "to_docs/figs"
    )  ## the latest only (no versioned folders)
    ## the letter's figures (R<n>): only if `figs_revision_output_path` is set; else ordinary figures
    rev = cfg.get("figs_revision_output_path")
    is_rev = lambda f: rev is not None and f.startswith("R")  # noqa: E731
    paths = []
    for f, (panel, plot) in singles.items():
        if figs and f not in figs:
            continue
        ## the letter's figures (R<n>): as their plot's review id (`R2A1`), into `figs_revision_output_path`
        if is_rev(f):
            stem = ROOT / rev / f"{f}{panel}1"
        else:
            stem = out / f"fig{f}"
        ps = to_single_figure(
            plot,
            [f"{stem}.png", f"{stem}.svg"],
            root=str(ROOT),
            verbose=verbose,
            plots_cwd=cfg.get("plots_cwd"),
        )
        paths += [Path(p).relative_to(ROOT) for p in ps]
    for f in [f for f in figs or list(layouts) if f in layouts]:
        fig, ps = to_figure(
            f,
            layouts[f],
            kws["figs"],
            ## the letter's (R<n>), composed: as fig<id> into `figs_revision_output_path`
            str(ROOT / rev if is_rev(f) else out),
            root=str(ROOT),
            validate=validate,
            edits_path=edits_path,
            tag=tag,
            fit=not force_layout,
            min_gap=layout_cfg.get("min_gap", MIN_GAP),
            verbose=verbose,
            plots_cwd=cfg.get("plots_cwd"),
            failed=failed,
        )
        plt.close(fig)
        paths += [Path(p).relative_to(ROOT) for p in ps]
    return paths
