"""The figs layout config (`to_docs/figs_layout.yaml`) and its editor: a standalone, offline html page (no server, no
external files; the template (`figs_editor_template` of workflow.yaml, kept in the repository)) to edit the layouts of the figures (the plots' areas; the
titles shown, read-only: the labels of to_pub.cfg), opened directly in the browser: select (click, Shift/Ctrl+click, a drag box), move (drag,
arrows), resize (handles), snap (grid, edges, Alt: off), align/distribute, edit texts (double-click), copy/paste,
undo/redo (the page's Help).

Usage (from the repo root): `roux run-workflow --figs-editor [--layout <config>] [--html <page>]` writes the editor
(default `to_docs/figs_layout.html`) initialised from the config (default `to_docs/figs_layout.yaml`). In the page,
Save (Ctrl+S) writes the config and the page itself (the browser's File System Access API: Chrome/Edge; the repo
folder is picked once); other browsers: Save downloads the config (to move to `to_docs/`). "Load config" opens a
config from any path; Save then writes back to that file (other browsers: downloads it). After editing the config by
hand, run the command again (or Load it).

The config (an OmegaConf file: `${...}` interpolations resolved on reading; the editor writes resolved values), in the
form of the `figs` of `to_pub.cfg` (its entries can be pasted, their plot paths and `script` ignored):

    units: in           # the units of the sizes and rects
    min_gap: 0.15       # the min gap between the boxes (closer: marked in the editor, a warning in the figures)
    size: [8, 10]       # the default size of the figures (default: 8 x 10)
    figs:
      1:                # a figure
        size: [8, 10]   # optional (default: the `size` above)
        A:              # a panel (its key in the `figs` of to_pub.cfg)
          plots:        # a box per plot, in the order of the panel's plots in to_pub.cfg
          - rect: [x, y, width, height]   # from the top-left of the page; optional (none: a square in a grid)

The titles: the labels of to_pub.cfg only (a panel's `label`, a plot's of the panel's `labels`; `get_title_defaults`;
an empty or null label: no title; a panel's `labels_hidden`, its plots' positions (1-based): their labels not drawn as
titles, kept for the pub repository), not in this config (a `title` here: an error, `get_layout`). The editor shows them,
read-only.

A box's id (in the editor, the composition's messages) is the review files' (`results/<version>/plots/fig<id>`): the
panel and the plot's number (e.g. `C2`), or the panel alone if it has one plot (e.g. `F`). The composition:
`roux.workflow.figs` (each plot fitted to its box, the outer limit of everything it draws).
"""

import argparse
import json
import math
import re
from pathlib import Path

LAYOUT_PATH = "to_docs/figs_layout.yaml"
MIN_GAP = 0.15  ## the default `min_gap` (in): boxes closer are marked here, a warning in the composition
SIZE = [8, 10]  ## the default size of a figure (in)
TITLE_ROOM = 0.35  ## in: above an auto-placed box, for its titles
HEADER = (
    "## the figs layout config (TODO P14; an OmegaConf file): written by the layout editor (`roux\n"
    "## run-workflow --figs-editor`, then Save in the page) or by hand (entries of the `figs` of to_pub.cfg can be pasted);\n"
    "## read by `roux run-workflow --figs`. rect: [x, y, width, height] from the top-left of the page, in `units`. Format:\n"
    "## roux/workflow/figs_layout.py.\n"
)


def r2(v: float) -> float:
    """Rounded to 0.01, ties up (as the editor's `Math.round(v * 100) / 100`; not python's `round`: half to even)."""
    return math.floor(v * 100 + 0.5) / 100


def get_auto_rects(
    n: int, size: list, gap: float = MIN_GAP, title_room: float = TITLE_ROOM
) -> list:
    """`n` squares filling a page (`size`) in a grid (row-major), `gap` apart, `title_room` above each."""
    if n < 1:
        return []
    W, H = size
    c = max(1, min(n, math.ceil(math.sqrt(n * W / H))))
    r = math.ceil(n / c)
    cw, ch = W / c, H / r
    s = max(0.2, min(cw - gap, ch - gap - title_room))
    return [
        [
            r2((i % c) * cw + (cw - s) / 2),
            r2((i // c) * ch + title_room + gap / 2),
            r2(s),
            r2(s),
        ]
        for i in range(n)
    ]


def get_layout(raw: dict) -> dict:
    """The figs layout config normalised: {units, min_gap, size, figs: {figure id (str): {size, panels: {panel:
    {plots: [{rect}]}}}}}; the plots' entries other than mappings (e.g. paths pasted from to_pub.cfg) and the other keys
    (e.g. `script`, a figure's `label`) ignored; the missing rects: squares in a grid (`get_auto_rects`). A `title` (of
    a panel or a plot): an error (the titles are the labels of to_pub.cfg)."""
    titles = []
    size0 = [float(v) for v in (raw.get("size") or SIZE)]
    cfg = {
        "units": raw.get("units") or "in",
        "min_gap": float(raw.get("min_gap", MIN_GAP)),
        "size": size0,
        "figs": {},
    }
    for fid, fig in (raw.get("figs") or {}).items():
        fig = fig or {}
        size = [float(v) for v in (fig.get("size") or size0)]
        panels = {}
        for pid, panel in fig.items():
            if pid == "size" or (panel is not None and not isinstance(panel, dict)):
                continue  ## not a panel (e.g. a figure's `label` pasted from to_pub.cfg)
            panel = panel or {}
            ps = panel.get("plots") or []
            titles += [f"{fid}{pid}"] * ("title" in panel) + [
                f"{fid}{pid}{k + 1 if len(ps) > 1 else ''}"
                for k, p in enumerate(ps)
                if isinstance(p, dict) and "title" in p
            ]
            plots = [
                {"rect": p.get("rect") if isinstance(p, dict) else None} for p in ps
            ]
            panels[str(pid)] = {"plots": plots}
        todo = [p for pl in panels.values() for p in pl["plots"] if not p["rect"]]
        for p, r in zip(todo, get_auto_rects(len(todo), size, cfg["min_gap"])):
            p["rect"] = r
        for pl in panels.values():
            for p in pl["plots"]:
                p["rect"] = [float(v) for v in p["rect"]]
        cfg["figs"][str(fid)] = {"size": size, "panels": panels}
    if titles:
        raise ValueError(
            f"titles in the figs layout config ({', '.join(titles)}): move them to to_pub.cfg (a panel's `label`, a "
            "plot's of the panel's `labels`)"
        )
    return check_figs_layout(cfg)


def get_boxes(fig: dict) -> list:
    """The boxes of a figure (normalised): [{id, panel, k (the plot's index), title, rect}]; the id: the panel and the
    plot's number (`C2`), or the panel alone if it has one plot (`F`)."""
    return [
        {
            "id": pid if len(pl["plots"]) == 1 else f"{pid}{k + 1}",
            "panel": pid,
            "k": k,
            **p,
        }
        for pid, pl in fig["panels"].items()
        for k, p in enumerate(pl["plots"])
    ]


def check_figs_layout(cfg: dict) -> dict:
    """Check a normalised figs layout config (raises ValueError on a problem) and return it."""
    if not isinstance(cfg.get("figs"), dict):
        raise TypeError("`figs` missing or not a mapping")
    if not cfg.get("min_gap", 0) >= 0:
        raise ValueError(f"min_gap {cfg.get('min_gap')!r}: a number >= 0")
    for fid, fig in cfg["figs"].items():
        w, h = fig["size"]
        if not (w > 0 and h > 0):
            raise ValueError(f"figure {fid}: size {fig['size']}")
        for b in get_boxes(fig):
            x, y, bw, bh = b["rect"]
            if (
                bw <= 0
                or bh <= 0
                or x < 0
                or y < 0
                or x + bw > w + 1e-6
                or y + bh > h + 1e-6
            ):
                raise ValueError(
                    f"figure {fid}, box {b['id']}: rect {b['rect']} outside the page {w}x{h}"
                )
    return cfg


def read_figs_layout(path: str = LAYOUT_PATH) -> dict:
    """Read the figs layout config (OmegaConf: interpolations resolved), normalised (`get_layout`)."""
    from omegaconf import OmegaConf

    return get_layout(OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True))


def to_yaml(cfg: dict) -> str:
    """The figs layout config (normalised) as its yaml: the boxes' keys and rects (no titles: the labels of
    to_pub.cfg); the defaults left out (a figure's size if the default); the sizes rounded to 0.01. As the editor's `toYaml` (the template, `figs_editor_template`)."""
    key = lambda k: k if re.fullmatch(r"[A-Za-z0-9_]+", k) else json.dumps(k)
    nums = lambda a: "[" + ", ".join(f"{r2(float(v)):g}" for v in a) + "]"
    s = (
        HEADER
        + f"units: {cfg['units']}\nmin_gap: {r2(cfg['min_gap']):g}\nsize: {nums(cfg['size'])}\nfigs:\n"
    )
    for fid, fig in cfg["figs"].items():
        s += f"  {key(fid)}:\n"
        if [r2(v) for v in fig["size"]] != [r2(v) for v in cfg["size"]]:
            s += f"    size: {nums(fig['size'])}\n"
        for pid, pl in fig["panels"].items():
            s += f"    {key(pid)}:\n"
            s += "      plots:" + ("\n" if pl["plots"] else " []\n")
            for p in pl["plots"]:
                s += f"      - rect: {nums(p['rect'])}\n"
    return s


def to_figs_layout(cfg: dict, path: str = LAYOUT_PATH) -> str:
    """Write the figs layout config (normalised; checked first)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(to_yaml(check_figs_layout(cfg)))
    return path


def get_editor_model(cfg: dict) -> dict:
    """The editor's model of the config: the boxes of a figure flat ({id, rect}, `panels`); back to the config: the
    editor's `toYaml`. The titles: apart (the labels of to_pub.cfg, `get_title_defaults`)."""
    return {
        **{k: cfg[k] for k in ["units", "min_gap", "size"]},
        "figs": {
            fid: {
                "size": fig["size"],
                "panels": [{k: b[k] for k in ["id", "rect"]} for b in get_boxes(fig)],
            }
            for fid, fig in cfg["figs"].items()
        },
    }


HTML_PATH = "to_docs/figs_layout.html"


def get_title_defaults(figs: dict | None) -> dict:
    """
    The titles of the boxes and the panels: the labels of the `figs` of to_pub.cfg (an empty label: no title; a
    panel's `labels_hidden`, its plots' positions (1-based, as the box ids `C1`, `C2`; `[1]` for a panel of one
    plot): their labels not drawn as titles, kept in to_pub.cfg for the pub repository).

    Parameters:
        figs (dict): the `figs` of to_pub.cfg (`{fig: {label, panel: {label, labels, labels_hidden, plots}}}`).

    Returns:
        defaults (dict): `{fig: {ptitles: {panel: its label}, titles: {box id: its plot's label}}}`; the box ids as
            `get_boxes`'s (`C2`; `F`: a panel of one plot).
    """
    out = {}
    for fid, fig in (figs or {}).items():
        if (
            not isinstance(fig, dict) or "plots" in fig
        ):  ## a figure without panels: no layout
            continue
        d = {"ptitles": {}, "titles": {}}
        for pid, panel in fig.items():
            if not isinstance(panel, dict):
                continue
            if panel.get("label") is not None:
                d["ptitles"][str(pid)] = str(panel["label"])
            plots = panel.get("plots") or []
            hidden = {int(k) for k in panel.get("labels_hidden") or []}
            for k, t in enumerate(panel.get("labels") or []):
                if t is not None and k < len(plots) and k + 1 not in hidden:
                    d["titles"][str(pid) if len(plots) == 1 else f"{pid}{k + 1}"] = str(
                        t
                    )
        out[str(fid)] = d
    return out


def to_layout_html(
    cfg: dict,
    template_path: str,
    layout_path: str = LAYOUT_PATH,
    html_path: str = HTML_PATH,
    figs: dict | None = None,
    plots_dir: str | None = None,
) -> str:
    """The editor's html (the template, `template_path`: `figs_editor_template` of workflow.yaml; its placeholders
    `__CFG__`, `__DEFAULTS__`, `__LAYOUT_PATH__`, `__HTML_PATH__`, `__HEADER__`, `__SIZE__`, `__MIN_GAP__`,
    `__TITLE_ROOM__`, `__PLOTS_DIR__`), initialised with the figs layout config (normalised; paths relative to the repo
    root), the default titles (the labels of `figs`, the `figs` of to_pub.cfg: `get_title_defaults`) and the folder of
    the review pngs shown as the boxes' previews (`plots_dir`, e.g. `results/<version>/plots`: relative to the html's
    folder, POSIX; None: '', no previews)."""
    import os

    plots_rel = (
        ""
        if plots_dir is None
        else Path(os.path.relpath(plots_dir, Path(html_path).parent)).as_posix()
    )
    return (
        Path(template_path)
        .read_text()
        .replace(
            "__DEFAULTS__",
            json.dumps(get_title_defaults(figs)).replace("<", "\\u003c"),
        )
        .replace("__CFG__", json.dumps(get_editor_model(cfg)).replace("<", "\\u003c"))
        .replace("__LAYOUT_PATH__", json.dumps(layout_path))
        .replace("__HTML_PATH__", json.dumps(html_path))
        .replace("__HEADER__", json.dumps(HEADER))
        .replace("__SIZE__", json.dumps(SIZE))
        .replace("__MIN_GAP__", json.dumps(MIN_GAP))
        .replace("__TITLE_ROOM__", json.dumps(TITLE_ROOM))
        .replace("__PLOTS_DIR__", plots_rel)
    )


def to_layout_html_file(
    template_path: str,
    layout_path: str = LAYOUT_PATH,
    html_path: str = HTML_PATH,
    figs: dict | None = None,
    plots_dir: str | None = None,
) -> str:
    """Write the editor (the template, `template_path`) from the figs layout config (the default titles: the labels
    of `figs`, of to_pub.cfg; the previews: the review pngs of `plots_dir`)."""
    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
    Path(html_path).write_text(
        to_layout_html(
            read_figs_layout(layout_path),
            template_path,
            layout_path,
            html_path,
            figs=figs,
            plots_dir=plots_dir,
        )
    )
    return html_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--layout", default=LAYOUT_PATH, help="the figs layout config")
    parser.add_argument("--html", default=HTML_PATH, help="the editor")
    parser.add_argument("--template", required=True, help="the editor's template")
    args = parser.parse_args()
    print(to_layout_html_file(args.template, args.layout, args.html))
