"""
The review files of the figure panels of an analysis repository (`to_review`: per panel its plots, scripts, configs,
source data and stats, flat in `<review dir>/plots/`), their checks (`check_review`, `get_review_stale`), and the
params file's helpers of `roux run-workflow` (`read_pub_cfg`, `read_review_cfg`, `review`, `get_panels`).

The paper repository (`to_pub`) is made by the project, not by roux (moved out; see the git history).
"""

import logging
import re
from pathlib import Path

## the stats helpers: moved to roux.lib.dict (used by roux.viz.io.to_plot), importable from here too
from roux.lib.dict import _clean_stats_key, get_fig_stats, get_stats_dict  # noqa
from roux.workflow._worktree import _check_pub_worktree, _git
from roux.workflow.pms import read_cli_pm


def _get_scripts(x: dict, label: str) -> list:
    """
    The script names of a panel, one per plot.

    Parameters:
        x (dict): `{script: (optional), labels: (optional), plots: [...]}`; the names: `script`, a name
            (`<name>_<plot i>` if several plots) or a list (one per plot); without it, a plot's label (`labels`, one per
            plot, `_get_labels`) cleaned into a name (`roux.lib.str.label_to_name`); else the base name of its file.
        label (str): of the panel, for the messages.

    Returns:
        names (list): one per plot.
    """
    from roux.lib.str import label_to_name

    assert isinstance(x, dict) and isinstance(x.get("plots"), list), (
        f"{label}: expected {{labels/script: (optional), plots: [...]}}, got: {x}"
    )
    ps, s = x["plots"], x.get("script")
    if s is None:
        return [
            Path(p).with_suffix("").name if not t else label_to_name(t)
            for p, t in zip(ps, _get_labels(x, label))
        ]
    if isinstance(s, str):
        s = [s] if len(ps) == 1 else [f"{s}_{i}" for i in range(1, len(ps) + 1)]
    assert len(s) == len(ps), f"{label}: {len(s)} scripts for {len(ps)} plots"
    return s


def _get_labels(x: dict, label: str) -> list:
    """
    The text labels of a panel's plots (`labels`, one per plot, parallel to `plots`; optional: None per plot).

    Parameters:
        x (dict): `{labels: (optional), plots: [...]}`.
        label (str): of the panel, for the messages.

    Returns:
        labels (list): one per plot (None: no label).
    """
    ls = x.get("labels")
    if ls is None:
        return [None] * len(x["plots"])
    assert isinstance(ls, list) and len(ls) == len(x["plots"]), (
        f"{label}: `labels` a list, one per plot ({len(x['plots'])}), got: {ls}"
    )
    return [None if t is None else str(t) for t in ls]


def read_figs(
    figs: dict,
    tag: str = None,
    tag_pattern: str = None,
    input_path: str = ".",
    check: bool = True,
):
    """
    The plots of the figures, with their ids and the names of their scripts.

    Parameters:
        figs (dict): `{fig: {label, panel: {label, labels, script, plots}}}`, or `{fig: {label, labels, script, plots}}` for a figure without panels (its plots are numbered as panels); the labels (texts, e.g. the titles) optional. See `_get_scripts` for the script names (from `labels`, else `script`).
        tag (str): the version of the outputs: replaces the matches of `tag_pattern` in the plot paths.
        tag_pattern (str): regular expression of the version in the plot paths e.g. `(?<=outputs/)v\\d+(?=/)`; without it, the paths are kept.
        input_path (str): the root of the repository; the plot paths are relative to it.
        check (bool): raise if a plot or its directory (the saved plot inputs) is missing; else the column `exists` marks them.

    Returns:
        df (DataFrame): one row per plot, with the columns
            `fig` (`<fig><panel><plot>`, without the blank ids e.g. `1C`, `1D1`),
            `input path` (the plot path without suffix),
            `script label`, `fig i`, `panel i`, `plot i` (blank if single),
            `plot label` (e.g. `FIG1C plot1`),
            `fig title`, `panel title`, `plot title` (the `label` of the figure and of the panel, the plot's of
            `labels`; None if not set; a column only if a label is set),
            `exists`.

    Usage:
        figs:
            1:
                C:
                    script: counts_paired
                    plots:
                        - outputs/v1/a/dists_counts.pdf
            S2:
                script: counts_per_sample
                plots:
                    - outputs/v1/b/dists_samples
            2:
                label: Implications
                A:
                    label: Robustness
                    labels: [$\\mathit{UGT2A1}$ expression]  ## its script: ugt2a1_expression
                    plots:
                        - outputs/v1/c/expr.pdf
    """
    import pandas as pd

    rows = []
    for figi, panels in figs.items():
        if panels is None:
            continue
        figi = str(figi)
        assert isinstance(panels, dict), f"{figi}: expected a mapping, got: {panels}"
        fig_title = None if panels.get("label") is None else str(panels["label"])
        if "plots" in panels:
            ## a figure without panels: its plots are numbered as panels
            rows += [
                dict(
                    figi=figi,
                    paneli=str(j),
                    ploti="1",
                    plot=p,
                    script=s,
                    fig_title=fig_title,
                    panel_title=None,
                    plot_title=t,
                )
                for j, (p, s, t) in enumerate(
                    zip(
                        panels["plots"],
                        _get_scripts(panels, figi),
                        _get_labels(panels, figi),
                    ),
                    1,
                )
            ]
            continue
        for paneli, x in panels.items():
            if x is None or paneli == "label":
                continue
            scripts = _get_scripts(x, f"{figi}{paneli}")
            panel_title = None if x.get("label") is None else str(x["label"])
            rows += [
                dict(
                    figi=figi,
                    paneli=str(paneli),
                    ploti=str(j),
                    plot=p,
                    script=s,
                    fig_title=fig_title,
                    panel_title=panel_title,
                    plot_title=t,
                )
                for j, (p, s, t) in enumerate(
                    zip(x["plots"], scripts, _get_labels(x, f"{figi}{paneli}")), 1
                )
            ]

    ## unique script names (the files of the paper repository), before anything is read or written
    names = [r["script"] for r in rows]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise ValueError(
            f"script names not unique (set `labels` or `script` in `figs`): {dups}"
        )

    for r in rows:
        p = r["plot"]
        if tag is not None and tag_pattern is not None:
            p = re.sub(tag_pattern, tag, p)
        p = Path(input_path) / p
        label = f"{r['figi']}{r['paneli']}"
        r["exists"] = p.exists() and p.with_suffix("").exists()
        if not r["exists"]:
            msg = f"not found: {label} {p} (or its directory)"
            if check:
                raise ValueError(msg)
            logging.warning(msg)
        elif not p.with_suffix(".pdf").exists():
            logging.warning(f"pdf not found: {label} {p.with_suffix('.pdf')}")
        r["input path"] = p.with_suffix("").as_posix()

    df = pd.DataFrame(
        [
            {
                "fig": None,
                "input path": r["input path"],
                "script label": r["script"],
                "fig i": r["figi"],
                "panel i": r["paneli"],
                "plot i": r["ploti"],
                "fig title": r["fig_title"],
                "panel title": r["panel_title"],
                "plot title": r["plot_title"],
                "exists": r["exists"],
            }
            for r in rows
        ],
        columns=[
            "fig",
            "input path",
            "script label",
            "fig i",
            "panel i",
            "plot i",
            "fig title",
            "panel title",
            "plot title",
            "exists",
        ],
    )
    ## the labels' columns: only if a label is set (a `figs` without labels: the table as before)
    df = df.drop(
        columns=[
            c for c in ["fig title", "panel title", "plot title"] if df[c].isna().all()
        ]
    )
    if len(df) == 0:
        return df.assign(**{"plot label": []})
    ## ids: blank if single
    df["panel i"] = df.groupby("fig i")["panel i"].transform(
        lambda x: "" if len(x) == 1 else x
    )
    df["plot i"] = df.groupby(["fig i", "panel i"])["plot i"].transform(
        lambda x: "" if len(x) == 1 else x
    )
    ## a figure without panels: the panel numbers are the plot numbers
    df["plot i"] = df.apply(
        lambda x: (
            x["panel i"]
            if (x["panel i"].isdigit() and x["plot i"] == "")
            else x["plot i"]
        ),
        axis=1,
    )
    df["panel i"] = df.apply(
        lambda x: x["panel i"] if (x["panel i"] != x["plot i"]) else "", axis=1
    )
    df["plot label"] = df.apply(
        lambda x: (
            f"FIG{x['fig i']}{x['panel i']}"
            + ("" if x["plot i"] == "" else f" plot{x['plot i']}")
        ),
        axis=1,
    )
    ## the ids of the review files: as the labels e.g. `1C` (FIG1C), `1D1` (FIG1D plot1)
    df["fig"] = df["fig i"] + df["panel i"] + df["plot i"]
    dups = sorted(df.loc[df["fig"].duplicated(), "fig"].unique())
    if dups:
        raise ValueError(f"fig ids not unique: {dups}")
    return df


def _is_ana_by_ids(ana_to_sis: dict) -> bool:
    """Whether `ana_to_sis` is keyed by the main figures' ids (`{1: [...], 2: [...]}`), not by the analyses' names."""
    by_ids = [
        isinstance(k, int) or bool(re.fullmatch(r"\d+", str(k))) for k in ana_to_sis
    ]
    assert all(by_ids) or not any(by_ids), (
        f"`ana_to_sis`: keyed by the main figures' ids or by the analyses' names, not both: {list(ana_to_sis)}"
    )
    return bool(by_ids) and all(by_ids)


def _get_analyses(ana_to_sis: dict, fig_titles: dict | None = None) -> dict:
    """
    The analysis of each figure: the i-th analysis has the main figure i, its SI figures and its other figures.

    Parameters:
        ana_to_sis (dict): `{analysis name: [SI figure numbers, or other figure ids as strings, e.g. 'R2']}`, in the order of the main figures; or `{main figure id: [...]}` (`_is_ana_by_ids`): the analysis name, the main figure's label (`fig_titles`; none: `fig<id>`). A number `n` is the SI figure `S<n>`; a string is the figure id as is (e.g. of a response letter's figure).
        fig_titles (dict): `{fig i: its label}` (the `fig title` of `read_figs`), for `ana_to_sis` by ids.

    Returns:
        fig_to_ana (dict): `{fig i: analysis name}` e.g. `{'1': 'Analysis A', 'S1': 'Analysis A', 'R2': 'Analysis A'}`.
    """
    by_ids = _is_ana_by_ids(ana_to_sis)
    fig_to_ana = {}
    for i, (name, sis) in enumerate(ana_to_sis.items(), 1):
        main = str(name) if by_ids else str(i)
        if by_ids:
            name = (fig_titles or {}).get(main) or f"fig{main}"
        for k in [main] + [s if isinstance(s, str) else f"S{s}" for s in (sis or [])]:
            assert k not in fig_to_ana, f"figure {k} in two analyses"
            fig_to_ana[k] = name
    return fig_to_ana


def _pub_plan(df_figs, ana_to_sis: dict, review_path: str):
    """
    The files of the paper repository (and the review files), per plot.

    Parameters:
        df_figs (DataFrame): output of `read_figs`.
        ana_to_sis (dict): see `_get_analyses`.
        review_path (str): the review files in the source repository (e.g. `results/latest`).

    Returns:
        df (DataFrame): `df_figs` with `analysis name`, `analysis label` (its folder: with `ana_to_sis` by the main
            figures' ids, the name cleaned by `roux.lib.str.label_to_name`) and the output paths
            (`review path`: `<review_path>/plots/fig<id>`, the saved plot's directory; `script path`, `config path`,
            `data path`: relative to `pub_path`).
    """
    from roux.lib.sys import to_path

    from roux.lib.str import label_to_name

    fig_titles = (
        df_figs.dropna(subset=["fig title"])
        .drop_duplicates("fig i")
        .set_index("fig i")["fig title"]
        .to_dict()
        if "fig title" in df_figs
        else {}
    )
    fig_to_ana = _get_analyses(ana_to_sis, fig_titles)
    missing = sorted(set(df_figs["fig i"]) - set(fig_to_ana))
    assert not missing, f"figures without an analysis (`ana_to_sis`): {missing}"
    df = df_figs.copy()
    df["analysis name"] = df["fig i"].map(fig_to_ana)
    df["analysis label"] = (
        df["analysis name"].apply(label_to_name)
        if _is_ana_by_ids(ana_to_sis)
        else df["analysis name"].str.lower().apply(to_path)
    )
    df["review path"] = df["fig"].apply(lambda s: f"{review_path}/plots/fig{s}")
    for k, d, ext in [
        ("script", "scripts", "py"),
        ("config", "configs/analyses", "yaml"),
        ("data", "data/analyses", "pqt"),
    ]:
        df[f"{k} path"] = df.apply(
            lambda x: f"{d}/{x['analysis label']}/{x['script label']}.{ext}", axis=1
        )
    return df


def _clean_plot_script(text: str) -> str:
    """
    A plot script, cleaned: without the comments (`#` inside strings kept), the trailing spaces and the consecutive blank lines; a literal `plotp="..."` is replaced by `plotp=__file__`.
    """
    import io
    import tokenize

    tokens = [
        t
        for t in tokenize.generate_tokens(io.StringIO(text).readline)
        if t.type != tokenize.COMMENT
    ]
    text = tokenize.untokenize(tokens)
    text = "\n".join(s.rstrip() for s in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"plotp\s*=\s*[\"'].*?[\"']\s*,", "plotp=__file__,", text)


def _to_panel(
    input_path: str, review_dir: str, force: bool = False, force_stats: bool = False
):
    """
    The review files of a plot saved by `roux.viz.io.to_plot`: `data.pqt`, `config.yaml`, `plot.py` (cleaned) and `stats.yaml` (flat keys).

    The stats: the plot's own `stats.yaml` (saved by `to_plot`: its given stats and `ax.stats`), copied. The plot is
    replotted for its `ax.stats` (`get_fig_stats`; the saved stats win on the same keys) only if it has no
    `stats.yaml` or with `force_stats` (e.g. a plot saved before `to_plot` kept `ax.stats`, or its `plot.py` edited).

    Parameters:
        input_path (str): the plot path without suffix i.e. the directory of the saved plot inputs.
        review_dir (str): the output directory.
        force (bool): remake the files if `data.pqt` exists.
        force_stats (bool): remake only `stats.yaml` if `data.pqt` exists (the plot replotted; the other files kept).

    Returns:
        stats (dict): the stats, or the saved `stats.yaml` if not remade; None if the data is not tabular (skipped).
    """
    import matplotlib.pyplot as plt

    from roux.lib.dict import flatten_dict
    from roux.lib.io import read_dict, to_dict, to_table
    from roux.viz.io import get_plot_inputs, read_plot

    out = Path(review_dir)
    exists = (out / "data.pqt").exists()
    if exists and not (force or force_stats):
        return (
            read_dict(str(out / "stats.yaml")) if (out / "stats.yaml").exists() else {}
        )
    _, data, kws_plot = get_plot_inputs(input_path)
    if "path" in data:
        logging.warning(f"skipped, a column `path` in the data: {input_path}")
        return None
    saved_path = Path(f"{input_path}/stats.yaml")
    stats = (read_dict(str(saved_path)) or {}) if saved_path.exists() else {}
    if force_stats or not saved_path.exists():
        plt.close("all")
        ax = read_plot(f"{input_path}/plot.py")
        try:
            stats = {**flatten_dict(get_fig_stats(ax)), **flatten_dict(stats)}
        except (TypeError, ValueError, AssertionError) as e:
            logging.warning(f"ax.stats not saved ({e}): {input_path}")
        plt.close("all")
    out.mkdir(parents=True, exist_ok=True)
    if exists and not force:
        ## only the stats remade
        try:
            to_dict(stats, str(out / "stats.yaml"))
        except Exception as e:
            logging.warning(f"stats not saved ({e}): {input_path}")
            stats = {}
        return stats
    to_table(data, str(out / "data.pqt"))
    to_dict(kws_plot, str(out / "config.yaml"))
    try:
        to_dict(stats, str(out / "stats.yaml"))
    except Exception as e:
        logging.warning(f"stats not saved ({e}): {input_path}")
    (out / "plot.py").write_text(
        _clean_plot_script(Path(f"{input_path}/plot.py").read_text())
    )
    return stats


def _read_cfg(cfg_path: str) -> dict:
    """
    The params of `to_pub` from a params file: the paths (`*_path` and the sources of `copy`) are relative to its directory (the root of the repository) and are resolved here.
    """
    import os

    from roux.lib.io import read_dict

    root = Path(cfg_path).parent
    kws = read_dict(cfg_path)
    for k, v in kws.items():
        if k.endswith("_path") and isinstance(v, str):
            kws[k] = os.path.normpath(root / v)
    if isinstance(kws.get("copy"), dict):
        kws["copy"] = {os.path.normpath(root / s): d for s, d in kws["copy"].items()}
    return kws


def _get_review_copies(review_path: str) -> dict:
    """
    The review copies of the plots in `<review_path>/plots/`: `fig<id>/` (the saved plot) and `fig<id>.{pdf,png}`.

    Returns:
        copies (dict): `{id: [paths]}`.
    """
    out = {}
    for p in sorted((Path(review_path) / "plots").glob("fig*")):
        if p.is_dir() or p.suffix in [".pdf", ".png"]:
            out.setdefault(p.name.removeprefix("fig").split(".")[0], []).append(p)
    return out


def get_review_stale(
    review_path: str,
    figs: dict,
    tag: str = None,
    tag_pattern: str = None,
    input_path: str = ".",
) -> dict:
    """
    The review copies (`<review_path>/plots/`) of the plots changed since: a plot is unchanged if its stats are the same (`stats.yaml`), or, without stats, its png's pixels (a plot saved again, the same: not stale).

    A copy not made yet: not stale (the review makes it). The copies of plots no longer in `figs`: `not in figs`.

    Parameters:
        review_path (str): the directory of the review files e.g. `results/latest`.
        figs (dict): the plots of the figures, see `read_figs`.
        tag (str), tag_pattern (str): the version of the outputs, see `read_figs`.
        input_path (str): the root of the repository; the plot paths are relative to it.

    Returns:
        stale (dict): `{id: [what differs]}` (the ids of `plots.tsv` e.g. `1C1`).
    """
    import matplotlib.image as mpimg
    import numpy as np

    from roux.lib.io import read_dict

    def read_stats(p: Path) -> dict:
        return (read_dict(str(p)) or {}) if p.exists() else {}

    review = Path(review_path)
    df = read_figs(
        figs, tag=tag, tag_pattern=tag_pattern, input_path=input_path, check=False
    )
    out = {}
    for _, x in df.loc[df["exists"]].iterrows():
        src, dst = Path(x["input path"]), review / f"plots/fig{x['fig']}"
        stats = read_stats(src / "stats.yaml")
        if stats:
            if (dst / "stats.yaml").exists() and stats != read_stats(
                dst / "stats.yaml"
            ):
                out[x["fig"]] = ["stats"]
            continue
        png_src, png_dst = src.with_suffix(".png"), dst.with_suffix(".png")
        if png_src.exists() and png_dst.exists():
            a, b = mpimg.imread(png_src), mpimg.imread(png_dst)
            if a.shape != b.shape or not np.array_equal(a, b):
                out[x["fig"]] = ["png"]
    ## the copies of plots no longer in figs
    for i in _get_review_copies(review_path):
        if i not in set(df["fig"]):
            out.setdefault(i, ["not in figs"])
    return out


def to_review_archive(review_path: str, ids: list) -> Path:
    """
    The review copies of the plots `ids` (`plots/fig<id>/`, `plots/fig<id>.*`) moved into an archive, `<review_path>/.bak/plots_<ISO datetime, basic>.tar.gz` (then removed: the review remakes them).

    Parameters:
        review_path (str): the directory of the review files e.g. `results/latest`.
        ids (list): the ids of the plots (of `plots.tsv` e.g. `1C1`).

    Returns:
        path (Path): of the archive.
    """
    import shutil
    import tarfile
    from datetime import datetime

    review = Path(review_path)
    copies = _get_review_copies(review_path)
    paths = [p for i in ids for p in copies.get(i, [])]
    out = review / f".bak/plots_{datetime.now().strftime('%Y%m%dT%H%M%S')}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for p in paths:
            tar.add(p, arcname=str(p.relative_to(review)))
    for p in paths:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    return out


def check_review(
    review_path: str,
    figs: dict,
    ids: list = None,
    tag: str = None,
    tag_pattern: str = None,
    input_path: str = ".",
) -> None:
    """
    Raise if review copies differ from their sources (`get_review_stale`; the copies of plots no longer in `figs` not counted), e.g. before composing the figures from them.

    Parameters:
        review_path (str): the directory of the review files e.g. `results/latest`.
        figs (dict): the plots of the figures, see `read_figs`.
        ids (list): the figures to check (`fig i` e.g. `1`, `S2`); by default all.
        tag (str), tag_pattern (str): the version of the outputs, see `read_figs`.
        input_path (str): the root of the repository; the plot paths are relative to it.
    """
    ids = [str(s) for s in (ids or [])]
    stale = {
        k: v
        for k, v in get_review_stale(
            review_path, figs, tag=tag, tag_pattern=tag_pattern, input_path=input_path
        ).items()
        if v != ["not in figs"]
        and (not ids or re.match(r"[A-Z]?\d+", k).group() in ids)
    }
    if stale:
        raise ValueError(
            "review copies differing from their sources (remake them with `to_review`): "
            + ", ".join(f"{k} ({', '.join(v)})" for k, v in stale.items())
        )


def to_review(
    input_path=None,
    review_path=None,
    figs=None,
    tag=None,
    tag_pattern=None,
    ana_to_sis=None,
    cols_desc=None,
    excel=None,
    check=True,
    force=False,
    force_stats=False,
    review_stats=True,
    archive=False,
):
    """
    The review files of `to_pub`, in the analysis repository only (no git checks, no paper repository).

    In `<review_path>/plots/` (flat, as `roux.viz.io.to_plot` saves a plot): `fig<id>.pdf` (an error if the plot's
    pdf is missing) and `fig<id>.png` (if the plot has one; else a warning) next to `fig<id>/` (data, config, cleaned
    plot script and stats of each plot), `stats.yaml` (`<fig>:<key>`) and `stats_fmt.json` (`{{<fig>:<key>}}`: the
    formatted numbers; these two only with `review_stats`); in `review_path`, `plots.tsv` (the index of the plots)
    and the source data excel.

    Usage:
        From the root of the repository.

        ## the params file of `to_pub` (by default `to_pub.cfg`): `review_path` is the directory of its `output_path`
        to_review("to_pub.cfg")

        ## the other outputs (another tag), not all plots expected: the args override the params file
        to_review("to_pub.cfg", tag="test", review_path="results/test", check=False)

    Parameters:
        input_path (str): path to the repository; or to the params file (a file, by default `to_pub.cfg`): its params, overridden by the args that are given.
        review_path (str): the directory of the review files e.g. `results/latest`; by default, of the params file: the directory of its `output_path`.
        figs (dict): the plots of the figures, see `read_figs`.
        tag (str), tag_pattern (str): the version of the outputs, see `read_figs`.
        ana_to_sis (dict): `{analysis name: [SI figure numbers, or other figure ids as strings, e.g. 'R2']}`, in the order of the main figures, see `_get_analyses`.
        cols_desc (dict): `{column: description}` for the source data excel.
        excel (str): the source data excel (a sheet per plot), relative to `review_path`; by default `tables/source_data.xlsx`; written if missing (`force` remakes it).
        check (bool): raise if a plot is missing; else warn and skip it (`exists` in `plots.tsv`).
        force (bool): remake the outputs that exist.
        force_stats (bool): remake the stats (each plot replotted: `stats.yaml`, and `stats.yaml`/`stats_fmt.json` of the review), the other outputs that exist kept.
        review_stats (bool): write the review's `stats.yaml` and `stats_fmt.json` (the stats of all the plots, flat); else only those of each plot (`plots/fig<id>/stats.yaml`).
        archive (bool): the copies that differ from their sources, and those of plots no longer in `figs` (`get_review_stale`): warned about, archived (`to_review_archive`) and remade.

    Returns:
        pd.DataFrame: the plan (see `_pub_plan`) of the plots with data.
    """
    ## params file: its params, overridden by the args that are given
    if input_path is None or Path(input_path).is_file():
        import inspect

        cfg_path = input_path or "to_pub.cfg"
        kws = _read_cfg(cfg_path)
        kws.setdefault("input_path", Path(cfg_path).parent.as_posix())
        keys = set(inspect.signature(to_review).parameters) - {
            "check",
            "force",
            "force_stats",
            "review_stats",
            "archive",
        }
        kws = {k: v for k, v in kws.items() if k in keys or k == "output_path"}
        if review_path is None:
            review_path = Path(kws.pop("output_path")).with_suffix("").as_posix()
        kws.pop("output_path", None)
        args = dict(
            figs=figs,
            tag=tag,
            tag_pattern=tag_pattern,
            ana_to_sis=ana_to_sis,
            cols_desc=cols_desc,
            excel=excel,
        )
        kws.update({k: v for k, v in args.items() if v is not None})
        return to_review(
            review_path=review_path,
            check=check,
            force=force,
            force_stats=force_stats,
            review_stats=review_stats,
            archive=archive,
            **kws,
        )
    assert review_path is not None, "`review_path` is required"
    if excel is None:
        excel = "tables/source_data.xlsx"
    for k, v in dict(figs=figs, ana_to_sis=ana_to_sis).items():
        assert v is not None, f"`{k}` is required"

    ## the stale copies: archived, then remade (missing)
    if archive:
        stale = get_review_stale(
            review_path, figs, tag=tag, tag_pattern=tag_pattern, input_path=input_path
        )
        if stale:
            for k, v in stale.items():
                logging.warning(f"review copy stale: {k} ({', '.join(v)})")
            logging.warning(
                f"archived ({len(stale)}): {to_review_archive(review_path, list(stale))}"
            )

    df = _pub_plan(
        read_figs(
            figs,
            tag=tag,
            tag_pattern=tag_pattern,
            input_path=input_path,
            check=check,
        ),
        ana_to_sis=ana_to_sis,
        review_path=review_path,
    )

    ## the plots, the panels and their stats
    import shutil

    from roux.lib.io import to_table

    review = Path(review_path)
    (review / "plots").mkdir(parents=True, exist_ok=True)
    to_table(df, str(review / "plots.tsv"))
    ## the missing plots (`check=False`): warned by `read_figs`
    df = df.loc[df["exists"], :]
    stats = {}
    for _, x in df.iterrows():
        logging.info(f">>> {x['plot label']}")
        stats[x["fig"]] = _to_panel(
            x["input path"], x["review path"], force=force, force_stats=force_stats
        )
        ## the plot files: the pdf (primary: an error if missing), the png (secondary: a warning if missing)
        for ext in ["pdf", "png"]:
            src, dst = (
                Path(f"{x['input path']}.{ext}"),
                review / f"plots/fig{x['fig']}.{ext}",
            )
            if dst.exists() and not force:
                continue
            try:
                shutil.copy2(src, dst)
            except OSError as e:
                if ext == "pdf":
                    raise FileNotFoundError(
                        f"pdf not copied ({e}): {x['plot label']} {src}"
                    ) from e
                logging.warning(f"png not copied ({e}): {x['plot label']} {src}")

    ## stats: {fig: ax.stats} -> `<fig>:<key>`, and formatted
    if review_stats:
        from roux.lib.dict import flatten_dict
        from roux.lib.io import to_dict
        from roux.lib.str import format_number

        stats_flat = flatten_dict(
            {k: flatten_dict(v, sep=":") for k, v in stats.items() if v}, sep=":"
        )
        to_dict(stats_flat, str(review / "plots/stats.yaml"))
        to_dict(
            {
                "{{" + k + "}}": v if isinstance(v, str) else format_number(v)
                for k, v in stats_flat.items()
            },
            str(review / "plots/stats_fmt.json"),
        )

    ## the plots with data (not skipped)
    from roux.lib.io import read_table, to_excel

    df = df.loc[df["review path"].apply(lambda p: (Path(p) / "data.pqt").exists()), :]
    skipped = sorted(set(stats) - set(df["fig"]))
    if skipped:
        logging.warning(f"no data (skipped): {skipped}")
    dfs = {
        x["plot label"]: read_table(f"{x['review path']}/data.pqt", verbose=False)
        for _, x in df.iterrows()
    }

    ## source data excel: a sheet per plot; the column descriptions as comments
    if excel and (review / excel).exists() and not force:
        logging.info(f"exists (force to remake): {review / excel}")
    elif excel:
        cols = {c for d in dfs.values() for c in d.columns}
        comments = {c: s for c, s in (cols_desc or {}).items() if c in cols and s}
        (review / excel).parent.mkdir(parents=True, exist_ok=True)
        to_excel(
            {k: d.copy() for k, d in dfs.items()},
            str(review / excel),
            comments=comments or None,
            save_input=True,
        )
    return df


def read_pub_cfg(path: Path, **inputs) -> dict:
    """The params file of roux's `to_pub`/`to_review` (e.g. `to_pub.cfg`), its OmegaConf interpolations (e.g.
    `${tag}`) resolved with `inputs` (e.g. `tag=...`); a required value (`???`) not given: an error."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(OmegaConf.load(str(path)), inputs)
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def is_asset(plot: str) -> bool:
    """Whether a plot of the figs_path is an asset: an svg drawing made outside the workflow (`figs_assets_path`)."""
    return Path(str(plot)).suffix == ".svg"


def drop_assets(figs: dict) -> dict:
    """The `figs` of the figs_path without the assets (svg plots); the panels left without plots dropped."""
    out = {}
    for k, v in figs.items():
        if isinstance(v, dict) and "plots" in v:
            keep = [not is_asset(p) for p in v["plots"] or []]
            if any(keep):
                out[k] = {**v, "plots": [p for p, b in zip(v["plots"], keep) if b]}
                for key in ["script", "labels"]:  ## a script, a label per plot
                    if isinstance(v.get(key), list) and len(v[key]) == len(keep):
                        out[k][key] = [s for s, b in zip(v[key], keep) if b]
        elif isinstance(v, dict):
            v = drop_assets(v)
            if any(
                isinstance(x, dict) for x in v.values()
            ):  ## a figure with panels left (not only its label)
                out[k] = v
        elif v is not None:
            out[k] = v  ## e.g. a figure's `label`
    return out


## the review files (`to_review`: `results/<version>/plots/`) of `roux run-workflow` (`roux.workflow.phases`; the
## repository root: `phases.ROOT`, the current directory)
def read_review_cfg(cfg_path: Path, tag: str) -> tuple:
    """The params of the review (`cfg_path`, e.g. `to_pub.cfg`, of the version `tag`): the params, `figs` without the
    assets (the raw plots only), and the review path (the folder of `output_path`, e.g. `results/<tag>/`)."""
    from roux.workflow.phases import ROOT

    kws = read_pub_cfg(cfg_path, tag=tag)
    kws["figs"] = drop_assets(
        kws["figs"]
    )  ## the review: the raw plots (not the assets, drawings)
    return kws, ROOT / Path(kws["output_path"]).with_suffix("")


def review(cfg_path: Path, tag: str, check: bool = False) -> Path:
    """
    The review files of the panels (roux `to_review`, not `to_pub`), flat in `results/<tag>/plots/` (the folder of
    the params file's `output_path`, as the outputs in `processed/<tag>/`): the plots (`fig<id>.pdf`, `.png`) next to
    their data, configs, scripts and stats (`fig<id>/`), and `results/<tag>/plots.tsv`; no review-level stats files (`--stats` makes
    those of the manuscript). The copies that differ from their sources, and those of plots no longer in the params
    file (roux `get_review_stale`): warned about, archived (`results/<tag>/.bak/plots_<datetime>.tar.gz`) and remade.
    No source data excel (with the pub repo, `--pub`). The plots not made (yet) are listed in `plots.tsv` (`exists`) and
    warned about (`check=True`: an error).
    """
    import sys

    from roux.workflow.phases import ROOT

    kws, review_path = read_review_cfg(cfg_path, tag)
    sys.path.insert(
        0, str(ROOT)
    )  ## the saved plot scripts import the repository's packages
    to_review(
        input_path=str(ROOT),
        review_path=str(review_path),
        **{k: kws.get(k) for k in ["figs", "ana_to_sis", "cols_desc"]},
        excel=False,  ## the source data excel: with the pub repo (`--pub`)
        check=check,
        review_stats=False,
        archive=True,
        force=True,  ## the review files are copies of the current plots: overwritten, never stale
    )
    return review_path


def get_panels(version, cfg_path: str = "to_pub.cfg") -> dict:
    """{panel id: its plot paths} from to_pub.cfg's `figs` (a figure without panels: its own id)."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(cfg_path)
    cfg.tag = version
    figs = OmegaConf.to_container(cfg.figs, resolve=True)
    return {
        f"{fig}{p}": v["plots"]
        for fig, d in figs.items()
        for p, v in ({"": d} if "plots" in d else d).items()
        if isinstance(v, dict)  ## not a figure's `label`
    }
