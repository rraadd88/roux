"""The stats of the panels for the manuscript (`roux run-workflow --stats`): every stat of the plots of `to_pub.cfg`, in
one file (`to_docs/stats.yaml`), read by the manuscript (`docs/`: `{{<fig>:<key>}}`, filled by `docs/filters/stats.lua`
from the document's metadata `stats`).

The source: each plot's stats as saved by its step with the plot (`<plot>/stats.yaml`: `to_plot(stats=...)` and the
plot's `ax.stats`), collected as they are (no replot, no review files; an empty or missing one: a plot without
stats).

The file: `{stats: {<fig>: {<panel>: {<plot>: {<key>: ...}}}}}`, nested as the `figs` of `to_pub.cfg` (a figure
without panels: `{<fig>: {<plot>: ...}}`), the plot's number always (`1` for a panel's only plot); the values
formatted (`get_number_str`: roux `format_number`, as text). A placeholder `{{<id>:<key>}}`: `<id>` the plot's id in the review
(`results/<version>/plots.tsv`, e.g. `1C1`, `1B` = `1B1`, `S5`), `<key>` its nested keys joined by `:` (no whitespace).
"""

import re
from pathlib import Path

import numpy as np

## a placeholder in the text (not a Quarto shortcode, `{{< ... >}}`)
PLACEHOLDER = re.compile(r"\{\{([^{}<>\s]+)\}\}")


def is_p_key(key: str) -> bool:
    """Whether a stat's key is of a P or Q value: its last part (after `:` or `.`), any case: `P`, `Q`, `pval`,
    `p-val`, `padj`, `pvalue`, `p_value`, `fdr`, `P_*`, `*_P`."""
    k = str(key).split(":")[-1].split(".")[-1].lower()
    return (
        k in {"p", "q", "pval", "p-val", "padj", "pvalue", "p_value", "fdr"}
        or k.startswith("p_")
        or k.endswith("_p")
    )


def get_number_str(x, key: str = "") -> str:
    """A stat's value as text (owner 2026-12-04, conventional): roux `format_number` (2 decimals; integers as is),
    with at least the significant digits a value needs: a P or Q value (the key's last part, after `:` or `.`, any
    case: `P`, `Q`, `pval`, `p-val`, `padj`, `pvalue`, `p_value`, `fdr`, `P_*`, `*_P`) 1 (`0.04`, `2e-4`, `8e-27`; never 0); another non-integer below 0.1 in absolute value
    2 (`0.086`, not `0.09`)."""
    from roux.lib.str import format_number

    s = format_number(x)
    if not isinstance(x, float) or x == 0 or not np.isfinite(x):
        return s
    if is_p_key(key):
        if float(s) != 0:
            return s
        digits = 1
    elif abs(x) < 0.1:
        digits = 2
    else:
        return s
    s = (
        f"{x:.{digits - 1}e}" if abs(x) < 1e-3 else f"{x:.{digits}g}"
    )  ## below 1e-3: scientific, as format_number
    if "e" in s:  ## e.g. 2e-04 -> 2e-4, as format_number
        mantissa, exponent = s.split("e")
        s = f"{mantissa}e{int(exponent)}"
    return s


def get_stats_key(s) -> str:
    """A key of the stats, one word: roux `_clean_stats_key` (no counts, no `:`), the spaces as `_`."""
    from roux.lib.dict import _clean_stats_key

    return _clean_stats_key(s).replace(" ", "_")


def to_nested(flat: dict, sep: str = ":") -> dict:
    """Flat keys (`a:b`) -> a nested dict; a key that is both a value and a parent: an error."""
    out = {}
    for k, v in flat.items():
        keys = [get_stats_key(s) for s in str(k).split(sep)]
        d = out
        for s in keys[:-1]:
            d = d.setdefault(s, {})
            if not isinstance(d, dict):
                raise TypeError(f"a key both a value and a parent: {k}")
        if keys[-1] in d:
            raise ValueError(
                f"a key twice (after cleaning) or both a value and a parent: {k}"
            )
        d[keys[-1]] = v
    return out


def get_plots_stats(figs: dict, input_path: Path) -> dict:
    """The stats of the plots of `figs` (the `figs` of `to_pub.cfg`, resolved, without the assets; the plot paths
    relative to `input_path`), those that exist, as saved with each plot (`<plot>/stats.yaml`; none: no stats), nested
    by figure, panel and plot; the values formatted."""
    from roux.lib.dict import flatten_dict
    from roux.lib.io import read_dict
    from roux.workflow.pub import read_figs

    df = read_figs(figs, input_path=str(input_path), check=False)
    out = {}
    for _, x in df.loc[df["exists"]].iterrows():
        p = Path(x["input path"]) / "stats.yaml"
        flat = flatten_dict(read_dict(str(p)) or {}, sep=":") if p.exists() else {}
        flat = {
            k: v if isinstance(v, str) else get_number_str(v, k)
            for k, v in flat.items()
            if v is not None
        }
        d = out.setdefault(x["fig i"], {})
        if x["panel i"]:
            d = d.setdefault(x["panel i"], {})
        d[x["plot i"] or "1"] = to_nested(flat)
    return out


## a figure's id (`1`, `S2`), with its panel and plot (`1C1`); else the id of a stats-only source (a word)
FIG_ID = re.compile(r"(S?\d+)([A-Z]?)(\d*)")


def get_sources_stats(sources: dict, input_path: Path) -> dict:
    """The stats of the stats-only sources (the `stats` of `to_pub.cfg`: `<id>: <stats.yaml path>`, relative to
    `input_path`; stats without a plot, very exceptionally), nested by id, the values formatted as the plots'. A
    missing file or an id of a figure's form: an error."""
    from roux.lib.dict import flatten_dict
    from roux.lib.io import read_dict

    out = {}
    for k, p in (sources or {}).items():
        if FIG_ID.fullmatch(str(k)):
            raise ValueError(f"a stats source's id of a figure's form: {k}")
        p = Path(input_path) / p
        if not p.exists():
            raise FileNotFoundError(f"the stats source `{k}`: {p} (made by its step)")
        flat = flatten_dict(read_dict(str(p)) or {}, sep=":")
        out[str(k)] = to_nested(
            {
                kk: v if isinstance(v, str) else get_number_str(v, kk)
                for kk, v in flat.items()
                if v is not None
            }
        )
    return out


def get_value(stats: dict, placeholder: str):
    """The value of a placeholder's key (`<id>:<key>`) in the nested stats; None if missing. `<id>`: a figure's
    (`1C1`: figure, panel, plot; `1B` = `1B1`), else a stats-only source's (`data`: no plot level)."""
    id_, *keys = placeholder.split(":")
    m = FIG_ID.fullmatch(id_)
    if m is None:
        d, keys0 = stats.get(id_, {}), []
    else:
        fig, panel, plot = m.groups()
        d = stats.get(fig, {})
        d = d.get(panel, {}) if panel else d
        keys0 = [plot or "1"]
    for k in keys0 + keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return None if isinstance(d, dict) else d


def get_missing(stats: dict, docs_paths: list) -> list:
    """The placeholders of the manuscript (`docs_paths`, e.g. `docs/*.qmd`) without a stat (a check only: the text is
    not changed): `<file>:<line>: <placeholder>`."""
    missing = []
    for p in docs_paths:
        for i, line in enumerate(Path(p).read_text().splitlines(), 1):
            for k in PLACEHOLDER.findall(line):
                if get_value(stats, k) is None:
                    missing.append(f"{Path(p).name}:{i}: {{{{{k}}}}}")
    return missing


def to_docs_stats(
    figs: dict,
    input_path: Path,
    output_path: Path,
    docs_paths: list,
    sources: dict | None = None,
) -> list:
    """The stats of the plots (`get_plots_stats`) and of the stats-only `sources` (`get_sources_stats`) ->
    `output_path` (`{stats: ...}`, the manuscript's metadata). Returns the manuscript's placeholders missing from
    them (`get_missing`)."""
    import yaml

    stats = get_plots_stats(figs, input_path)
    stats.update(get_sources_stats(sources, input_path))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ## every scalar quoted: the formatted values stay text in the manuscript's metadata (else Quarto's YAML reads
    ## e.g. 3e-9 as a number and prints it as 3.0e-9)
    with open(output_path, "w") as f:
        yaml.safe_dump(
            {"stats": stats}, f, default_style="'", sort_keys=False, allow_unicode=True
        )
    return get_missing(stats, docs_paths)


def to_stats_from_data(plot_path: Path, func: str) -> dict:
    """A saved plot's stats from its saved data (`<plot>/data.pqt` or `.tsv`, `config.yaml`) by `func`
    (`<module>.<function>`, importable (e.g. from the repository root), e.g. `mypkg.stats.get_stats_counts`: `(data, kws_plot) -> dict`, the
    same the step gives to `to_plot(stats=...)`), added to `<plot>/stats.yaml` (rewire-only: no replot; flat keys; an
    existing key with another value: an error)."""
    import importlib

    import pandas as pd
    from roux.lib.dict import flatten_dict
    from roux.lib.io import read_dict, to_dict

    plot_path = Path(plot_path)
    mod, name = func.rsplit(".", 1)
    f = getattr(importlib.import_module(mod), name)
    p = plot_path / "data.pqt"
    data = (
        pd.read_parquet(p)
        if p.exists()
        else pd.read_csv(plot_path / "data.tsv", sep="\t")
    )
    stats = flatten_dict(f(data, read_dict(str(plot_path / "config.yaml"))))
    p = plot_path / "stats.yaml"
    prev = (read_dict(str(p)) or {}) if p.exists() else {}
    diff = sorted(k for k, v in prev.items() if k in stats and stats[k] != v)
    if diff:
        raise ValueError(f"{plot_path}: the stats differ from the saved ones: {diff}")
    stats = {**prev, **stats}
    to_dict(stats, str(p))
    return stats


def save_stats(
    plots: list,
    check_png: bool = True,
    replot: bool = False,
    from_data: str | None = None,
    cwd: str | None = None,
) -> dict:
    """
    Saved plots re-saved with their stats (roux `to_saved_stats`; replotted from `cwd`, as the step notebooks run,
    so a plot's `../data/...` paths resolve), e.g. a plot made outside the workflow; or their stats from their saved
    data by a function (`from_data`, `<module>.<function>`: `to_stats_from_data`; rewire-only).

    Usage:
        roux run-workflow --save-stats <plot path without suffix> ... [--no-png-check] [--replot]
        roux run-workflow --save-stats <plot path without suffix> ... --from-data <module>.<function>

    Returns:
        dict: {plot: its stats}.
    """
    out = {}
    if from_data:
        for p in plots:
            out[p] = to_stats_from_data(p, from_data)
            print(p, out[p])
        return out
    from roux.viz.io import to_saved_stats

    for p in plots:
        out[p] = to_saved_stats(p, check_png=check_png, replot=replot, cwd=cwd)
        print(p, out[p])
    return out


## the stats
def compose_stats(cfg: dict, tag: str) -> list:
    """The stats of the panels for the manuscript (`to_docs_stats`), of the version `tag` (the git tag's): the
    stats saved with each plot of the `figs` of `figs_path`, as they are (no replot, no review files), and those of
    its stats-only sources (its `stats`), into `stats_path` (one file; the latest only). Returns the placeholders of
    `stats_docs` without a stat."""
    from roux.workflow.phases import ROOT
    from roux.workflow.pub import drop_assets, read_pub_cfg

    import sys

    for k in ["stats_path", "stats_docs"]:
        if not cfg.get(k):
            sys.exit(f"error: --stats needs `{k}` in workflow.yaml")
    kws = read_pub_cfg(ROOT / cfg.get("figs_path", "to_pub.cfg"), tag=tag)
    return to_docs_stats(
        figs=drop_assets(kws["figs"]),
        input_path=ROOT,
        output_path=ROOT / cfg["stats_path"],
        docs_paths=sorted(ROOT.glob(cfg["stats_docs"])),
        sources=kws.get("stats"),
    )


def print_stats_missing(missing: list, tag: str) -> None:
    """The placeholders of the manuscript without a stat (to be saved upstream, with their plots): listed, or none."""
    print(
        f"stats ({tag}): {len(missing)} placeholder(s) missing"
        + "".join(f"\n  - {k}" for k in missing)
    )
