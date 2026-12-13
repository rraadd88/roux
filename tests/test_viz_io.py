"""`roux.viz.io.to_plot`: the stats saved with a plot."""

import matplotlib

matplotlib.use("Agg")


def _plot(tmp_path, stats, ax_stats=None, pass_ax=False):
    import matplotlib.pyplot as plt
    import pandas as pd

    from roux.lib.io import read_dict
    from roux.viz.io import to_plot

    plt.close("all")
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    if ax_stats is not None:
        ax.stats = ax_stats
    plotp = str(tmp_path / "plots/a.png")
    to_plot(
        ax if pass_ax else plotp,
        **({"prefix": str(tmp_path / "plots") + "/"} if pass_ax else {}),
        data=pd.DataFrame({"x": [1, 2]}),
        stats=stats,
        fmts=["png"],
        logp=str(tmp_path / "missing.log"),
    )
    plt.close("all")
    p = next((tmp_path / "plots").rglob("stats.yaml"), None)
    return None if p is None else read_dict(str(p))


def test_to_plot_stats_merged(tmp_path):
    """The given stats + the plot's ax.stats (the given ones win), flat keys."""
    assert _plot(
        tmp_path, {"n": 2, "a": {"P": 0.1}}, ax_stats={"a": {"P": 0.5, "r": 0.3}}
    ) == {"a:P": 0.1, "a:r": 0.3, "n": 2}


def test_to_plot_stats_ax_given(tmp_path):
    """The axes given as the plot path: its ax.stats no longer replace the given stats."""
    assert _plot(tmp_path, {"n": 2}, ax_stats={"r": 0.3}, pass_ax=True) == {
        "n": 2,
        "r": 0.3,
    }


def test_to_plot_stats_table(tmp_path):
    """A table of tests as the stats: a row per comparison."""
    import pandas as pd

    stats = pd.DataFrame({"y": ["a\n(10)", "b"], "P": [0.1, 0.2]})
    assert _plot(tmp_path, stats) == {"a:P": 0.1, "b:P": 0.2}


def test_to_plot_stats_none(tmp_path):
    """None: no stats.yaml."""
    assert _plot(tmp_path, None, ax_stats={"r": 0.3}) is None


def _saved_plot(tmp_path):
    """A plot as saved by `to_plot`: `<plot>.png` next to `<plot>/{data.pqt,config.yaml,plot.py}`."""
    import matplotlib.pyplot as plt

    from roux.viz.io import read_plot
    from tests.test_workflow_pub import _save_plot

    plot_path = tmp_path / "a.png"
    _save_plot(plot_path)
    ax = read_plot(str(plot_path.with_suffix("") / "plot.py"))
    ax.figure.savefig(plot_path, dpi=500, bbox_inches="tight")
    plt.close("all")
    return plot_path.with_suffix("")


def test_check_same_png(tmp_path):
    import matplotlib.pyplot as plt

    from roux.viz.io import check_same_png, read_plot

    p = _saved_plot(tmp_path)
    ax = read_plot(str(p / "plot.py"))
    assert check_same_png(ax.figure, p.with_suffix(".png")) == ""
    ax.plot([1, 3], [9, 1], lw=10)
    assert check_same_png(ax.figure, p.with_suffix(".png")) != ""
    plt.close("all")


def test_to_saved_stats(tmp_path):
    import os

    import pytest

    from roux.lib.io import read_dict, to_dict
    from roux.viz.io import to_saved_stats

    p = _saved_plot(tmp_path)
    ## no previous stats: the replot checked against the png
    cwd = os.getcwd()
    assert to_saved_stats(p, cwd=str(tmp_path)) == {"n": 3}
    assert os.getcwd() == cwd
    assert read_dict(str(p / "stats.yaml")) == {"n": 3}
    ## the previous stats: those the replot doesn't make kept
    to_dict({"n": 3, "given": 1}, str(p / "stats.yaml"))
    assert to_saved_stats(p) == {"n": 3, "given": 1}
    ## a differing previous stat: an error, the file kept
    to_dict({"n": 5}, str(p / "stats.yaml"))
    with pytest.raises(ValueError, match="the stats differ"):
        to_saved_stats(p)
    assert read_dict(str(p / "stats.yaml")) == {"n": 5}
