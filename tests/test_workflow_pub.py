"""The review (roux/workflow/pub.py: `read_figs`, `to_review`, `check_review`) on a toy repository."""

import os
from pathlib import Path

import pytest

FIGS = {
    1: {
        "C": {"script": "a", "plots": ["outputs/v1/c.pdf"]},
        "D": {
            "script": "b",
            "plots": ["outputs/v1/d1.pdf", "outputs/v1/d2.pdf"],
        },
    },
    2: {"A": {"plots": ["outputs/v1/q.pdf"]}},
    ## a figure without panels
    "S2": {
        "script": "s",
        "plots": ["outputs/v1/s1.pdf", "outputs/v1/s2.pdf"],
    },
}


def _touch_plots(root, tag="v2"):
    for name in ["c", "d1", "d2", "q", "s1", "s2"]:
        d = root / "outputs" / tag / name
        d.mkdir(parents=True)
        d.with_suffix(".pdf").write_text("")


def test_read_figs(tmp_path):
    from roux.workflow.pub import read_figs

    _touch_plots(tmp_path)
    df = read_figs(
        FIGS,
        tag="v2",
        tag_pattern=r"(?<=outputs/)v\d+(?=/)",
        input_path=str(tmp_path),
    )
    assert df["fig"].tolist() == ["1C", "1D1", "1D2", "2", "S21", "S22"]
    assert df["script label"].tolist() == ["a", "b_1", "b_2", "q", "s_1", "s_2"]
    assert df["plot label"].tolist() == [
        "FIG1C",
        "FIG1D plot1",
        "FIG1D plot2",
        "FIG2",
        "FIGS2 plot1",
        "FIGS2 plot2",
    ]
    ## the version: `tag`
    assert df["input path"].tolist()[0] == f"{tmp_path}/outputs/v2/c"
    assert df["exists"].all()


def test_read_figs_labels(tmp_path):
    """The labels (optional): the titles' columns, and the plots' script names from `labels`."""
    import copy

    from roux.workflow.pub import _pub_plan, drop_assets, get_panels, read_figs

    _touch_plots(tmp_path)
    kws = dict(
        tag="v2", tag_pattern=r"(?<=outputs/)v\d+(?=/)", input_path=str(tmp_path)
    )
    ## without labels: the table as before (no titles' columns)
    assert not {"fig title", "panel title", "plot title"} & set(
        read_figs(FIGS, **kws).columns
    )
    figs = copy.deepcopy(FIGS)
    figs[1]["label"] = "Pancancer survey"
    figs[1]["D"].update(
        label="Robustness", labels=[r"$\mathit{UGT2A1}$ expression", None]
    )
    figs["S2"]["labels"] = ["Samples $>$0.5", "Other"]
    figs[2]["A"]["labels"] = ["Quality $>$0.5"]  ## no `script`: the name from the label
    df = read_figs(figs, **kws).set_index("fig")
    ## the script names: `script` > the label (`label_to_name`) > the plot's base name
    assert df["script label"].tolist() == [
        "a",
        "b_1",
        "b_2",
        "quality_gt_0_5",
        "s_1",
        "s_2",
    ]
    assert (
        df.loc["1C", "fig title"] == "Pancancer survey"
        and df.loc["2", "fig title"] is None
    )
    assert (
        df.loc["1D1", "panel title"] == "Robustness"
        and df.loc["1C", "panel title"] is None
    )
    assert (
        df.loc["1D1", "plot title"] == r"$\mathit{UGT2A1}$ expression"
        and df.loc["1D2", "plot title"] is None
    )
    ## the analyses by the main figures' ids: the main figure's label (none: fig<id>), its folder the name cleaned
    plan = _pub_plan(df.reset_index(), {1: [2], 2: []}, "results/v2").set_index("fig")
    assert plan.loc["1C", "analysis name"] == "Pancancer survey"
    assert plan.loc["1C", "script path"] == "scripts/pancancer_survey/a.py"
    assert plan.loc["S21", "analysis name"] == "Pancancer survey"
    assert (
        plan.loc["2", "analysis name"] == "fig2"
        and plan.loc["2", "analysis label"] == "fig2"
    )
    with pytest.raises(AssertionError, match="not both"):
        _pub_plan(df.reset_index(), {1: [2], "B": []}, "results/v2")
    ## the labels kept by drop_assets (`labels` filtered as the plots), skipped by get_panels
    figs[1]["D"]["plots"][1] = "to_docs/assets/x.svg"
    out = drop_assets(figs)
    assert out[1]["label"] == "Pancancer survey"
    assert out[1]["D"]["labels"] == [r"$\mathit{UGT2A1}$ expression"]
    assert drop_assets({3: {"label": "x", "A": {"plots": ["a.svg"]}}}) == {}
    cfg = tmp_path / "to_pub.cfg"
    cfg.write_text(__import__("yaml").safe_dump({"figs": figs}))
    assert list(get_panels("v2", str(cfg))) == ["1C", "1D", "2A", "S2"]


def test_read_figs_checks(tmp_path):
    from roux.workflow.pub import read_figs

    ## missing plots
    with pytest.raises(ValueError, match="not found: 1C"):
        read_figs(FIGS, input_path=str(tmp_path))
    assert not read_figs(FIGS, input_path=str(tmp_path), check=False)["exists"].any()
    ## the script names are the file names of the paper repository: unique
    with pytest.raises(ValueError, match=r"not unique.*\['a'\]"):
        read_figs(
            {
                1: {
                    "A": {"script": "a", "plots": ["x"]},
                    "B": {"script": "a", "plots": ["y"]},
                }
            },
            check=False,
        )
    ## the short forms (a path or a list instead of {script, plots})
    with pytest.raises(AssertionError, match="expected"):
        read_figs({1: {"A": ["x"]}}, check=False)
    with pytest.raises(AssertionError, match="2 scripts for 1 plots"):
        read_figs({1: {"A": {"script": ["a", "b"], "plots": ["x"]}}}, check=False)


def test_get_analyses():
    from roux.workflow.pub import _get_analyses

    assert _get_analyses({"A": [1], "B": [], "C": [2, 3]}) == {
        "1": "A",
        "S1": "A",
        "2": "B",
        "3": "C",
        "S2": "C",
        "S3": "C",
    }
    with pytest.raises(AssertionError, match="S1 in two analyses"):
        _get_analyses({"A": [1], "B": [1]})
    ## other figure ids as strings e.g. of a response letter
    assert _get_analyses({"A": [1, "R2"], "B": ["R3"]}) == {
        "1": "A",
        "S1": "A",
        "R2": "A",
        "2": "B",
        "R3": "B",
    }
    with pytest.raises(AssertionError, match="R2 in two analyses"):
        _get_analyses({"A": ["R2"], "B": ["R2"]})


def test_pub_plan_other_figure_ids(tmp_path):
    ## a response letter's figure: the same files as an SI figure of its analysis
    from roux.workflow.pub import _pub_plan, read_figs

    figs = {
        1: {"C": {"script": "a", "plots": ["outputs/v1/c.pdf"]}},
        "S1": {"script": "s", "plots": ["outputs/v1/s.pdf"]},
        "R2": {"script": "r", "plots": ["outputs/v1/r.pdf"]},
    }
    df = _pub_plan(
        read_figs(figs, input_path=str(tmp_path), check=False),
        ana_to_sis={"Analysis A": [1, "R2"]},
        review_path="results/latest",
    ).set_index("fig")
    assert df.loc["R2", "analysis name"] == "Analysis A"
    assert df.loc["R2", "plot label"] == "FIGR2"
    for k, d, ext in [
        ("script", "scripts", "py"),
        ("config", "configs/analyses", "yaml"),
        ("data", "data/analyses", "pqt"),
    ]:
        assert df.loc["R2", f"{k} path"] == f"{d}/analysis_a/r.{ext}"
        assert df.loc["S1", f"{k} path"] == f"{d}/analysis_a/s.{ext}"
    assert df.loc["R2", "review path"] == "results/latest/plots/figR2"


PLOT_PY = """from pathlib import Path
import matplotlib.pyplot as plt
def plot_(
    plotp="/an/old/path",
    data=None,
    df1=None,
    kws_plot=None,
    ax=None,
    fig=None,
    outd=None,
    fun_data=None,
    **kws_set,
    ):

    ## get the inputs
    from roux.viz.io import get_plot_inputs
    plotp,data,kws_plot=get_plot_inputs(plotp=plotp,df1=data,kws_plot=kws_plot,outd=f"{Path(__file__).parent}");
    data=fun_data(data) if not fun_data is None else data;


    ## plotting
    if ax is None:fig,ax=plt.subplots() #noqa
    ax.plot(data["x"], data["y"], **kws_plot)  # a comment
    ax.set_title("#1")
    ax.stats = {"n": len(data)}
    ax.set(**kws_set)
    return ax
"""


def _save_plot(plot_path):
    """A plot as saved by `roux.viz.io.to_plot`: `<plot>.pdf` and `<plot>/{data.pqt,config.yaml,plot.py}`."""
    import pandas as pd
    import yaml

    d = plot_path.with_suffix("")
    d.mkdir(parents=True)
    pd.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]}).to_parquet(d / "data.pqt")
    (d / "config.yaml").write_text(yaml.safe_dump({"color": "k"}))
    (d / "plot.py").write_text(PLOT_PY)
    plot_path.write_text("")


def test_clean_plot_script():
    from roux.workflow.pub import _clean_plot_script

    text = _clean_plot_script(PLOT_PY)
    assert "# a comment" not in text and "#noqa" not in text
    assert 'ax.set_title("#1")' in text
    assert "plotp=__file__," in text and "/an/old/path" not in text
    assert "\n\n\n" not in text
    assert not any(s != s.rstrip() for s in text.split("\n"))
    compile(text, "plot.py", "exec")


def test_to_panel(tmp_path):
    from roux.lib.io import read_dict, read_table
    from roux.workflow.pub import _to_panel

    _save_plot(tmp_path / "outputs/v1/c.pdf")
    review = tmp_path / "review/c"
    assert _to_panel(str(tmp_path / "outputs/v1/c"), str(review)) == {"n": 3}
    assert sorted(p.name for p in review.iterdir()) == [
        "config.yaml",
        "data.pqt",
        "plot.py",
        "stats.yaml",
    ]
    assert read_table(str(review / "data.pqt")).shape == (3, 2)
    assert read_dict(str(review / "config.yaml")) == {"color": "k"}
    assert "plotp=__file__," in (review / "plot.py").read_text()
    ## not remade: the saved stats
    mtime = (review / "data.pqt").stat().st_mtime_ns
    assert _to_panel(str(tmp_path / "outputs/v1/c"), str(review)) == {"n": 3}
    assert (review / "data.pqt").stat().st_mtime_ns == mtime


def test_to_review(tmp_path, monkeypatch):
    """The review files only: no git repository, no paper repository."""
    import yaml

    from roux.lib.io import read_dict
    from roux.workflow.pub import to_review

    repo = tmp_path / "proj"
    repo.mkdir()
    cfg = dict(
        input_path=".",
        output_path="results/latest.yaml",
        pub_path="../proj-pub",
        figs={1: {"A": {"script": "a", "plots": ["outputs/v1/a1.pdf"]}}},
        ana_to_sis={"Analysis A": []},
        copy={"README.md": "README.md"},
    )
    (repo / "to_pub.cfg").write_text(yaml.safe_dump(cfg, sort_keys=False))
    _save_plot(repo / "outputs/v1/a1.pdf")
    (repo / "outputs/v1/a1.png").write_text("")

    monkeypatch.chdir(repo)
    df = to_review("to_pub.cfg")
    assert df["plot label"].tolist() == ["FIG1"]
    review = repo / "results/latest"
    assert {
        "plots.tsv",
        "plots/fig1.pdf",
        "plots/fig1.png",
        "plots/stats.yaml",
        "tables/source_data.xlsx",
        "plots/fig1/data.pqt",
    } <= {str(p.relative_to(review)) for p in review.rglob("*") if p.is_file()}
    assert read_dict(str(review / "plots/stats.yaml")) == {"1:n": 3}
    assert (
        not (tmp_path / "proj-pub").exists()
        and not (repo / "results/latest.yaml").exists()
    )
    ## without the review-level stats: only those of each plot
    (review / "plots/stats.yaml").unlink()
    (review / "plots/stats_fmt.json").unlink()
    to_review("to_pub.cfg", review_stats=False)
    assert not (review / "plots/stats.yaml").exists()
    assert not (review / "plots/stats_fmt.json").exists()
    assert read_dict(str(review / "plots/fig1/stats.yaml")) == {"n": 3}
    ## the source data excel: kept if it exists, remade with `force`
    excel = review / "tables/source_data.xlsx"
    os.utime(excel, (1e9, 1e9))
    to_review("to_pub.cfg")
    assert excel.stat().st_mtime == 1e9
    to_review("to_pub.cfg", force=True)
    assert excel.stat().st_mtime != 1e9


def test_to_panel_saved_stats(tmp_path):
    """The plot's saved stats.yaml: copied (no replot); with force_stats, merged with the replotted ax.stats."""
    from roux.lib.io import read_dict, to_dict
    from roux.workflow.pub import _to_panel

    _save_plot(tmp_path / "outputs/v1/c.pdf")
    to_dict({"m": 1, "n": 2}, str(tmp_path / "outputs/v1/c/stats.yaml"))
    review = tmp_path / "review/c"
    assert _to_panel(str(tmp_path / "outputs/v1/c"), str(review)) == {"m": 1, "n": 2}
    assert read_dict(str(review / "stats.yaml")) == {"m": 1, "n": 2}
    ## the replotted ax.stats ({"n": 3}) added; the saved ones win
    (tmp_path / "outputs/v1/c/stats.yaml").write_text("m: 1\n")
    assert _to_panel(str(tmp_path / "outputs/v1/c"), str(review), force_stats=True) == {
        "n": 3,
        "m": 1,
    }


def test_to_review_missing(tmp_path, monkeypatch, caplog):
    """Not all plots expected (`check=False`): warned and skipped; the args override the params file."""
    import yaml

    from roux.lib.io import read_table
    from roux.workflow.pub import to_review

    repo = tmp_path / "proj"
    repo.mkdir()
    cfg = dict(
        input_path=".",
        output_path="results/latest.yaml",
        tag="v1",
        tag_pattern=r"(?<=outputs/)v\d+(?=/)",
        figs={
            1: {
                "A": {"script": "a", "plots": ["outputs/v1/a.pdf"]},
                "B": {"script": "b", "plots": ["outputs/v1/b.pdf"]},
            }
        },
        ana_to_sis={"Analysis A": []},
    )
    (repo / "to_pub.cfg").write_text(yaml.safe_dump(cfg, sort_keys=False))
    _save_plot(repo / "outputs/test/a.pdf")

    monkeypatch.chdir(repo)
    with pytest.raises(ValueError, match="not found: 1B"):
        to_review("to_pub.cfg", tag="test", review_path="results/test")
    df = to_review("to_pub.cfg", tag="test", review_path="results/test", check=False)
    assert df["plot label"].tolist() == ["FIG1A"]
    assert "not found: 1B" in caplog.text
    review = repo / "results/test"
    assert (review / "plots/fig1A/data.pqt").exists()
    assert not (review / "plots/fig1B").exists()
    assert read_table(str(review / "plots.tsv"))["exists"].tolist() == [
        True,
        False,
    ]
    assert not (repo / "results/latest").exists()
    ## the png (secondary): missing -> a warning; the pdf (primary): missing -> an error
    assert (review / "plots/fig1A.pdf").exists() and not (
        review / "plots/fig1A.png"
    ).exists()
    assert "png not copied" in caplog.text
    ## a plot given by its png, without a pdf
    (repo / "outputs/test/a.png").write_text("")
    (repo / "outputs/test/a.pdf").unlink()
    with pytest.raises(FileNotFoundError, match="pdf not copied"):
        to_review(
            "to_pub.cfg",
            tag="test",
            review_path="results/test2",
            figs={1: {"A": {"script": "a", "plots": ["outputs/v1/a.png"]}}},
        )


def test_review_stale(tmp_path, monkeypatch):
    """The review copies that differ from their sources: listed, checked, archived and remade (`archive`)."""
    import tarfile

    from roux.lib.io import read_dict, to_dict
    from roux.workflow.pub import check_review, get_review_stale, to_review

    repo = tmp_path / "proj"
    repo.mkdir()
    figs = {1: {"A": {"script": "a", "plots": ["outputs/v1/a1.pdf"]}}}
    _save_plot(repo / "outputs/v1/a1.pdf")
    to_dict({"n": 3}, str(repo / "outputs/v1/a1/stats.yaml"))
    monkeypatch.chdir(repo)
    kws = dict(input_path=".", review_path="results/latest", figs=figs)
    to_review(**kws, ana_to_sis={"Analysis A": []}, excel=False)
    assert get_review_stale("results/latest", figs) == {}
    check_review("results/latest", figs)

    ## a changed source, and a copy of a plot no longer in figs (plots.tsv: not a copy)
    to_dict({"n": 4}, str(repo / "outputs/v1/a1/stats.yaml"))
    (repo / "results/latest/plots/fig9.pdf").write_text("")
    assert get_review_stale("results/latest", figs) == {
        "1": ["stats"],
        "9": ["not in figs"],
    }
    with pytest.raises(ValueError, match=r"1 \(stats\)"):
        check_review("results/latest", figs)
    check_review("results/latest", figs, ids=[2])

    ## archived and remade
    to_review(**kws, ana_to_sis={"Analysis A": []}, excel=False, archive=True)
    assert get_review_stale("results/latest", figs) == {}
    assert read_dict("results/latest/plots/fig1/stats.yaml") == {"n": 4}
    (bak,) = (repo / "results/latest/.bak").glob("plots_*.tar.gz")
    with tarfile.open(bak) as tar:
        names = tar.getnames()
    assert "plots/fig9.pdf" in names and "plots/fig1/stats.yaml" in names
    assert "plots.tsv" not in names


def test_format_number():
    from roux.lib.str import format_number

    _vals = [
        0.00000002,
        0.002367729,
        -0.23677299175778388,
        562.0,
        23677299.0,
        3.9220394750515513e-219,
        1.352054248160119e-07,
    ]
    assert [format_number(x) for x in _vals] == [
        "2e-8",
        "0.002",
        "-0.24",
        "562",
        "23.7e6",
        "3e-219",
        "1e-7",
    ]
    assert [format_number(x) for x in [7, -3, 2000000, 0.5]] == [
        "7",
        "-3",
        "2e6",
        "0.5",
    ]
