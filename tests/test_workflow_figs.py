"""The figures of `roux run-workflow --figs` (roux/workflow/figs.py) on a toy image plot."""

import pytest
import yaml


def _png(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)


def test_to_single_figure_makes_its_folder(tmp_path):
    from roux.workflow.figs import to_single_figure

    _png(tmp_path / "img.png")
    out = tmp_path / "to_docs/figs/figS2.png"  ## its folder missing
    assert to_single_figure("img.png", [str(out)], root=str(tmp_path)) == [str(out)]
    assert out.exists()


def test_to_figure_failed_edit(tmp_path):
    import matplotlib.pyplot as plt

    from roux.workflow.figs import to_figure
    from roux.workflow.figs_layout import get_layout
    from roux.workflow.phases import exit_figs_failed

    _png(tmp_path / "img.png")
    (tmp_path / "e.py").write_text(
        "def edit(fig, axs):\n    raise ImportError('moved')\n"
    )
    edits_path = tmp_path / "figs_edits.yaml"
    edits_path.write_text(yaml.safe_dump({"img": {"edit": "e.py"}}))
    layout = get_layout({"figs": {1: {"A": {"plots": [{"rect": [0.5, 0.5, 2, 2]}]}}}})
    failed = []
    fig, paths = to_figure(
        "1",
        layout["figs"]["1"],
        {1: {"A": {"plots": ["img.png"]}}},
        str(tmp_path / "figs"),
        root=str(tmp_path),
        edits_path=str(edits_path),
        failed=failed,
    )
    plt.close(fig)
    ## the figure saved (the plot unedited), the failed edit collected
    assert all((tmp_path / "figs" / f"fig1.{e}").exists() for e in ["png", "svg"])
    assert len(failed) == 1 and failed[0].startswith(
        "figure 1: img.png: its edit failed: ImportError"
    )
    ## `--figs`: exit 1 after all the figures
    with pytest.raises(
        SystemExit, match="1 plot\\(s\\) not drawn or edit\\(s\\) failed"
    ):
        exit_figs_failed(failed)
    exit_figs_failed([])


def test_label_to_name():
    from roux.lib.str import label_to_name

    assert label_to_name("Pancancer survey") == "pancancer_survey"
    assert label_to_name(r"$\mathit{UGT2A1}$") == "ugt2a1"
    assert label_to_name("Fraction $>$0.5") == "fraction_gt_0_5"
    assert label_to_name(r"$\Delta$PSI ($\geq$10%)") == "delta_psi_ge_10_pct"
    assert label_to_name("$>$") == "gt"  ## a symbol named
    with pytest.raises(ValueError):
        label_to_name("--")


def test_to_figure_titles(tmp_path):
    """The titles: the labels of to_pub.cfg only (an empty one: no title); a title in the layout config: an error."""
    import matplotlib.pyplot as plt

    from roux.workflow.figs import to_figure
    from roux.workflow.figs_layout import get_layout, get_title_defaults, to_yaml

    _png(tmp_path / "img.png")
    figs = {
        1: {
            "label": "Figure one",
            "A": {"label": "Panel A", "labels": ["Plot A"], "plots": ["img.png"]},
            "B": {
                "label": "",
                "labels": ["Plot B1", ""],
                "plots": ["img.png", "img.png"],
            },
        }
    }
    assert get_title_defaults(figs) == {
        "1": {
            "ptitles": {"A": "Panel A", "B": ""},
            "titles": {"A": "Plot A", "B1": "Plot B1", "B2": ""},
        }
    }
    raw = {
        "figs": {
            1: {
                "label": "pasted",  ## not a panel
                "A": {"plots": [{"rect": [0.5, 0.5, 2, 2]}]},
                "B": {"plots": [{"rect": [3, 0.5, 2, 2]}, {"rect": [5.5, 0.5, 2, 2]}]},
            }
        }
    }
    layout = get_layout(raw)
    assert list(layout["figs"]["1"]["panels"]) == ["A", "B"]
    ## saved: the keys and rects only
    assert "title" not in to_yaml(layout)
    fig, _ = to_figure(
        "1", layout["figs"]["1"], figs, str(tmp_path / "figs"), root=str(tmp_path)
    )
    texts = [t.get_text() for t in fig.texts]
    plt.close(fig)
    assert {"Panel A", "Plot A", "Plot B1"} <= set(texts)
    assert "Figure one" not in texts
    ## a title in the layout config: an error naming it
    raw["figs"][1]["B"]["title"] = "x"
    raw["figs"][1]["B"]["plots"][1]["title"] = "y"
    with pytest.raises(
        ValueError,
        match="titles in the figs layout config \\(1B, 1B2\\): move them to to_pub.cfg",
    ):
        get_layout(raw)


def test_to_layout_html_template(tmp_path, monkeypatch):
    """The editor from the project's template (`figs_editor_template`); --figs-editor without it: an error."""
    from roux.workflow.figs_layout import to_layout_html_file
    from roux.workflow.phases import run_workflow

    template = tmp_path / "figs_layout.html"
    template.write_text(
        "<script>const C = __CFG__, D = __DEFAULTS__, L = __LAYOUT_PATH__, H = __HTML_PATH__, "
        "X = [__HEADER__, __SIZE__, __MIN_GAP__, __TITLE_ROOM__], P = '__PLOTS_DIR__';</script>"
    )
    layout = tmp_path / "figs_layout.yaml"
    layout.write_text(yaml.safe_dump({"figs": {1: {"A": {"plots": [{}]}}}}))
    html = tmp_path / "out/editor.html"
    to_layout_html_file(
        str(template),
        str(layout),
        str(html),
        figs={1: {"A": {"label": "T", "plots": ["a.png"]}}},
    )
    s = html.read_text()
    assert "__" not in s and '"ptitles": {"A": "T"}' in s and "P = ''" in s
    ## the previews: the review pngs' folder, relative to the html's
    to_layout_html_file(
        str(template),
        str(layout),
        str(html),
        plots_dir=str(tmp_path / "results/v1/plots"),
    )
    assert "P = '../results/v1/plots'" in html.read_text()
    ## --figs-editor without the key
    monkeypatch.chdir(tmp_path)
    (tmp_path / "workflow.yaml").write_text("phases: []\n")
    with pytest.raises(SystemExit, match="needs `figs_editor_template`"):
        run_workflow(["--figs-editor"])


def test_set_svg_assets_inkscape_namespaces(tmp_path):
    """An Inkscape asset: its root's namespace declarations kept on its group (the figure stays well-formed xml)."""
    import xml.etree.ElementTree as ET

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from roux.workflow.figs import set_svg_assets

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1], [0, 1])
    fig.savefig(tmp_path / "fig.svg")
    plt.close(fig)
    (tmp_path / "asset.svg").write_text(
        '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"'
        ' xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"'
        ' xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" viewBox="0 0 10 10">'
        '<sodipodi:namedview id="nv" inkscape:zoom="1"/><text id="t" inkscape:label="a">A</text></svg>'
    )
    set_svg_assets(
        str(tmp_path / "fig.svg"), [(str(tmp_path / "asset.svg"), (0, 0, 72, 72))]
    )
    ET.parse(tmp_path / "fig.svg")


def test_set_svg_assets_invalid(tmp_path):
    from roux.workflow.figs import set_svg_assets

    (tmp_path / "fig.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
    (tmp_path / "asset.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><foo:bar/></svg>'
    )
    with pytest.raises(ValueError, match="fig.svg"):
        set_svg_assets(
            str(tmp_path / "fig.svg"), [(str(tmp_path / "asset.svg"), (0, 0, 1, 1))]
        )


def test_get_text_collisions(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from roux.workflow.figs import add_label, get_area_subfig, get_text_collisions

    size = [6, 4]
    fig = plt.figure(figsize=size)
    sa = get_area_subfig(fig, [0.5, 1, 2.5, 2.5], size)
    sa._figs_box = "A1"
    ax = sa.subplots()
    ax.set_axis_off()  ## no tick labels
    ax.text(0.5, 0.5, "first text", transform=ax.transAxes)
    ax.text(0.52, 0.5, "second text", transform=ax.transAxes)
    ax.text(0.1, 0.1, "apart", transform=ax.transAxes)
    for y in [0.8, 0.82, 0.84, 0.86]:  ## a column of identical texts, close rows
        ax.text(0.9, y, r"$\approx$", transform=ax.transAxes)
    ## the composer's: a two-line plot title into its panel's title
    add_label(fig, 1.75, 1, size, "plot\ntitle", ha="center", name="A1 (title)")
    add_label(fig, 1.75, 0.8, size, "panel title", ha="center", name="A (title)")
    sb = get_area_subfig(fig, [3.5, 1, 2, 1], size)
    sb._figs_box = "A2"
    ax = sb.subplots()
    ax.barh([f"cat{i}" for i in range(30)], range(30))  ## crowded y tick labels
    ax.set_xticks([])
    fig.canvas.draw()
    out = get_text_collisions(fig)
    fig.savefig(tmp_path / "f.png", dpi=300)
    fig.savefig(
        tmp_path / "f.svg", dpi=300
    )  ## its draw at 72 dpi: measured again at the figure's
    assert get_text_collisions(fig) == out
    plt.close(fig)
    assert set(out[:2]) == {
        "A1 'first text' / A1 'second text'",
        "A1 (title) 'plot title' / A (title) 'panel title'",
    }
    assert len(out) == 4 and set(out[2:]) == {
        "A2: 30 y tick labels overlap each other ('cat0', 'cat1', 'cat2', 'cat3', 'cat4', ...)",
        "A1: 4 '$\\\\approx$' texts overlap each other",
    }


def test_get_title_defaults_labels_hidden():
    from roux.workflow.figs_layout import get_title_defaults

    figs = {
        1: {
            "E": {
                "labels": ["Exon deletions", "b"],
                "labels_hidden": [1],
                "plots": ["p1", "p2"],
            },
            "F": {"labels": ["one"], "labels_hidden": [1], "plots": ["p3"]},
        }
    }
    assert get_title_defaults(figs)["1"]["titles"] == {"E2": "b"}
