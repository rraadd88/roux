"""`roux.viz.annot.annot_side(kind="curved")`: the placement of the side labels."""

import matplotlib
import pytest

matplotlib.use("Agg")


def _plot(loc="right", labels=None, **kws):
    import matplotlib.pyplot as plt
    import pandas as pd

    from roux.viz.annot import annot_side

    plt.close("all")
    fig, ax = plt.subplots(figsize=[4, 4], dpi=100)
    df = pd.DataFrame(
        {
            "x": [0.1, 0.4, 0.6, 0.9],
            "y": [0.2, 0.9, 0.5, 0.7],
            "s": labels or ["a", "bb", "ccc", "dddd"],
        }
    )
    ax.scatter(df["x"], df["y"])
    t = ax.text(
        0.02,
        0.98,
        "Q<0.1: 5↑ 1↓ / Q<0.25: 9↑ 4↓ / Q<0.5: 12↑ 8↓",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )
    n = len(ax.texts)
    annot_side(
        df,
        colx="x",
        coly="y",
        col_label="s",
        kind="curved",
        loc=loc,
        ax=ax,
        **{k: (v(t) if callable(v) else v) for k, v in kws.items()},
    )
    return fig, ax, t, list(ax.texts[n:])


## the positions of the labels before the placement options were added
BASELINE = {
    "right": [
        ("a", 1.38, 0.165),
        ("ccc", 1.38, 0.421667),
        ("dddd", 1.38, 0.678333),
        ("bb", 1.38, 0.935),
    ],
    "left": [
        ("a", -0.22, 0.06),
        ("ccc", -0.22, 0.353333),
        ("dddd", -0.22, 0.646667),
        ("bb", -0.22, 0.94),
    ],
    "top": [
        ("a", 0.06, 1.32),
        ("bb", 0.353333, 1.32),
        ("ccc", 0.646667, 1.32),
        ("dddd", 0.94, 1.32),
    ],
}


@pytest.mark.parametrize("loc", ["right", "left", "top"])
def test_default_unchanged(loc):
    _, ax, _, texts = _plot(loc=loc)
    assert [
        (t.get_text(), *[round(float(v), 6) for v in t.get_position()]) for t in texts
    ] == BASELINE[loc]
    assert hasattr(ax, "_annot_side_bbox")


@pytest.mark.parametrize(
    "labels",
    [
        None,
        [
            "RPL18 (HepG2)",
            "A_VERY_LONG_GENE_NAME_1 (K562 and HepG2)",
            "TP53 (K562)",
            "HNRNPA1 (K562 + HepG2 cells)",
        ],
    ],
)
def test_avoid_text_width(labels):
    text_width = 0.4
    fig, ax, t, texts = _plot(labels=labels, avoid=lambda t: [t], text_width=text_width)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bbs = [x.get_window_extent(renderer=r) for x in texts]
    bb_avoid = t.get_window_extent(renderer=r)
    ## not on the avoided text
    assert not any(bb.overlaps(bb_avoid) for bb in bbs)
    ## not on each other
    assert not any(
        bbs[i].overlaps(bbs[j]) for i in range(len(bbs)) for j in range(i + 1, len(bbs))
    )
    ## the column: from the axes' edge to exactly text_width beyond it
    bba = [bb.transformed(ax.transAxes.inverted()) for bb in bbs]
    assert max(bb.x1 for bb in bba) == pytest.approx(1 + text_width, abs=0.01)
    assert min(bb.x0 for bb in bba) >= 1 - 0.01
    assert ax._annot_side_bbox.x1 - 1 == pytest.approx(text_width, abs=0.01)
    if labels is not None:
        ## the long labels are wrapped
        assert any("\n" in x.get_text() for x in texts)


def test_not_enough_room(caplog):
    _, _, _, texts = _plot(
        labels=[f"label {i}" for i in range(4)],
        avoid=[matplotlib.transforms.Bbox([[0, 0.05], [2, 0.95]])],
    )
    assert "not enough room" in caplog.text
    ## the default placement
    assert [round(float(x.get_position()[1]), 6) for x in texts] == [
        0.165,
        0.421667,
        0.678333,
        0.935,
    ]
