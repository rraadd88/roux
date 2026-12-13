"""For annotations."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from roux.lib.str import linebreaker

# redirects
from roux.stat.io import pval2annot
from roux.viz.ax_ import set_label


def annot_side_curved(
    data,
    colx: str,
    coly: str,
    col_label: str,
    ## fixed text pos
    text_x=None,
    text_y=None,
    off: float = 0.5,
    lim: tuple = None,
    limf: tuple = None,  ## limits as fractions
    loc: str = "right",
    # x: float=None, ## todo: deprecate
    # ylim: tuple=None, ## todo: deprecate
    ax=None,
    test: bool = False,
    kws_text={},
    text_multicolored=False,
    *,
    avoid: list = None,
    text_width: float = None,
    min_spacing: float = None,
    **kws_line,
):
    """Annot elements of the plots on the of the side plot using bezier lines.

    Args:
        avoid (list, optional): artists (e.g. `Text`, measured after a canvas draw) or `Bbox`-es (in axes coordinates) that the labels must not overlap. The label slots overlapping them are skipped and the labels are re-spaced over the remaining range; if there is not enough room: a warning and the default placement. Defaults to None.
        text_width (float, optional): fixed width of the labels' column beyond the axes, in axes fraction (of the axes' width, or height for `loc='top'`). The labels are aligned on its outer edge and wrapped (`linebreaker`) to fit in it, so the column ends exactly `text_width` beyond the axes whatever the labels. Overrides `off`. Defaults to None.
        min_spacing (float, optional): minimum spacing between the labels' centers, as a multiple of the measured label heights (1: touching). The labels are spaced over `lim` in proportion to their heights. Defaults to None (off; 1 if `avoid` or `text_width` is given).

    Returns:
        plt.Axes: `plt.Axes` object, with the labels' union extent in axes coordinates (a `Bbox`) in `ax._annot_side_bbox`.

    Usage:
        1. Allows m:1 mappings between points and labels
    """
    if ax is None:
        ax = plt.gca()
    ## the placement options (off by default: the output is unchanged)
    layout = (
        avoid is not None or text_width is not None or min_spacing not in [None, False]
    )
    if layout and min_spacing in [None, True]:
        min_spacing = 1.0

    ## for resettings at the end
    lims = dict(
        xlim=ax.get_xlim(),
        ylim=ax.get_ylim(),
    )
    # print(lims)
    if limf is not None:
        ## fraction to limits
        from roux.stat.transform import rescale

        lim = rescale(
            limf,
            range1=[0, 1],
            range2=lims["ylim"] if loc == "right" else lims["xlim"],
        )
    if lim is None:
        lim = (
            lims["ylim"]
            if loc == "right" or (layout and loc == "left")
            else lims["xlim"]
        )

    from roux.stat.paired import get_diff_sorted

    lim_ = lims["xlim"] if loc == "right" else lims["ylim"]
    size = get_diff_sorted(*lim_)
    if loc in ["right", "top"]:
        off = max(lim_) + (size * off)
    else:
        off = min(lim_) - (size * off)
    if text_width is not None:
        ## the outer edge of the labels' column: axes fraction -> data
        pos = (1 + text_width) if loc in ["right", "top"] else -text_width
        i = 0 if loc in ["left", "right"] else 1
        xy = [0, 0]
        xy[i] = pos
        off = ax.transData.inverted().transform(ax.transAxes.transform(xy))[i]
    # print(off)
    n_texts = len(ax.texts)

    if loc == "right":
        kws_text_loc = dict(
            va="center",
            ha="right",
        )
    elif loc == "left":
        kws_text_loc = dict(
            va="center",
            ha="left",
        )
    else:
        ## top
        kws_text_loc = dict(
            ha="center",
            va="top",
            rotation=90,
        )
    ## sorted labels

    data1 = (
        data.sort_values(
            coly if loc in ["right", "left"] else colx,
            ascending=lims["ylim"][0] < lims["ylim"][1]
            if loc in ["right", "left"]
            else lims["xlim"][0] < lims["xlim"][1],
            # ascending=True,
        )
        .loc[:, [col_label]]
        .drop_duplicates()
        .assign(
            **{
                "x" if loc in ["left", "right"] else "y": lambda df: np.repeat(
                    off, len(df)
                ),
                "y" if loc in ["left", "right"] else "x": lambda df: np.linspace(
                    *lim,
                    len(df),
                ),
                ("x" if loc in ["left", "right"] else "y") + "_text": lambda df: (
                    df.apply(
                        lambda x: getattr(
                            (
                                ax.text(
                                    x=x["x"],
                                    y=x["y"],
                                    s=x[col_label],
                                    **{
                                        **kws_text_loc,
                                        **kws_text,  ## override by the inputs
                                    },
                                )
                                .get_window_extent(
                                    renderer=plt.gcf().canvas.get_renderer()
                                )
                                .transformed(ax.transData.inverted())
                            ),
                            "xmin"
                            if loc == "right"
                            else "xmax"
                            if loc == "left"
                            else "ymin",
                        ),
                        axis=1,
                    )
                ),
            }
        )
    )
    texts = list(ax.texts[n_texts:])  ## one per row of data1
    if layout:
        data1 = _layout_side_labels(
            ax=ax,
            data1=data1,
            texts=texts,
            col_label=col_label,
            loc=loc,
            lim=lim,
            avoid=avoid,
            text_width=text_width,
            min_spacing=min_spacing,
        )
    ## the shown labels (wrapped if text_width)
    label2text = dict(zip(data1[col_label], [t.get_text() for t in texts]))

    if text_multicolored not in [False, None]:
        if isinstance(text_multicolored, dict):
            kws_text_multicolored = text_multicolored
        else:
            kws_text_multicolored = {}
        for s in data1[col_label].unique():
            try:
                from roux.viz.figure import get_text

                ts = get_text(
                    label2text.get(s, s),
                    # fig=fig,
                    ax=ax,
                )
                # assert len(t)==1, t
                for t in ts:
                    from roux.viz.text import set_text_multicolored

                    set_text_multicolored(
                        s=t,
                        **kws_text_multicolored,
                    )
            except Exception as e:
                logging.error(str(e))

    # print(data1)
    # return data1
    ## lines
    data2 = data.merge(
        right=data1,
        how="inner",
        on=col_label,
        # validate="1:1"
        suffixes=["", " inferred"],
    )

    # print(data2.columns)

    from roux.viz.line import plot_bezier

    data2.apply(
        lambda x: plot_bezier(
            ## A point
            [x[colx], x[coly]],
            ## B text
            (
                [
                    (
                        x["x_text"]
                        if text_x is None
                        else text_x
                        if not (isinstance(text_x, str) or text_x in x)
                        else x[text_x]
                    ),
                    (
                        x["y"]
                        if not (isinstance(text_y, str) or text_y in x)
                        else x[text_y]
                    ),
                ]
                if loc in ["left", "right"]
                else [
                    (
                        x["x"]
                        if not (isinstance(text_x, str) or text_x in x)
                        else x[text_x]
                    ),
                    (
                        x["y_text"]
                        if text_y is None
                        else text_y
                        if not (isinstance(text_y, str) or text_y in x)
                        else x[text_y]
                    ),
                ]
            ),
            direction="h" if loc in ["left", "right"] else "v",
            ax=ax,
            **{
                **dict(
                    clip_on=False,
                    color="darkgray",
                ),
                **kws_line,
            },
        ),
        axis=1,
    )
    ## resets ax lims
    ax.set(**lims)
    ## the space taken by the labels, for the callers
    if len(texts) != 0:
        from matplotlib.transforms import Bbox

        renderer = ax.figure.canvas.get_renderer()
        ax._annot_side_bbox = Bbox.union(
            [t.get_window_extent(renderer=renderer) for t in texts]
        ).transformed(ax.transAxes.inverted())
    if test:
        print(data2)
    return ax


def _layout_side_labels(
    ax: plt.Axes,
    data1: pd.DataFrame,
    texts: list,
    col_label: str,
    loc: str,
    lim: tuple,
    avoid: list = None,
    text_width: float = None,
    min_spacing: float = 1.0,
) -> pd.DataFrame:
    """Place the side labels of `annot_side_curved`: wrapped to a column's width, not overlapping each other or the artists to avoid.

    Parameters:
        ax (plt.Axes): `plt.Axes` object.
        data1 (pd.DataFrame): the labels, one per row of `texts`, with their positions.
        texts (list): the `Text` objects of the labels.
        col_label (str): column with the labels.
        loc (str): location: 'right', 'left' or 'top'.
        lim (tuple): range of the labels' centers (data coordinates).
        avoid (list): artists or `Bbox`-es (axes coordinates) to avoid.
        text_width (float): width of the labels' column (axes fraction).
        min_spacing (float): minimum spacing between the labels' centers, as a multiple of their heights.

    Returns:
        pd.DataFrame: `data1` with the updated positions.
    """
    from matplotlib.transforms import Bbox

    fig = ax.figure
    if avoid is not None:
        fig.canvas.draw()  ## the extents of the artists to avoid
    renderer = fig.canvas.get_renderer()
    ## d: the axis of the labels' depth (away from the axes), s: of their slots
    d, s = (0, 1) if loc in ["left", "right"] else (1, 0)
    col_s, col_d = ("y", "x") if d == 0 else ("x", "y")

    def get_size(t, i):
        return t.get_window_extent(renderer=renderer).size[i]

    ## wrap to the column's width
    if text_width is not None:
        width = text_width * ax.get_window_extent(renderer=renderer).size[d]
        for t, label in zip(texts, data1[col_label]):
            if get_size(t, d) <= width:
                continue
            fits = False
            for break_long_words in [False, True]:
                for w in range(len(label) - 1, 0, -1):
                    t.set_text(
                        linebreaker(
                            label, break_pt=w, break_long_words=break_long_words
                        )
                    )
                    if get_size(t, d) <= width:
                        fits = True
                        break
                if fits:
                    break
            if not fits:
                logging.warning(f"annot_side: label wider than text_width: {label}")

    ## slots, in display coordinates
    def to_display(v):
        xy = np.array([ax.get_xlim()[0], ax.get_ylim()[0]], dtype=float)
        xy[s] = v
        return ax.transData.transform(xy)[s]

    def to_data(v):
        xy = ax.transData.transform([ax.get_xlim()[0], ax.get_ylim()[0]])
        xy[s] = v
        return ax.transData.inverted().transform(xy)[s]

    exts = [t.get_window_extent(renderer=renderer) for t in texts]
    rng = sorted([to_display(v) for v in lim])
    pos = np.array([to_display(v) for v in data1[col_s]])
    order = np.argsort(pos, kind="stable")
    sizes = np.array([e.size[s] for e in exts])[order]
    pad = (
        2 * fig.dpi / 72
    )  ## 2 points between the labels and around the artists to avoid
    ## forbidden ranges of the centers: the artists overlapping the column
    col = (
        min(e.get_points()[0][d] for e in exts),
        max(e.get_points()[1][d] for e in exts),
    )
    forbidden = []
    for a in [] if avoid is None else avoid:
        if isinstance(a, Bbox):
            b = a.transformed(ax.transAxes)
        else:
            b = a.get_window_extent(renderer=renderer)
        (b0, b1) = b.get_points()
        if b0[d] < col[1] and b1[d] > col[0]:
            m = sizes.max() / 2 + pad
            forbidden.append((b0[s] - m, b1[s] + m))
    ## free segments of the range
    segs = [list(rng)]
    for f0, f1 in sorted(forbidden):
        segs = [
            x
            for a0, a1 in segs
            for x in ([a0, min(a1, f0)], [max(a0, f1), a1])
            if x[1] >= x[0]
        ]
    length = sum(a1 - a0 for a0, a1 in segs)
    gaps = min_spacing * (sizes[:-1] + sizes[1:]) / 2 + pad
    if len(segs) == 0 or gaps.sum() > length:
        logging.warning(
            "annot_side: not enough room for the labels; using the default placement."
        )
        return data1
    ## positions along the free segments, spaced in proportion to the labels' heights
    if len(texts) == 1:
        p = pos[0]
        vs = [min(max(p, a0), a1) for a0, a1 in segs]
        vs = [vs[int(np.argmin([abs(v - p) for v in vs]))]]
    else:
        ts = np.concatenate([[0], np.cumsum(gaps)]) * length / gaps.sum()
        vs = []
        for t in ts:
            for a0, a1 in segs:
                if t <= (a1 - a0) + 1e-9 or [a0, a1] == segs[-1]:
                    vs.append(a0 + min(t, a1 - a0))
                    break
                t -= a1 - a0
    new = np.empty(len(texts))
    new[order] = vs
    data1 = data1.copy()
    data1[col_s] = [to_data(v) for v in new]
    for t, v in zip(texts, data1[col_s]):
        xy = list(t.get_position())
        xy[s] = v
        t.set_position(xy)
    ## the ends of the lines: the inner edges of the labels
    data1[col_d + "_text"] = [
        getattr(
            t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()),
            "xmin" if loc == "right" else "xmax" if loc == "left" else "ymin",
        )
        for t in texts
    ]
    return data1


def annot_side(
    df1: pd.DataFrame,
    colx: str,
    coly: str,
    kind="straight",
    ## comp. with curved
    col_label: str = None,
    ## fixed text pos
    text_x=None,
    text_y=None,
    off: float = 0.5,
    lim: tuple = None,
    limf: tuple = None,  ## limits as fractions
    loc: str = "right",
    hue: str = None,
    scatter=False,
    scatter_marker="|",
    scatter_alpha=0.75,
    lines=True,
    offx3: float = 0.15,
    offymin: float = 0.1,
    offymax: float = 0.9,
    length_axhline: float = 3,
    text=True,
    text_offx: float = 0,
    text_offy: float = 0,
    text_multicolored=False,
    invert_xaxis: bool = False,
    break_pt: int = 25,
    va: str = "bottom",
    zorder: int = 2,
    color: str = "gray",
    kws_line: dict = {},
    kws_scatter: dict = {},  #'zorder':2,'alpha':0.75,'marker':'|','s':100},
    ## deprecated
    cols: str = None,
    ax: plt.Axes = None,
    test=False,
    *,
    avoid: list = None,
    text_width: float = None,
    min_spacing: float = None,
    **kws_text,
) -> plt.Axes:
    """Annot elements of the plots on the of the side plot.

    Args:
        df1 (pd.DataFrame): input data
        colx (str): column with x values.
        coly (str): column with y values.
        col_label (str): column with labels.
        hue (str): column with colors of the labels.
        ax (plt.Axes, optional): `plt.Axes` object. Defaults to None.
        loc (str, optional): location. Defaults to 'right'.
        invert_xaxis (bool, optional): invert xaxis. Defaults to False.
        offx3 (float, optional): x-offset for bend position of the arrow. Defaults to 0.15.
        offymin (float, optional): x-offset minimum. Defaults to 0.1.
        offymax (float, optional): x-offset maximum. Defaults to 0.9.
        break_pt (int, optional): break point of the labels. Defaults to 25.
        length_axhline (float, optional): length of the horizontal line i.e. the "underline". Defaults to 3.
        zorder (int, optional): z-order. Defaults to 1.
        color (str, optional): color of the line. Defaults to 'gray'.
        kws_line (dict, optional): parameters for formatting the line. Defaults to {}.
        avoid (list, optional): `kind='curved'` only: artists (e.g. `Text`) or `Bbox`-es (in axes coordinates) that the labels must not overlap; the labels are re-spaced around them (not enough room: a warning and the default placement). Defaults to None.
        text_width (float, optional): `kind='curved'` only: fixed width of the labels' column beyond the axes, in axes fraction; the labels are aligned on its outer edge and wrapped to fit. Defaults to None.
        min_spacing (float, optional): `kind='curved'` only: minimum spacing between the labels' centers, as a multiple of the measured label heights. Defaults to None (off; 1 if `avoid` or `text_width` is given).

    Keyword Args:
        kws: parameters provided to the `ax.text` function.

    Returns:
        plt.Axes: `plt.Axes` object. With `kind='curved'`, the labels' union extent in axes coordinates (a `Bbox`) is in `ax._annot_side_bbox`.
    """
    if kind == "curved":
        return annot_side_curved(
            df1,
            colx=colx,  #: str,
            coly=coly,  #: str,
            col_label=col_label,  #: str,
            ## fixed text pos
            text_x=text_x,
            text_y=text_y,
            off=off,  #: float=0.5,
            lim=lim,  #: tuple=None,
            limf=limf,  #: tuple=None, ## limits as fractions
            loc=loc,  #: str='right',
            # x: float=None, ## todo: deprecate
            # ylim: tuple=None, ## todo: deprecate
            ax=ax,  # =None,
            test=test,  #: bool = False,
            kws_text=kws_text,  # ={},
            text_multicolored=text_multicolored,
            avoid=avoid,
            text_width=text_width,
            min_spacing=min_spacing,
            **kws_line,
        )
    if avoid is not None or text_width is not None or min_spacing is not None:
        logging.warning(
            "annot_side: avoid, text_width and min_spacing are used only with kind='curved'"
        )

    if ax is None:
        ax = plt.gca()
    if len(df1) == 0:
        logging.warning("annot_side: no data found")
        return
    if cols is not None and col_label is None:
        logging.warning("cols arg. is deprecated over col_label")
        col_label = cols
        del cols

    ## straight
    if lim is not None:
        logging.warning("over-riding offymin,offymax with lim")
        offymin, offymax = lim

    logging.warning("over-riding offx3 with off")
    offx3 = off

    assert colx != "x", colx
    assert coly != "y", coly
    assert col_label != "s", col_label

    if isinstance(colx, float):
        df1["colx"] = colx
        colx = "colx"
    if isinstance(coly, float):
        df1["coly"] = coly
        coly = "coly"
    # assert not 'y' in df1, 'table should not contain a column named `y`'
    df1 = df1.sort_values(coly if loc != "top" else colx, ascending=True)
    from roux.viz.ax_ import get_axlims

    d1 = get_axlims(ax)
    # if loc=='top', annotations x is y and y is x
    df1["y"] = np.linspace(
        d1["y" if loc != "top" else "x"]["min"]
        + ((d1["y" if loc != "top" else "x"]["len"]) * offymin),
        d1["y" if loc != "top" else "x"]["max"] * offymax,
        len(df1),
    )
    x2 = (
        d1["x" if loc != "top" else "y"]["min" if not invert_xaxis else "max"]
        if loc == "left"
        else d1["x" if loc != "top" else "y"]["max" if not invert_xaxis else "min"]
    )
    x3 = (
        d1["x"]["min"] - (d1["x"]["len"] * offx3)
        if (loc == "left" and not invert_xaxis)
        else d1["y"]["max"] + (d1["y"]["len"] * offx3)
        if loc == "top"
        else d1["x"]["max"] + (d1["x"]["len"] * offx3)
    )

    # line#1
    if lines:
        df1.apply(
            lambda x: ax.plot(
                [x[colx], x2] if loc != "top" else [x[colx], x["y"]],
                [x[coly], x["y"]] if loc != "top" else [x[coly], x2],
                color=color,
                zorder=zorder - 1,
                clip_on=False,
                **kws_line,
            ),
            axis=1,
        )
    if scatter:
        df1.plot.scatter(
            x=colx,
            y=coly,
            ax=ax,
            marker=scatter_marker,
            alpha=scatter_alpha,
            zorder=zorder,
            **kws_scatter,
        )
    ## text
    if text:
        if "ha" not in kws_text:
            kws_text["ha"] = (
                "right" if loc == "left" else "center" if loc == "top" else "left"
            )
        if "rotation" not in kws_text:
            kws_text["rotation"] = 0 if loc != "top" else 90
        else:
            kws_text["ha"] = "left"
        df1.apply(
            lambda x: ax.text(
                (x3 if loc != "top" else x["y"])
                + text_offx * (1 if loc == "right" else -1),
                (x["y"] if loc != "top" else x3) + text_offy,
                x[col_label]
                if break_pt is None
                else linebreaker(
                    x[col_label],
                    break_pt=break_pt,
                ),
                va=va,
                color="k"
                if hue is None
                else x[hue]
                if hue in x
                else hue,  ## prefer if column is present
                # **{k:v for k,v in kws_text.items() if not (k==color and not hue is None)},
                **kws_text,
                zorder=zorder + 1,
            ),
            axis=1,
        )
    # line #2
    if lines:
        if loc != "top":
            df1.apply(
                lambda x: ax.axhline(
                    y=x["y"],
                    xmin=0 if loc == "left" else 1,
                    xmax=0 - (length_axhline - 1) - offx3
                    if loc == "left"
                    else length_axhline + offx3,
                    clip_on=False,
                    color=color,
                    zorder=zorder - 1,
                    **kws_line,
                ),
                axis=1,
            )
        else:
            df1.apply(
                lambda x: ax.axvline(
                    x=x["y"],
                    ymin=0 if loc == "left" else 1,
                    ymax=0 - (length_axhline - 1) - offx3
                    if loc == "left"
                    else length_axhline + offx3,
                    clip_on=False,
                    color=color,
                    zorder=zorder - 1,
                    **kws_line,
                ),
                axis=1,
            )
    if loc == "left":
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    ax.set(
        xlim=[d1["x"]["min"], d1["x"]["max"]],
        ylim=[d1["y"]["min"], d1["y"]["max"]],
    )
    return ax


# scatters
## annotations
def show_outlines(
    data: pd.DataFrame,
    colx: str,
    coly: str,
    column_outlines: str,
    outline_colors: dict = None,
    cmap=None,
    style=None,
    legend: bool = True,
    kws_legend: dict = {},
    zorder: int = 3,
    ax: plt.Axes = None,
    **kws_scatter,
) -> plt.Axes:
    """
    Outline points on the scatter plot by categories.

    """
    if outline_colors is None:
        from roux.viz.colors import get_ncolors

        outline_colors = get_ncolors(
            data[column_outlines].nunique(),
            cmap=cmap,
        )
    # print(outline_colors)
    if isinstance(outline_colors, list):
        outline_colors = dict(
            zip(data[column_outlines].dropna().unique(), outline_colors)
        )
        logging.info(
            f"Mapping between the categories and the colors of the outlines: {outline_colors}."
        )
    # print(outline_colors)
    for cat, df_ in data.groupby(column_outlines):
        ax = sns.scatterplot(
            data=df_,
            x=colx,
            y=coly,
            edgecolor=outline_colors[cat],
            facecolor="none",
            linewidth=1,
            s=50,
            style=style,
            ax=ax,
            legend=False,
            label=f"{df_[column_outlines].unique()[0]} ({len(df_)})"
            if legend
            else None,
            zorder=zorder,
            **kws_scatter,
        )
        if legend:
            ax.legend(
                title=column_outlines,
                **kws_legend,
            )
    return ax


def outline_scatter(
    data,
    x,
    y,
    color="lightgray",
    linestyle=":",
    ax=None,
    test=False,
    return_data=False,
    plot=True,
    **kws_line,
):
    if ax is None:
        ax = plt.gca()
    points = data.loc[:, [x, y]].values

    from scipy.spatial import ConvexHull

    # Compute the convex hull
    hull = ConvexHull(points)
    out_pts = np.vstack([points[hull.vertices, 0], points[hull.vertices, 1]]).T

    # Plot the convex hull
    if plot:
        ax.plot(
            list(out_pts[:, 0]) + [out_pts[0, 0]],
            list(out_pts[:, 1]) + [out_pts[0, 1]],
            **{
                **dict(
                    color=color,
                    linestyle=linestyle,
                    clip_on=False,
                ),
                **kws_line,
            },
        )

        # Plot the points
        if test:
            ax.scatter(points[:, 0], points[:, 1], label="Points")
            # Optional: Fill the convex hull
            ax.fill(
                points[hull.vertices, 0],
                points[hull.vertices, 1],
                color="red",
                alpha=0.2,
                label="Hull Area",
            )

    if not return_data:
        return ax
    else:
        return pd.DataFrame(
            out_pts,
            columns=[x, y],
        )


## variance
def show_confidence_ellipse(x, y, ax, n_std=3.0, facecolor="none", **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.

    Parameters:
    ----------
    x, y : array-like, shape (n, )
        Input data.

    ax : matplotlib.axes.Axes
        The axes object to draw the ellipse into.

    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.

    **kwargs
        Forwarded to `~matplotlib.patches.Ellipse`

    Returns
    -------
    matplotlib.patches.Ellipse

    References
    ----------
    https://matplotlib.org/3.5.0/gallery/statistics/confidence_ellipse.html
    """
    from matplotlib import transforms
    from matplotlib.patches import Ellipse

    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a special case to obtain the eigenvalues of this
    # two-dimensionl dataset.
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse(
        (0, 0),
        width=ell_radius_x * 2,
        height=ell_radius_y * 2,
        facecolor=facecolor,
        **kwargs,
    )

    # Calculating the stdandard deviation of x from
    # the squareroot of the variance and multiplying
    # with the given number of standard deviations.
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    # calculating the stdandard deviation of y ...
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = (
        transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(mean_x, mean_y)
    )

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)


# heatmaps
def show_box(
    ax: plt.Axes,
    xy: tuple,
    width: float,
    height: float,
    fill: str = None,
    alpha: float = 1,
    lw: float = 1.1,
    edgecolor: str = "k",
    clip_on: bool = False,
    scale_width: float = 1,
    scale_height: float = 1,
    xoff: float = 0,
    yoff: float = 0,
    **kws,
) -> plt.Axes:
    """Highlight sections of a plot e.g. heatmap by drawing boxes.

    Args:
        xy (tuple): position of left, bottom corner of the box.
        width (float): width.
        height (float): height.
        ax (plt.Axes, optional): `plt.Axes` object. Defaults to None.
        fill (str, optional): fill the box with color. Defaults to None.
        alpha (float, optional): alpha of color. Defaults to 1.
        lw (float, optional): line width. Defaults to 1.1.
        edgecolor (str, optional): edge color. Defaults to 'k'.
        clip_on (bool, optional): clip the boxes by the axis limit. Defaults to False.
        scale_width (float, optional): scale width. Defaults to 1.
        scale_height (float, optional): scale height. Defaults to 1.
        xoff (float, optional): x-offset. Defaults to 0.
        yoff (float, optional): y-offset. Defaults to 0.

    Keyword Args:
        kws: parameters provided to the `Rectangle` function.

    Returns:
        plt.Axes: `plt.Axes` object.
    """
    from matplotlib.patches import Rectangle

    return ax.add_patch(
        Rectangle(
            xy=[xy[0] + xoff, xy[1] + yoff],
            width=width * scale_width,
            height=height * scale_height,
            fill=fill,
            alpha=alpha,
            lw=lw,
            edgecolor=edgecolor,
            clip_on=clip_on,
            **kws,
        )
    )


# color
def color_ax(ax: plt.Axes, c: str, linewidth: float = None) -> plt.Axes:
    """Color border of `plt.Axes`.

    Args:
        ax (plt.Axes): `plt.Axes` object.
        c (str): color.
        linewidth (float, optional): line width. Defaults to None.

    Returns:
        plt.Axes: `plt.Axes` object.
    """
    plt.setp(ax.spines.values(), color=c)
    if linewidth is not None:
        plt.setp(ax.spines.values(), linewidth=linewidth)
    plt.setp([ax.get_xticklines(), ax.get_yticklines()], color=c)
    return ax


# stats
def show_n_legend(
    ax,
    df1: pd.DataFrame,
    colid: str,
    colgroup: str,
    **kws,
):
    from roux.viz.ax_ import rename_legends

    replaces = {
        str(k): str(k) + "\n" + f"(n={v})"
        for k, v in df1.groupby(colgroup)[colid].nunique().items()
    }
    return rename_legends(ax, replaces=replaces, **kws)


def show_scatter_stats(
    ax: plt.Axes,
    data: pd.DataFrame,
    x,
    y,
    z,
    method: str,
    x_covar=None,
    y_covar=None,
    covar=None,
    n_min=10,
    resample: bool = False,
    show_p: bool = True,
    show_n: bool = True,
    show_n_prefix: str = "",
    prefix: str = "",
    loc=None,
    wrap=False,
    zorder: int = 5,
    verbose: bool = True,
    kws_stat={},
    kws_set_label={},
    **kws,
):
    """
    resample (bool, optional): resample data. Defaults to False.
    """
    label = prefix
    if "spearman" in method or "pearson" in method or "kendalltau" in method:
        # label,r=get_corr(data[x],data[y],
        # method=method[0],
        # outstr=True,
        # resample=resample,
        # kws_to_str=dict(
        #     show_n=show_n,
        #     show_n_prefix=show_n_prefix,
        # ),
        # verbose=verbose,
        # **kws_stat,
        # )
        from roux.stat.corr import _to_string, get_corr

        res = get_corr(
            x=x,
            y=y,
            df=data,
            method=method,
            resample=resample,
            verbose=verbose,
            x_covar=x_covar,
            y_covar=y_covar,
            covar=covar,
            n_min=n_min,
            # **kws_stat,
        )
        if res is not None and len(res) != 0:
            label += _to_string(
                res,
                show_p=show_p,
                show_n=show_n,
                show_n_prefix=show_n_prefix,
                method_suffix=False,  ## change x|y label instead
            )
            if wrap:
                label = label.replace(r"$\pm$", "\n$\\pm$")
            if (
                loc is None
                and kws_set_label.get("x") is None
                and kws_set_label.get("y") is None
            ):
                ## infer
                if res["r"] >= 0:
                    loc = 2
                elif res["r"] < 0:
                    loc = 3

    if "mlr" in method:
        from roux.stat.fit import get_mlr_2_str

        label += get_mlr_2_str(
            data.loc[
                :,
                [
                    x,
                    y,
                    z,
                ],
            ].dropna(),
            z,
            [x, y],
            **kws_stat,
        )
    kws_set_label = {
        **dict(
            zorder=zorder,
            loc=loc,
        ),
        **kws,
        **kws_set_label,
    }

    ## if no inputs provided, use the one inferred
    kws_set_label["loc"] = kws_set_label.get("loc", 0)

    if verbose:
        logging.info(kws_set_label)

    _ = set_label(
        ax=ax,
        s=label,
        **kws_set_label,
    )
    ax.stats = res
    return ax


def show_dists_stats(
    stats: dict,
    axlims: dict,
    ticklabel2position: dict,
    axis_desc: str = "y",
    axis_cont: str = "x",
    offs_pval: dict = None,
    show_p: bool = True,
    alternative: str = "two-sided",
    fmt_pval: str = "{:.2e}",
    hue: str = None,
    show_lines=True,
    show_brackets=False,  ## TODO: caps should be constants not scaled by figsize, ref: https://matplotlib.org/stable/gallery/text_labels_and_annotations/angles_on_bracket_arrows.html
    # color='k',
    test: bool = False,
    ax=None,
):
    """
    Annotates categorical plots with offset p-values and brackets.
    """
    if ax is None:
        ax = plt.gca()

    if show_p != False:
        # g: renamed d1 to stats
        stats = {
            k: pval2annot(
                stats[k],
                alternative=alternative,
                fmt=fmt_pval,
                linebreak=False,
            )
            for k in stats
        }
    else:
        stats = {}

    if offs_pval is None:
        offs_pval = {}
    offs_pval = {"x": 0, "y": 0, **offs_pval}

    if show_lines:
        offs_lines = offs_pval.copy()
        offs_pval[axis_cont] += -0.01 * (axlims[axis_cont]["len"])

    # g: renamed d1 to stats
    if hue is None and (len(stats) == 1 or show_p == "paired"):
        offs_pval[axis_desc] += -0.5

    if test:
        logging.info(offs_pval)

    # g: renamed d1 to stats
    if isinstance(stats, dict):
        if test:
            # g: logging.info typically expects a single message string;
            # left as-is to preserve your exact snippet structure.
            logging.info(stats, ticklabel2position, axlims)

        # g: 1. Identify the Reference Category
        ref_cats = list(set(ticklabel2position.keys()) - set(stats.keys()))
        ref_pos = ticklabel2position[ref_cats[0]] if ref_cats else 0

        # g: sort stats by distance from reference position to draw shorter (inner) brackets first
        stats_sorted = sorted(
            stats.items(), key=lambda item: abs(ticklabel2position[item[0]] - ref_pos)
        )
        show_lines = show_lines and len(ticklabel2position) > 2

        for i, (k, s) in enumerate(stats_sorted):
            # g: 2. Determine Staggered Offsets
            # g: Use 5% of the continuous axis length as a staggered step to prevent overlapping lines
            offset = i * (axlims[axis_cont]["len"] * 0.02)

            # g: 3. Calculate Line Coordinates
            target_pos = ticklabel2position[k]
            current_max = axlims[axis_cont]["max"] + offs_lines[axis_cont] + offset

            if axis_cont == "x":
                x_coords = [current_max, current_max]
                y_coords = [ref_pos, target_pos]
            else:
                x_coords = [ref_pos, target_pos]
                y_coords = [current_max, current_max]

            if show_lines:
                # g: 4. Draw the Bracket (Main Line + Caps)
                # g: define cap length as 2% of the continuous axis length
                cap_len = axlims[axis_cont]["len"] * 0.02

                # g: main line
                ax.plot(x_coords, y_coords, color="k", lw=1.0, clip_on=False)

                if show_brackets:
                    # g: draw inward pointing caps and define text alignment based on orientation
                    if axis_cont == "x":
                        ax.plot(
                            [current_max, current_max - cap_len],
                            [ref_pos, ref_pos],
                            color="k",
                            lw=1.0,
                        )
                        ax.plot(
                            [current_max, current_max - cap_len],
                            [target_pos, target_pos],
                            color="k",
                            lw=1.0,
                        )
                        text_va = "center"
                        text_ha = "left"  # g: outside the bracket to the right
                        text_pad = axlims[axis_cont]["len"] * 0.01
                    else:
                        ax.plot(
                            [ref_pos, ref_pos],
                            [current_max, current_max - cap_len],
                            color="k",
                            lw=1.0,
                        )
                        ax.plot(
                            [target_pos, target_pos],
                            [current_max, current_max - cap_len],
                            color="k",
                            lw=1.0,
                        )
                        text_va = "bottom"  # g: outside the bracket on top
                        text_ha = "center"
                        text_pad = axlims[axis_cont]["len"] * 0.01
                sns.despine()
            # g: 5. Align Text to Midpoint
            mid_pos = (ref_pos + target_pos) / 2.0

            ax.text(
                **{
                    # axis_cont: current_max + text_pad,
                    # axis_desc: mid_pos + offs_pval[axis_desc],
                    axis_cont: axlims[axis_cont]["max"]
                    + offs_pval[
                        axis_cont
                    ],  # +((axlims[axis_cont]['len']*offx_pval) if axis_desc=='y' else 0),
                    axis_desc: ticklabel2position[k] + offs_pval[axis_desc],
                },
                s=s,
                # va=text_va,
                # ha=text_ha,
                va="center" if axis_desc == "y" else "top",
                ha="right" if axis_desc == "y" else "center",
                zorder=5,
            )

    return ax


def show_stats_by_sides(
    df_stats,  ## contains column with ticklabel
    col_mid,  ## [left,mid,rt],
    col_left,  ## [left,mid,rt],
    col_right,  ## [left,mid,rt],
    ax=None,
    x_center=None,
):
    """
    Show stats on the left, middle and right sides of the y ticklabels.

    Parameters:
        x_center (float): x position of the middle column; by default, the middle of the x limits.
    """
    if ax is None:
        ax = plt.gca()
    from roux.viz.ax_ import get_ticklabel_position

    df_stats = (
        pd.Series(get_ticklabel_position(ax, axis="y"))
        .to_frame("y")
        .reset_index()
        .assign(
            label=lambda df: df["index"].str.split("\\n", expand=True)[0],
        )
        .merge(
            df_stats,
            # pd.DataFrame(kws_plot['stats']).T,
            left_on="label",
            # right_index=True,
            # validate='1:1',
        )
    )
    if col_mid is not None:
        if x_center is None:
            x_center = np.mean(ax.get_xlim())
        ## center e.g. pvals
        (
            df_stats.apply(
                lambda x: ax.text(x_center, x["y"], x[col_mid], va="top", ha="center"),
                axis=1,
            )
        )
    ## left counts
    if col_left is not None:
        (
            df_stats.apply(
                lambda x: ax.text(
                    ax.get_xlim()[0] + 0.01,
                    x["y"] + 0.2,
                    x[col_left],
                    va="top",
                    ha="left",
                ),
                axis=1,
            )
        )
    ## rght counts
    if col_right is not None:
        (
            df_stats.apply(
                lambda x: ax.text(
                    ax.get_xlim()[1] - 0.01,
                    x["y"] + 0.2,
                    x[col_right],
                    va="top",
                    ha="right",
                ),
                axis=1,
            )
        )
    return ax


def show_crosstab_stats(
    stat=None,
    pval=None,
    data: pd.DataFrame = None,
    cols: list = None,
    order_x=None,
    order_y=None,
    method: str = None,
    alpha: float = 0.05,
    show_stat=True,
    show_pval=True,
    linebreak: bool = False,
    loc: str = None,
    xoff: float = 0,
    yoff: float = 0,
    ax: plt.Axes = None,
    kws_stats={},
    **kws_set_label,
) -> plt.Axes:
    """Annotate a confusion matrix.

    Args:
        data (pd.DataFrame): input data.
        cols (list): list of columns with the categories.
        method (str, optional): method used to calculate the statistical significance.
        alpha (float, optional): alpha for the stats. Defaults to 0.05.
        loc (str, optional): location. Over-rides kws_set_label. Defaults to None.
        xoff (float, optional): x offset. Defaults to 0.
        yoff (float, optional): y offset. Defaults to 0.
        ax (plt.Axes, optional): `plt.Axes` object. Defaults to None.

    Keyword Args:
        kws_set_label: keyword parameters provided to `set_label`.

    Returns:
        plt.Axes: `plt.Axes` object.
    """
    if ax is None:
        ax = plt.gca()

    ## given stats: no table (the same keys as the result of compare_classes)
    res = dict(stat=stat, P=pval, table=None)
    if stat is None and pval is None:
        from roux.stat.diff import compare_classes

        res = compare_classes(
            x=data[cols[0]] if cols is not None else None,
            y=data[cols[1]] if cols is not None else None,
            order_x=order_x,
            order_y=order_y,
            method=method,
            data=data,
            **kws_stats,
        )

        stat = res.get("stat")
        pval = res.get("P")
        logging.info(f"stat={stat},pval={pval}")

    table = res.get("table")
    if (table is not None and table.shape != (2, 2)) or method == "chi2":
        stat_label = r"${\chi}^2$"
    else:
        stat_label = "OR"

    if "x" not in kws_set_label and "y" not in kws_set_label:
        if loc == "bottom":
            kws_set_label = {
                **dict(
                    x=0.5 + xoff,
                    y=-0.2 + yoff,
                    ha="center",
                    va="center",
                ),
                **kws_set_label,
            }
        elif loc == "right":
            kws_set_label = {
                **dict(
                    x=1 + xoff,
                    y=0 + yoff,
                    ha="left",
                    va="bottom",
                ),
                **kws_set_label,
            }
        elif loc == "center":
            kws_set_label = {
                **dict(
                    x=0.5 + xoff,
                    y=0.5 + yoff,
                    ha="center",
                    va="center",
                ),
                **kws_set_label,
            }
        else:
            raise ValueError(loc)

    from roux.viz.ax_ import set_label

    set_label(
        s=(f"{stat_label}={stat:.1f}" if show_stat else "")
        + (", " if show_stat and not linebreak else "\n")
        + (
            pval2annot(
                pval, alternative="two-sided", alpha=alpha, fmt=None, linebreak=False
            )
            if show_pval
            else ""
        ),
        ax=ax,
        **kws_set_label,
    )
    if getattr(ax, "stats", None) is not None:
        logging.warning("overwritten ax.stats")
    ax.stats = res

    return {
        **res,
        **dict(
            ax=ax,
        ),
    }


def show_confusion_matrix_stats(
    df_: pd.DataFrame, ax: plt.Axes = None, off: float = 0.5
) -> plt.Axes:
    """Annotate a confusion matrix.

    Args:
        df_ (pd.DataFrame): input data.
        ax (plt.Axes, optional): `plt.Axes` object. Defaults to None.
        off (float, optional): offset. Defaults to 0.5.

    Returns:
        plt.Axes: `plt.Axes` object.
    """
    from roux.stat.binary import get_stats_confusion_matrix

    df1 = get_stats_confusion_matrix(df_)
    df2 = pd.DataFrame(
        {
            "TP": [0, 0],
            "TN": [1, 1],
            "FP": [0, 1],
            "FN": [1, 0],
            "TPR": [0, 2],
            "TNR": [1, 2],
            "PPV": [2, 0],
            "NPV": [2, 1],
            "FPR": [1, 3],
            "FNR": [0, 3],
            "FDR": [3, 0],
            "ACC": [2, 2],
        },
        index=["x", "y"],
    ).T
    df2.index.name = "variable"
    df2 = df2.reset_index()
    df3 = df1.merge(df2, on="variable", how="inner", validate="1:1")

    _ = df3.loc[(df3["variable"].isin(["TP", "TN", "FP", "FN"])), :].apply(
        lambda x: ax.text(
            x["x"] + off,
            x["y"] + (off * 2),
            #                               f"{x['variable']}\n{x['value']:.0f}",
            x["variable"],
            #                               f"({x['T|F']+x['P|N']})",
            ha="center",
            va="bottom",
        ),
        axis=1,
    )
    _ = df3.loc[~(df3["variable"].isin(["TP", "TN", "FP", "FN"])), :].apply(
        lambda x: ax.text(
            x["x"] + off,
            x["y"] + (off * 2),
            f"{x['variable']}\n{x['value']:.2f}",
            #                               f"({x['T|F']+x['P|N']})",
            ha="center",
            va="bottom",
        ),
        axis=1,
    )
    return ax


def show_means(
    ax=None,
    meanprops=None,
    orient=None,
    data=None,
    x=None,
    y=None,
    alpha=0.5,
):
    """
    Overlays a diamond marker with a mu symbol on top of barplot patches.
    Matches the behavior of showmeans=True in plot_dists.
    """

    if ax is None:
        ax = plt.gca()
    if meanprops is None:
        meanprops = {}

    # Infer orient from dtypes if orient is None
    if orient is None:
        if data is not None and x is not None and y is not None:
            if data[y].dtype not in [int, float]:
                # y is categorical, values on x-axis → horizontal
                orient = "h"
            else:
                # y is numeric, values on y-axis → vertical
                orient = "v"
        else:
            # fallback to vertical if no dataframe info provided
            orient = "v"

    for p in ax.patches:
        if orient == "h":
            val = p.get_width()
            pos = p.get_y() + p.get_height() / 2
            x_, y_ = val, pos
        else:
            val = p.get_height()
            pos = p.get_x() + p.get_width() / 2
            x_, y_ = pos, val

        # if np.isnan(val) or val == 0:
        #     continue
        # if val == 0:
        # print(p,x_, y_)
        # if y_ ==0:
        # middle
        # continue

        # Diamond marker (matches sns.pointplot in plot_dists)
        ax.plot(
            x_,
            y_,
            marker="D",
            markerfacecolor=meanprops.get(
                "markerfacecolor",
                # get_colors_default()[0]
                p.get_facecolor(),
            ),
            markeredgecolor=meanprops.get("markeredgecolor", "none"),
            markersize=float(meanprops.get("markersize", 15)),
            alpha=alpha,
            markeredgewidth=0,
            clip_on=False,
            linestyle="None",
        )

        # Mu marker on top (matches meanprops in plot_dists box plot)
        ax.plot(
            x_,
            y_,
            marker=r"$\mu$",
            markerfacecolor=meanprops.get("mu_color", "black"),
            markeredgecolor="none",
            markersize=10,
            clip_on=False,
            linestyle="None",
        )
        # break
    return ax


# # logo
# def get_logo_ax(
#     ax: plt.Axes,
#     size: float=0.5,
#     bbox_to_anchor: list=None,
#     loc: str=1,
#     axes_kwargs: dict={'zorder':-1},
#     ) -> plt.Axes:
#     """Get `plt.Axes` for placing the logo.

#     Args:
#         ax (plt.Axes): `plt.Axes` object.
#         size (float, optional): size of the subplot. Defaults to 0.5.
#         bbox_to_anchor (list, optional): location. Defaults to None.
#         loc (str, optional): location. Defaults to 1.
#         axes_kwargs (_type_, optional): parameters provided to `inset_axes`. Defaults to {'zorder':-1}.

#     Returns:
#         plt.Axes: `plt.Axes` object.
#     """
#     from mpl_toolkits.axes_grid1.inset_locator import inset_axes
#     width, height,aspect_ratio=get_subplot_dimentions(ax)
#     axins = inset_axes(ax,
#                        width=size, height=size,
#                        bbox_to_anchor=[1,1,0,size/(height)] if bbox_to_anchor is None else bbox_to_anchor,
#                        bbox_transform=ax.transAxes,
#                        loc=loc,
#                        borderpad=0,
#                       axes_kwargs=axes_kwargs)
#     return axins

# def set_logo(
#     imp: str,
#     ax: plt.Axes,
#     size: float=0.5,
#     bbox_to_anchor: list=None,
#     loc: str=1,
#     axes_kwargs: dict={'zorder':-1},
#     params_imshow: dict={'aspect':'auto','alpha':1,
#     #                             'zorder':1,
#     'interpolation':'catrom'},
#     height=1,
#     width=1,
#     aspect_ratio=1,
#     test: bool=False,
#     force: bool=False
#     ) -> plt.Axes:
#     """Set logo.

#     Args:
#         imp (str): path to the logo file.
#         ax (plt.Axes): `plt.Axes` object.
#         size (float, optional): size of the subplot. Defaults to 0.5.
#         bbox_to_anchor (list, optional): location. Defaults to None.
#         loc (str, optional): location. Defaults to 1.
#         axes_kwargs (_type_, optional): parameters provided to `inset_axes`. Defaults to {'zorder':-1}.
#         params_imshow (_type_, optional): parameters provided to the `imshow` function. Defaults to {'aspect':'auto','alpha':1, 'interpolation':'catrom'}.
#         test (bool, optional): test mode. Defaults to False.
#         force (bool, optional): overwrite file. Defaults to False.

#     Returns:
#         plt.Axes: `plt.Axes` object.
#     """
#     from pathlib import Path
#     from roux.lib.figs.convert import vector2raster
#     if isinstance(imp,str):
#         if imp.splitext(' ')[1]=='.svg':
#             pngp=vector2raster(imp,force=force)
#         else:
#             pngp=imp
#         if not Path(pngp).exists():
#             logging.error(f'{pngp} not found')
#             return
#         im = plt.imread(pngp)
#     elif isinstance(imp,np.ndarray):
#         im = imp
#     else:
#         logging.warning('imp should be path or image')
#         return
#     axins=get_logo_ax(ax,size=size,bbox_to_anchor=bbox_to_anchor,loc=loc,
#              axes_kwargs=axes_kwargs,)
#     axins.imshow(im, **params_imshow)
#     if not test:
#         axins.set(**{'xticks':[],'yticks':[],'xlabel':'','ylabel':''})
#         axins.margins(0)
#         axins.axis('off')
#         axins.set_axis_off()
#     else:
#         print(width, height,aspect_ratio,size/(height*2))
#     return axins


# multiple subplots
def set_suptitle(
    axs,
    title,
    offy=0,
    **kws_text,
):
    """
    Combined title for a list of subplots.

    """
    a1 = np.vstack(np.array(ax.get_position()) for ax in axs)
    return plt.text(
        x=np.mean([np.min(a1[:, 0]), np.max(a1[:, 0])]),
        # y=np.mean([np.min(a1[:,1]),np.max(a1[:,1])]),
        y=np.max(a1[:, 1]) + offy,
        s=title,
        ha="center",
        # fontdict=dict(fontsize=15),
        transform=plt.gcf().transFigure,
        **kws_text,
    )
