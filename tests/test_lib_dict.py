"""`roux.lib.dict.get_stats_dict`: the stats of a plot (`ax.stats`) as a nested dict."""

import pandas as pd
import pytest

from roux.lib.dict import flatten_dict, get_stats_dict


def _crosstab():
    ## as set in ax.stats by roux.viz.annot.show_crosstab_stats (compare_classes' table)
    return pd.DataFrame(
        {r"$\leqslant$0.5": [6849, 3001], r"$>$0.5": [1509, 702]},
        index=pd.Index([False, True], name="is_x"),
    )


def test_stats_dict_crosstab():
    d = get_stats_dict({"stat": 1.2, "P": 0.01, "table": _crosstab()})
    assert d["table"] == {
        "False": {r"$\leqslant$0.5": 6849, r"$>$0.5": 1509},
        "True": {r"$\leqslant$0.5": 3001, r"$>$0.5": 702},
    }
    ## the flat keys: cleaned by flatten_dict
    assert flatten_dict(d, sep=":") == {
        "stat": 1.2,
        "P": 0.01,
        "table:False:_leqslant_0.5": 6849,
        "table:False:_gt_0.5": 1509,
        "table:True:_leqslant_0.5": 3001,
        "table:True:_gt_0.5": 702,
    }
    ## an unnamed but not integer index too
    assert get_stats_dict(_crosstab().rename_axis(None))["True"][r"$>$0.5"] == 702


def test_stats_dict_index_dropped():
    ## text id columns: as before, whatever the index
    df = pd.DataFrame({"y": ["a\n(10)", "b"], "subset1": "x", "P": [0.1, 0.2]})
    expected = {"a": {"subset1": "x", "P": 0.1}, "b": {"subset1": "x", "P": 0.2}}
    assert get_stats_dict(df) == expected
    assert get_stats_dict(df.set_index(pd.Index(["i", "j"], name="k"))) == expected
    ## an unnamed integer index (e.g. a subset of rows): dropped
    with pytest.raises(ValueError, match="rows not identifiable"):
        get_stats_dict(pd.DataFrame({"P": [0.1, 0.2]}, index=[3, 7]))
    assert get_stats_dict(pd.DataFrame({"P": [0.1]}, index=[3])) == {"P": 0.1}
