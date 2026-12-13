"""For processing strings."""

import logging
import re


def capitalize_first(s):
    """Capitalize the first letter and append the rest of the string"""
    if not s:
        return s
    return s[0].upper() + s[1:]


# convert
def substitution(s, i, replaceby):
    """Substitute character in a string.

    Parameters:
        s (string): string.
        i (int): location.
        replaceby (string): character to substitute with.

    Returns:
        s (string): output string.
    """
    l = list(s)
    l[i] = replaceby
    return "".join(l)


# alias
replacebyposition = substitution


def replace_many(
    s: str,
    replaces: dict = None,
    replacewith: str = "",
    errors="raise",
    ignore: bool = False,
    use_template=True,
    **kws_subs,
):
    """Rename by replacing sub-strings.

    Parameters:
        s (str): input string.
        replaces (dict|list): from->to format or list containing substrings to remove.
        replacewith (str): replace to in case `replaces` is a list.
        ignore (bool): if True, not validate the successful replacements.

    Returns:
        s (DataFrame): output dataframe.
    """
    if ignore == True:
        errors = None
        logging.warning("use errors=None instead")

    s_ = s
    if "${" in s and use_template:
        from string import Template

        s = getattr(
            Template(s),
            ("" if errors == "raise" else "safe_") + "substitute",
        )(**kws_subs)
        if errors == "raise":
            assert "${" not in s, s
    else:
        assert replaces is not None

        if isinstance(replaces, list):
            replaces = {k: replacewith for k in replaces}
        if isinstance(replaces, dict):
            if len(replaces) == 0:
                return s
            for k in replaces:
                s = s.replace(k, replaces[k])
        else:
            import inspect

            if inspect.isfunction(replaces):
                s = replaces(s_)
            else:
                raise ValueError(replaces)
    if errors == "raise":
        assert s != s_, (s, s_)
    return s


# alias
replacemany = replace_many


## the symbols named in `label_to_name` (between underscores): latex commands and characters
_LABEL_COMMANDS = {
    "geq": "ge",
    "ge": "ge",
    "leq": "le",
    "le": "le",
    "gt": "gt",
    "lt": "lt",
    "pm": "pm",
    "times": "x",
}
_LABEL_CHARS = {"≥": "ge", "≤": "le", ">": "gt", "<": "lt", "±": "pm", "%": "pct"}
## the latex commands that only format their argument: dropped (their argument kept)
_LABEL_FORMATS = {
    "mathit",
    "mathrm",
    "mathbf",
    "mathsf",
    "mathtt",
    "mathcal",
    "textit",
    "textbf",
    "textrm",
    "text",
    "it",
    "bf",
    "rm",
}


def label_to_name(label: str) -> str:
    """
    A text label (e.g. of a figure, a panel or a plot) cleaned into a name (e.g. of a file or a folder): the latex
    stripped, the comparison and a few other symbols named, lowercase, the other characters but letters and digits `_`
    (once, none at the ends).

    Parameters:
        label (str): the label, with latex (`$...$`) or not.

    Returns:
        name (str): `[a-z0-9_]+`; a label without letters or digits: an error.

    Examples:
        >>> label_to_name("Pancancer survey")
        'pancancer_survey'
        >>> label_to_name(r"$\\mathit{UGT2A1}$ expression")
        'ugt2a1_expression'
        >>> label_to_name("Fraction $>$0.5")
        'fraction_gt_0_5'
        >>> label_to_name(r"$\\Delta$PSI ($\\geq$10%)")
        'delta_psi_ge_10_pct'
    """
    s = re.sub(
        r"\\([A-Za-z]+)",
        ## the formatting commands dropped, the symbols named, the others: their names (e.g. `\Delta` -> delta)
        lambda m: (
            " "
            if m.group(1) in _LABEL_FORMATS
            else f" {_LABEL_COMMANDS.get(m.group(1), m.group(1))} "
        ),
        str(label),
    )
    for k, v in _LABEL_CHARS.items():
        s = s.replace(k, f" {v} ")
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    if not s:
        raise ValueError(f"label {label!r}: no letters or digits for a name")
    return s


def to_norm_str(s, replacewith="_"):
    import re

    s = re.sub(r"[^\w]", replacewith, s).replace("+", replacewith).strip(replacewith)
    s = re.sub(r"(_)\1+", r"\1", s)  # remove multiple _'s
    return s


def filter_list(
    l: list,
    patterns: list,
    kind="out",
) -> list:
    """
    Filter a list of strings.

    Args:
        l (list): list of strings.
        patterns (list): list of regex patterns. patterns are applied after stripping the whitespaces.

    Returns:
        (list) list of filtered strings.
    """
    if isinstance(patterns, str):
        patterns = [patterns]
    filtered_lines = []
    for line in l:
        include = kind == "out"
        for p in patterns:
            if re.compile(p).match(line.strip()):
                include = not include
                break
        if include:
            filtered_lines.append(line)
    return filtered_lines


## conversions
def tuple2str(tup, sep=" "):
    """Join tuple items.

    Parameters:
        tup (tuple|list): input tuple/list.
        sep (str): separator between the items.

    Returns:
        s (str): output string.
    """
    if isinstance(tup, tuple):
        tup = [str(s) for s in tup if not s == ""]
        if len(tup) != 1:
            tup = sep.join(list(tup))
        else:
            tup = tup[0]
    elif not isinstance(tup, str):
        logging.error("tup is not str either")
    return tup


# def normalisestr(s,):
#     """Normalise string.

#     Parameters:
#         s (string): input string.

#     Returns:
#         s (string): output string.
#     """
#     if not isinstance(s,str):
#         s=s.decode("utf-8")
#     import re
#     return re.sub('\W+','', s.lower()).replace('_','')


def linebreaker(
    text,
    width=None,
    break_pt=None,
    sep="\n",
    **kws,
):
    """Insert `newline`s within a string.

    Parameters:
        text (str): string.
        width (int): insert `newline` at this interval.
        sep (string): separator to split the sub-strings.

    Returns:
        s (string): output string.

    References:
        1. `textwrap`: https://docs.python.org/3/library/textwrap.html
    """
    if width is None and break_pt is not None:
        width = break_pt
    import textwrap

    return sep.join(
        textwrap.wrap(
            text,
            width,
            **kws,
        )
    )
    # if len(i)>break_pt:
    #     i_words=i.split(sep)
    #     i_out=''
    #     line_len=0
    #     for w in i_words:
    #         line_len+=len(w)+1
    #         if i_words.index(w)==0:
    #             i_out=w
    #         elif line_len>break_pt:
    #             line_len=0
    #             i_out="%s\n%s" % (i_out,w)
    #         else:
    #             i_out="%s %s" % (i_out,w)
    #     return i_out
    # else:
    #     return i


# find
def findall(s, ss, outends=False, outstrs=False, suffixlen=0):
    """Find the substrings or their locations in a string.

    Parameters:
        s (string): input string.
        ss (string): substring.
        outends (bool): output end positions.
        outstrs (bool): output strings.
        suffixlen (int): length of the suffix.

    Returns:
        l (list): output list.
    """
    import re

    finds = list(re.finditer(ss, s))
    if outends or outstrs:
        locs = [(a.start(), a.end()) for a in finds]
        if not outstrs:
            return locs
        else:
            return [s[l[0] : l[1] + suffixlen] for l in locs]
    else:
        return [a.start() for a in finds]


def get_fills(
    s,
    marks=None,
    leftoff=0,
    rightoff=0,
    leftmarker=None,  # 2bd
    rightmarker=None,  # 2bd
) -> list:
    """Get the substrings flanked with markers from a string.

    Parameters:
        s (str): input string.
        leftmarker (str): marker on the left.
        rightmarker (str): marker on the right.
        leftoff (int): offset on the left.
        rightoff (int): offset on the right.

    Returns:
        l (list): list of substrings.
    """
    if leftmarker and rightmarker:
        marks = [leftmarker, rightmarker]

    if isinstance(marks, str):
        marks = [marks, marks]

    if leftoff == 0 and rightoff == 0:
        # This regex pattern finds all substrings that start with ` and end with `.
        # The parentheses `()` create a capturing group for the content inside.
        # The `+?` makes the match non-greedy, ensuring it stops at the first closing backtick.
        # re.findall returns a list of all non-overlapping matches
        return re.findall(
            re.escape(marks[0]) + r"(.+?)" + re.escape(marks[1]),
            s,
        )
    else:
        filers = []
        for ini, end in zip(
            findall(s, marks[0], outends=False), findall(s, marks[1], outends=False)
        ):
            filers.append(s[ini + 1 + leftoff : end + rightoff])
        return filers


###
def mark_substrings(
    s,
    ss,
    leftmarker="(",
    rightmarker=")",
) -> str:
    """Mark sub-string/s in a string.

    Parameters:
        s (str): input string.
        ss (str): substring.
        leftmarker (str): marker on the left.
        rightmarker (str): marker on the right.

    Returns:
        s (str): string.
    """
    pos = s.find(ss)
    return f"{s[:pos]}{leftmarker}{s[pos : pos + len(ss)]}{rightmarker}"


def get_bracket(
    s,
    leftmarker="(",
    righttmarker=")",
) -> str:
    """Get bracketed substrings.

    Parameters:
        s (string): string.
        leftmarker (str): marker on the left.
        rightmarker (str): marker on the right.

    Returns:
        s (str): string.

    TODOs:
        1. Use `get_fills`.
    """
    #     import re
    #     re.search(r'{l}(.*?){r}', s).group(1)
    if leftmarker in s and righttmarker in s:
        if leftmarker != righttmarker:
            return s[s.find(leftmarker) + 1 : s.find(righttmarker)]
        else:
            import re

            pattern = re.escape(leftmarker) + r"(.*?)" + re.escape(righttmarker)
            match = re.search(pattern, s)
            return match.group(1) if match else None
    else:
        return ""


def remove_brackets(text: str, verbose=False) -> str:
    """
    Removes all substrings enclosed in (), [], or {} from a string.
    """
    # g: count the total number of bracket characters in the string
    bracket_count = sum(text.count(b) for b in "()[]{}")

    # g: skip removal if more than 2 bracket characters are observed
    if bracket_count > 2:
        if verbose:
            logging.warning(f"bracket_count > 2 in: {text}")
        return text

    # g: match parentheses, square brackets, and curly braces along with their internal contents
    pattern = r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}"

    # g: substitute matches with an empty string
    cleaned = re.sub(pattern, "", text)

    # g: collapse multiple spaces into a single space and strip edges
    return re.sub(r"\s+", " ", cleaned).strip()


## split
def align(
    s1: str,
    s2: str,
    prefix: bool = False,
    suffix: bool = False,
    common: bool = True,
) -> list:
    """Align strings.

    Parameters:
        s1 (str): string #1.
        s2 (str): string #2.
        prefix (str): prefix.
        suffix (str): suffix.
        common (str): common substring.

    Returns:
        l (list): output list.

    Notes:
        1. Code to test:
            [
            get_prefix(source,target,common=False),
            get_prefix(source,target,common=True),
            get_suffix(source,target,common=False),
            get_suffix(source,target,common=True),]
    """

    for i, t in enumerate(zip(list(s1), list(s2))):
        if t[0] != t[1]:
            break
    if common:
        return [s1[:i], s2[:i]] if prefix else [s1[i + 1 :], s2[i + 1 :]]
    else:
        return [s1[: i + 1], s2[: i + 1]] if prefix else [s1[i:], s2[i:]]


from roux.lib.set import unique_str


def _get_prefix(
    s1: str,
    s2: str,
    common: bool = True,
    clean: bool = True,
) -> str:
    """Get the prefix of the strings

    Parameters:
        s1 (str): 1st string.
        s2 (str): 2nd string.
        common (bool): get the common prefix (default:True).
        clean (bool): clean the leading and trailing whitespaces (default:True).

    Returns:
        s (str): prefix.
    """
    l1 = align(s1, s2, prefix=True, common=common)
    if not common:
        return l1
    else:
        s3 = unique_str(l1)
        if not clean:
            return s3
        else:
            return s3.strip().rsplit(" ", 1)[0]


def get_prefix(
    s1,
    s2: str = None,
    common: bool = True,
    clean: bool = True,
) -> str:
    """Get the prefix of the strings

    Parameters:
        s1 (str|list): 1st string.
        s2 (str): 2nd string (default:None).
        common (bool): get the common prefix (default:True).
        clean (bool): clean the leading and trailing whitespaces (default:True).

    Returns:
        s (str): prefix.
    """
    from functools import reduce

    return reduce(
        lambda x, y: _get_prefix(x, y, common=common, clean=clean),
        [s1, s2] if isinstance(s1, str) else s1,
    )


def _get_suffix(
    s1: str,
    s2: str,
    common: bool = True,
    clean: bool = True,
) -> str:
    """Get the suffix of the strings

    Parameters:
        s1 (str): 1st string.
        s2 (str): 2nd string.
        common (bool): get the common prefix (default:True).
        clean (bool): clean the leading and trailing whitespaces (default:True).

    Returns:
        s (str): suffix.
    """
    l1 = align(s1, s2, suffix=True, common=common)
    if not common:
        if not clean:
            return l1
        else:
            split_pos = (max([s.count(" ") for s in l1]) + 1) * -1
            return [" ".join(s.split(" ")[split_pos:]) for s in [s1, s2]]
    else:
        s3 = unique_str(l1)
        if not clean:
            return s3
        else:
            return s3.strip()  # .rsplit(' ', 1)[0]


def get_suffix(
    s1,
    s2: str = None,
    common: bool = True,
    clean: bool = True,
) -> str:
    """Get the suffix of the strings

    Parameters:
        s1 (str|list): 1st string.
        s2 (str): 2nd string (default:None).
        common (bool): get the common prefix (default:True).
        clean (bool): clean the leading and trailing whitespaces (default:True).

    Returns:
        s (str): prefix.
    """
    from functools import reduce

    return reduce(
        lambda x, y: _get_suffix(x, y, common=common, clean=clean),
        [s1, s2] if isinstance(s1, str) else s1,
    )


def get_fix(
    s1: str,
    s2: str,
    **kws: dict,
) -> str:
    """Infer common prefix or suffix.

    Parameters:
        s1 (str): 1st string.
        s2 (str): 2nd string.

    Keyword parameters:
        kws: parameters provided to the `get_prefix` and `get_suffix` functions.

    Returns:
        s (str): prefix or suffix.
    """
    s3 = get_prefix(s1, s2, **kws)
    s4 = get_suffix(s1, s2, **kws)
    return s3 if len(s3) >= len(s4) else s4


def removesuffix(
    s1: str,
    suffix: str,
) -> str:
    """Remove suffix.

    Paramters:
        s1 (str): input string.
        suffix (str): suffix.

    Returns:
        s1 (str): string without the suffix.

    TODOs:
        1. Deprecate in py>39 use .removesuffix() instead.
    """
    if s1.endswith(suffix):
        return s1[: s1.rfind(suffix)]
    else:
        return s1


# dict
# def str2dict(s): return dict(item.split("=") for item in s.split(";"))
def str2dict(
    s: str,
    reversible: bool = True,
    sep: str = ";",
    sep_equal: str = "=",
) -> dict:
    """String to dictionary.

    Parameters:
        s (str): string.
        sep (str): separator between entries (default:';').
        sep_equal (str): separator between the keys and the values (default:'=').

    Returns:
        d (dict): dictionary.

    References:
        1. https://stackoverflow.com/a/186873/3521099
    """
    if reversible:
        import json

        return json.loads(s)
    else:
        ## for dictionaries containing strings only. for url-like strings e.g. a=b;c=d;
        return dict(item.split(sep_equal) for item in s.split(sep))


def dict2str(
    d1: dict,
    reversible: bool = True,
    sep: str = ";",
    sep_equal: str = "=",
) -> str:
    """Dictionary to string.

    Parameters:
        d (dict): dictionary.
        sep (str): separator between entries (default:';').
        sep_equal (str): separator between the keys and the values (default:'=').
        reversible (str): use json
    Returns:
        s (str): string.
    """
    if reversible:
        import json

        return json.dumps(d1, sort_keys=True)
    else:
        ## used for encoding file paths
        return sep.join([sep_equal.join([k, str(v)]) for k, v in d1.items()])


def str2num(s: str) -> float:
    """String to number.

    Parameters:
        s (str): string.

    Returns:
        i (int): number.
    """
    import re

    s1 = " ".join(re.findall("[a-zA-Z]+", s))
    assert len(s1) == 1, f"len({s1})!=1"
    assert s1 == s[-1], "not at the end"
    i1 = " ".join(re.findall("[0-9]+", s))
    assert len(s) == len(s1) + len(i1), "do not add up"
    return int(
        int(i1) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}[s1]
    )


def num2str(
    num: float,
    magnitude: bool = False,
    coff: float = 10000,
    decimals: int = 0,
) -> str:
    """Number to string.

    Parameters:
        num (int): number.
        magnitude (bool): use magnitudes (default:False).
        coff (int): cutoff (default:10000).
        decimals (int): decimal points (default:0).

    Returns:
        s (str): string.

    TODOs
        1. ~ if magnitude else not
    """
    if not magnitude:
        return f"{num:.1e}" if num > coff else f"{num}"
    else:
        magnitude = 0
        while abs(num) >= 1000:
            magnitude += 1
            num /= 1000.0
        # add more suffixes if you need them
        if decimals == 0:
            #             return '%.0f%s' % (num, ['', 'K', 'M', 'G', 'T', 'P'][magnitude])
            return "%.0f%s" % (num, ["", "K", "M", "G", "T", "P"][magnitude])
        elif decimals == 1:
            #             return ('%.1f%s' % (num, ['', 'K', 'M', 'G', 'T', 'P'][magnitude])).replace('.0','')
            return ("%.1f%s" % (num, ["", "K", "M", "G", "T", "P"][magnitude])).replace(
                ".0", ""
            )


def format_number(x: float) -> str:
    """Number to a short string, by its magnitude e.g. for the numbers quoted in a text.

    Parameters:
        x (float): number.

    Returns:
        s (str): string.

    Examples:
        >>> [format_number(x) for x in [2e-8, 0.002367, -0.236773, 562.0, 23677299.0, 3.92e-219]]
        ['2e-8', '0.002', '-0.24', '562', '23.7e6', '3e-219']

    Notes:
        - integers: as they are; >= 1e6: in millions, with 1 decimal (`23.7e6`).
        - < 1e-10: the leading digit and the exponent (`3e-219`).
        - < 1e-4: 1 significant digit (`1e-7`).
        - < 0.01: up to 3 decimals; else up to 2 decimals (trailing zeros dropped).
    """
    _abs_x = abs(x)
    if _abs_x >= 1e6:
        return f"{x / 1e6:.1f}e6".replace(".0e6", "e6")
    if float(x).is_integer():
        return str(int(x))
    if _abs_x < 1e-10:
        _base, _exp = f"{x:e}".split("e")
        return f"{_base.split('.')[0]}e{int(_exp)}"
    elif _abs_x < 1e-4:
        return f"{x:.1g}".replace("e-0", "e-").replace("e+0", "e+")
    elif _abs_x < 0.01:
        return f"{x:.3f}".rstrip("0").rstrip(".")
    else:
        return f"{x:.2f}".rstrip("0").rstrip(".")


def type_str(s):
    """
    Usage:
        CLI
    Examples:
        Numbers as strings e.g. '1.2' to 1.2
    """

    if not isinstance(s, str):
        return s
    try:
        # Try converting to an integer
        result = int(s)
    except ValueError:
        try:
            # Try converting to a float
            result = float(s)
        except ValueError:
            # If it cannot be converted to a number, keep it as is
            if s == "True":
                result = True
            elif s == "False":
                result = False
            else:
                result = s
                if s.startswith("["):
                    try:
                        # Try converting to a list
                        result = eval(s)
                    except ValueError:
                        pass
                elif s.startswith("{"):
                    try:
                        # Try converting to a dict
                        result = eval(s)
                    except ValueError:
                        pass
                elif s[0].isalnum():
                    try:
                        # last Try
                        result = eval(s)
                    except NameError:
                        # logging.warning
                        # logging.warning(f"{str(e)} for {s}")
                        logging.warning(f"not type converted: {s}")
    return result


## ids


def encode(
    data,
    short: bool = False,
    method_short: str = "sha256",
    **kws,
) -> str:
    """Encode the data as a string.

    Parameters:
        data (str|dict|Series): input data.
        short (bool): Outputs short string, compatible with paths but non-reversible. Defaults to False.
        method_short (str): method used for encoding when short=True.

    Keyword parameters:
        kws: parameters provided to encoding function.

    Returns:
        s (string): output string.
    """
    import pandas as pd

    if isinstance(data, pd.Series):
        data = data.to_dict()
    if isinstance(data, dict):
        from roux.lib.str import dict2str

        data = dict2str(data, reversible=True)

    assert isinstance(data, str), data
    if not isinstance(data, bytes):
        data = data.encode(encoding="utf8")
    if not short:
        import zlib
        from base64 import urlsafe_b64encode as b64e

        return b64e(
            zlib.compress(
                data,
                level=9,  # level of compression
            )
        ).decode("utf-8", **kws)
    else:
        import hashlib

        return getattr(hashlib, method_short)(data, **kws).hexdigest()


def decode(s, out=None, **kws_out):
    """Decode data from a string.

    Parameters:
        s (string): encoded string.
        out (str): output format (dict|df).

    Keyword parameters:
        kws_out: parameters provided to `dict2df`.

    Returns:
        d (dict|DataFrame): output data.
    """
    import zlib
    from base64 import urlsafe_b64decode as b64d

    s2 = zlib.decompress(b64d(s)).decode("utf-8")
    if out in ["dict", "df"]:
        from roux.lib.str import str2dict

        d1 = str2dict(s2, **{**dict(reversible=True), **kws_out})
        if out == "dict":
            return d1
        elif out == "df":
            from roux.lib.df import dict2df

            return dict2df(d1, **kws_out)
    else:
        return s2


def to_formula(
    replaces={
        " ": "SPACE",
        "(": "LEFTBRACKET",
        ")": "RIGHTTBRACKET",
        ".": "DOT",
        ",": "COMMA",
        "%": "PERCENT",
        "'": "INVCOMMA",
        "+": "PLUS",
        "-": "MINUS",
    },
    reverse=False,
) -> dict:
    """
    Converts strings to the formula format, compatible with `patsy` for example.
    """
    replaces = {k: f"_{v}_" for k, v in replaces.items()}
    if reverse:
        replaces = {v: k for k, v in replaces.items()}
    return replaces


## labels
def get_bin_labels_min(bins: list[float]) -> list[str]:
    """
    Example:
    bins=[0.0, 1.0, 2.0] -> ['<=1.0', '>1.0']
    bins=[0.5, 1.0, 2.0, 3.0] -> ['<=1.0', '>1.0', '>2.0']
    bins=[0.5, 1.0, 2.0, 3.0, 5] -> ['<=1.0', '>1.0', '>2.0', '>3.0']
    """

    # 1. Quality Check: Ensure input bins are unique and ascending
    if bins != sorted(list(set(bins))):
        raise ValueError("Input 'bins' list must be unique and in ascending order.")

    if len(bins) < 2:
        return []

    # g: Helper function for formatting
    def _format_bin(val):
        if isinstance(val, int) or float(val).is_integer():
            return f"{int(val)}"
        # g: Use .3g for concise float representation
        return f"{val:.3g}"

    # 2. Get the first cutoff (bins[1])
    cutoff = bins[1]
    bin_labels = [rf"$\leqslant${_format_bin(cutoff)}"]

    # 3. Iterate for subsequent labels (from bins[1] to bins[-2])
    # g: This loop generates the correct number of remaining labels.
    for i in range(1, len(bins) - 1):
        label = f"$>${_format_bin(bins[i])}"
        bin_labels.append(label)

    return bin_labels


def get_bin_labels(
    bins: list,
    fmt: str = None,
    errors: str = "raise",  # g: Added 'errors' argument
):
    # If the specialized max-logic is requested, use the custom function immediately.
    if fmt == "min":
        bin_labels = get_bin_labels_min(bins)
    else:
        # g: Check if all bin values are effectively integers
        all_bins_are_int = all(float(b).is_integer() for b in bins)

        if fmt is None:
            fmt = "int" if all_bins_are_int else "float"
        elif fmt == "int" and not all_bins_are_int:
            if errors == "raise":
                raise TypeError(
                    "fmt='int' specified, but 'bins' contains non-integer values."
                )
            else:  # g: errors='correct'
                logging.warning(
                    "fmt='int' specified, but 'bins' contains non-integer values. Correcting fmt to 'float'."
                )
                fmt = "float"  # g: Correct the format internally

        import pandas as pd

        # g: Create the DataFrame with intervals
        df_ = pd.DataFrame(
            dict(
                start=bins[:-1],  # g: Use all but the last
                end=bins[1:],  # g: Use all but the first
            )
        )

        # g: Define formatting functions
        def _format_int(val):
            return f"{int(round(val))}"

        def _format_float(val):
            if float(val).is_integer():
                return f"{int(val)}"
            return f"{val:.3g}"

        # g: Apply formatting based on 'fmt'
        if fmt == "int":
            df_["start_label"] = df_["start"].apply(_format_int)
            df_["end_label"] = df_["end"].apply(_format_int)
            # g: Check for single-integer steps
            df_["is_step_1"] = (
                df_["end"].round().astype(int) - df_["start"].round().astype(int)
            ) == 1
        else:  # g: 'float' or other
            df_["start_label"] = df_["start"].apply(_format_float)
            df_["end_label"] = df_["end"].apply(_format_float)
            df_["is_step_1"] = False  # g: Don't simplify float ranges by default

        # g: Create labels
        df_["label"] = df_.apply(
            lambda x: (
                x["end_label"]
                if x["is_step_1"]
                else f"({x['start_label']},{x['end_label']}]"
            ),
            axis=1,
        )

        # g: Handle first and last bin labels as in the original logic
        if not df_.iloc[0]["is_step_1"]:
            df_.loc[df_.index[0], "label"] = r"$\leqslant$" + df_.iloc[0]["end_label"]

        if len(df_) > 1 and not df_.iloc[-1]["is_step_1"]:
            df_.loc[df_.index[-1], "label"] = f"$>${df_.iloc[-1]['start_label']}"

        bin_labels = df_["label"].tolist()

    ## qc
    assert len(set(bins)) - 1 == len(set(bin_labels)), (bins, bin_labels)

    logging.info(dict(zip(bins[1:], bin_labels)))
    return bin_labels


def to_expr(
    d1,
    mode="keep",
    logic="&",
):
    if mode == "keep":
        sign = " == "
    else:
        sign = " != "
    assert all([isinstance(d1[k], (str, list)) for k in d1])
    return f" {logic} ".join(
        [
            f"`{k}` {sign} " + (f'"{v}"' if isinstance(v, str) else f"{v}")
            for k, v in d1.items()
        ]
    )
