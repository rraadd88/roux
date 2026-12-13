"""For operations on jupyter notebooks."""

import logging

import nbformat
from pathlib import Path


## nbs
def to_nb_cells(
    notebook,
    outp,
    new_cells,
    validate_diff=None,
):
    """
    Replace notebook cells.
    """
    import nbformat

    logging.info(
        f"notebook length change: {len(notebook.cells):>2}->{len(new_cells):>2} cells"
    )
    if validate_diff is not None:
        assert len(notebook.cells) - len(new_cells) == validate_diff
    elif validate_diff == ">":  # filtering
        assert len(notebook.cells) > len(new_cells)
    elif validate_diff == "<":  # appending
        assert len(notebook.cells) < len(new_cells)
    notebook.cells = new_cells
    # Save the modified notebook
    with open(outp, "w", encoding="utf-8") as new_notebook_file:
        nbformat.write(notebook, new_notebook_file)
    return outp


def read_nb(p, as_version=nbformat.NO_CONVERT):
    """Read a notebook from .ipynb or from a jupytext text format (.py percent, .md, .qmd).

    Args:
        p (str): path to the notebook.
        as_version (int, optional): nbformat version for .ipynb input. Defaults to `nbformat.NO_CONVERT`.

    Returns:
        nb: notebook object.
    """
    import os

    if os.path.islink(p):
        p = os.readlink(p)
    suffix = Path(p).suffix
    if suffix == ".ipynb":
        return nbformat.read(p, as_version)
    elif suffix in [".py", ".md", ".qmd"]:
        import jupytext

        return jupytext.read(p)
    else:
        raise ValueError(f"unsupported notebook suffix: {suffix} ({p})")


def get_lines(p: str, keep_comments: bool = True) -> list:
    """Get lines of code from notebook.

    Args:
        p (str): path to notebook.
        keep_comments (bool, optional): keep comments. Defaults to True.

    Returns:
        list: lines.
    """
    from nbconvert import PythonExporter

    nb = read_nb(p)
    exporter = PythonExporter()
    source, meta = exporter.from_notebook_node(nb)
    lines = source.split("\n")
    lines = [s for s in lines if (isinstance(s, str) and s != "" and len(s) < 1000)]
    if not keep_comments:
        lines = [s for s in lines if not s.startswith("#")]
    return lines


def read_nb_md(
    p: str,
    n: int = None,
) -> list:
    """Read notebook's documentation in the markdown cells.

    Args:
        p (str): path of the notebook.
        n (int): number of the markdown cells to extract.

    Returns:
        list: lines of the strings.
    """
    l1 = []
    nb = read_nb(p)
    l1 = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            l1.append(cell.source)
        if n is not None:
            if len(l1) == n:
                break
    return l1


## create documentation
def to_info(
    p: str,
    outp: str,
    linkd: str = "",
) -> str:
    """Save README.md file with table of contents obtained from jupyter notebooks.

    Args:
        p (str, optional): path of the notebook files that would be converted to "tasks".
        outp (str, optional): path of the output file, e.g. 'README.md'.

    Returns:
        str: path of the output file.
    """
    from os.path import basename

    from roux.lib.sys import read_ps

    ps = read_ps(p)

    l1 = []
    for p in ps:
        l_ = read_nb_md(p)
        ## get title if available
        title = None
        if "title:" in l_[0]:
            title = l_[0].split("title:")[1].split("\n")[0].strip(" ").strip('"')
            l_ = l_[1:]
        elif l_[0].startswith("# "):
            title = l_[0].split("# ")[1]
            l_ = l_[1:]
        if title is None:
            logging.warning(f"title is None for {p}")
            l1 += [f"# {basename(p)}"] + l_
        else:
            l1 += [f"# [{title}]({linkd}{basename(p)})"] + l_
    with open(outp, "w") as f:
        f.writelines([f"{s}\n" for s in l1])
    return outp


def to_replaced_nb(
    nb_path,
    output_path,
    replaces: dict = {},
    cell_type: str = "code",
    drop_lines_with_substrings: list = None,
    test=False,
):
    """
    Replace text in a jupyter notebook.

    Parameters
        nb: notebook object obtained from `nbformat.reads`.
        replaces (dict): mapping of text to 'replace from' to the one to 'replace with'.
        cell_type (str): the type of the cell.

    Returns:
        new_nb: notebook object.
    """
    from nbconvert import NotebookExporter

    ## read nb
    nb = read_nb(nb_path)

    new_nb = nb.copy()
    if test:
        print(f"len(new_nb['cells'])={len(new_nb['cells'])}")
    # break_early= str(nb).count(replace_from)==1
    for i, d in enumerate(new_nb["cells"]):
        if d["cell_type"] == cell_type:
            for replace_from, replace_to in replaces.items():
                if replace_from in d["source"]:
                    d["source"] = d["source"].replace(replace_from, replace_to)
            if drop_lines_with_substrings is not None:
                from roux.lib.str import filter_list

                d["source"] = "\n".join(
                    filter_list(
                        d["source"].split("\n"),
                        drop_lines_with_substrings,
                    )
                )
            new_nb["cells"][i] = d
            # if break_early:
            # break
    ## save new nb
    to_nb = NotebookExporter()
    source_nb, _ = to_nb.from_notebook_node(new_nb)
    if not test:
        with open(output_path, "w+") as fh:
            fh.writelines(source_nb)
        return output_path
    return output_path


def to_filtered_nb(
    p: str,
    outp: str,
    header: str,
    kind: str = "include",
    validate_diff: int = None,
):
    """
    Filter sections in a notebook based on markdown headings.

    Args:
        header (str): exact first line of a markdown cell marking a section in a notebook.
        validate_diff
    """
    # Load the Jupyter Notebook
    notebook = read_nb(p, as_version=4)

    def get_hlevel(h):
        return len(h.split("# ")[0]) + 1

    hlevel = get_hlevel(header)
    # Iterate through the notebook cells
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            if cell.source.split("\n")[0] == header.split("\n")[0]:
                # Markdown cell containing the target heading found
                # Now, look for code cells below it until the next markdown cell
                if kind == "include":
                    new_cells = [cell]
                    for next_cell in notebook.cells[notebook.cells.index(cell) + 1 :]:
                        if (
                            next_cell.cell_type == "markdown"
                            and get_hlevel(next_cell.source.split("\n")[0]) <= hlevel
                        ):
                            break
                        else:
                            new_cells.append(next_cell)
                elif kind == "exclude":
                    new_cells = notebook.cells[: notebook.cells.index(cell)]
                    skip = True
                    for next_cell in notebook.cells[notebook.cells.index(cell) + 1 :]:
                        if (
                            next_cell.cell_type == "markdown"
                            and get_hlevel(next_cell.source.split("\n")[0]) <= hlevel
                        ):
                            skip = False
                        if not skip:
                            new_cells.append(next_cell)

    return to_nb_cells(
        notebook=notebook,
        outp=outp,
        new_cells=new_cells,
        validate_diff=validate_diff,
    )


def to_filter_nbby_patterns(
    p,
    outp,
    patterns=None,
    **kws,  # to_filtered_nb
):
    """
    Filter out notebook cells if the pattern string is found.

    Args:
        patterns (list): list of string patterns.
    """
    hs = [
        s
        for s in read_nb_md(p)[1:]
        if any([s1.lower() in s.lower() for s1 in patterns])
    ]
    if p != outp:
        import shutil

        shutil.copyfile(p, outp)
    for h in hs:
        if h in read_nb_md(outp)[1:]:
            logging.info(f"header to be dropped: {h}")
            to_filtered_nb(outp, outp, header=h, kind="exclude", **kws)
    return outp


def to_clear_unused_cells(
    notebook_path,
    new_notebook_path,
    validate_diff: int = None,
):
    """
    Remove code cells with all lines commented.
    """
    # Load the Jupyter Notebook
    with open(notebook_path, "r", encoding="utf-8") as notebook_file:
        notebook = nbformat.read(notebook_file, as_version=4)

    # Clear all outputs in code cells
    new_cells = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            if all(
                [
                    s.lstrip(" ").startswith("#")
                    for s in cell.source.split("\n")
                    if s.strip(" ") != ""
                ]
            ):
                continue  ## do not append
        new_cells.append(cell)

    # Save the modified notebook
    return to_nb_cells(
        notebook=notebook,
        outp=new_notebook_path,
        new_cells=new_cells,
        validate_diff=validate_diff,
    )


def to_clear_outputs(
    notebook_path,
    new_notebook_path,
):
    # Load the Jupyter Notebook
    with open(notebook_path, "r", encoding="utf-8") as notebook_file:
        notebook = nbformat.read(notebook_file, as_version=4)

    # Clear all outputs in code cells
    new_cells = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
        new_cells.append(cell)

    # # Save the modified notebook
    return to_nb_cells(
        notebook=notebook,
        outp=new_notebook_path,
        new_cells=new_cells,
        # validate_diff=validate_diff,
    )


def to_filtered_outputs(
    input_path,
    output_path,
    warnings=True,
    strings=True,
):
    nb = nbformat.read(input_path, nbformat.NO_CONVERT)
    for celli, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            ois_remove = []
            for oi, o in enumerate(cell["outputs"]):
                if "name" in o and warnings:
                    if o["name"] in ["stderr", "stdout"]:  ## warnings in red
                        ois_remove.append(oi)
                elif "data" in o and strings:
                    if "text/plain" in o["data"]:
                        if "output_type" in o:
                            if (
                                o["output_type"] == "execute_result"
                                and (
                                    "text/html" in o["data"] or "image/png" in o["data"]
                                )
                                or o["output_type"] == "display_data"
                                and (
                                    "text/html" in o["data"] or "image/png" in o["data"]
                                )
                            ):
                                # table/image/plot
                                continue
                            else:
                                # any strings
                                ois_remove.append(oi)
                        else:
                            ois_remove.append(oi)
            ## remove outputs
            nb["cells"][celli]["outputs"] = [
                o for oi, o in enumerate(cell["outputs"]) if oi not in ois_remove
            ]
    nbformat.write(nb, output_path)
    return output_path


## deprecated because of the GH's nbdiff
# def to_diff_notebooks(
#     notebook_paths,
#     url_prefix="https://localhost:8888/nbdime/difftool?",
#     remove_prefix='file://', # for bash
#     verbose=True,
#     ) -> list:
#     """
#     "Diff" notebooks using `nbdiff` (https://nbdime.readthedocs.io/en/latest/)

#     Start the nb-diff session by running: `nbdiff-web`

#     Todos:
#         1. Deprecate if functionality added to `nbdiff-web`.
#     """
#     import itertools
#     logging.warning('to_diff_notebooks is under development.')
#     urls_input=[Path(p).absolute().as_uri() for p in notebook_paths]
#     urls_output=[]
#     for url_base,url_remote in list(itertools.product(urls_input[:1],urls_input[1:])):
#         urls_output.append(f"{url_prefix}base={url_base.replace('file://','')}&remote={url_remote.replace('file://','')}")
#     if verbose:
#         logging.info('Differences between notebooks:')
#         logging.info('\n'.join(urls_output))
#     return urls_output


## meta
def to_clean_nb(
    p,
    outp: str,
    clear_outputs=False,
    drop_code_lines_containing=[],
    drop_headers_containing=[],
    ## TODO: update
    temp_outp: str = None,
    ## ruff
    fix_stars=False,
    lint=False,
    format=False,
    **kws_fix_code,
) -> str:
    """
    Wraper around the notebook post-processing functions.

    Usage:
        For notebooks developed using roux.global_imports.

        On command line:

        ## single input
        roux to-clean-nb in.ipynb out.ipynb -c -l -f

        ## multiple inputs
        roux to-clean-nb "in*.ipynb" -i -c -l -f

    Parameters:
        outp (str): path to the intermediate output.
    """
    from roux.lib.io import read_ps

    input_paths = read_ps(p)
    if len(input_paths) > 1:
        logging.info(f"Processing {len(input_paths)} files ..")
        ## Recursive
        outps = []
        for inp in input_paths:
            logging.info(f"Processing {inp} ..")
            outps.append(
                to_clean_nb(
                    p=inp,
                    outp=outp,
                    in_place=False,
                    clear_outputs=clear_outputs,
                    drop_code_lines_containing=drop_code_lines_containing,
                    drop_headers_containing=drop_headers_containing,
                    ## ruff
                    lint=lint,
                    format=format,
                    **kws_fix_code,
                )
            )
        return

    # makedirs(outp)
    from pathlib import Path

    from roux.lib.sys import grep
    from roux.workflow.nb import (
        to_clear_outputs,
        to_clear_unused_cells,
        to_filtered_outputs,
        # to_filter_nbby_patterns,
        to_replaced_nb,
    )

    Path(outp).parent.mkdir(parents=True, exist_ok=True)

    # Remove the code blocks that have all commented code and empty lines
    to_clear_unused_cells(
        p,
        outp,
    )

    if clear_outputs:
        to_clear_outputs(
            outp,
            outp,
        )

    to_filtered_outputs(outp, outp)

    to_filter_nbby_patterns(outp, outp, patterns=drop_headers_containing)

    to_replaced_nb(
        nb_path=outp,
        output_path=outp,
        replaces={
            ## to replace the star
            " import * #noqa": " import *",
            " import *  #noqa": " import *",
            'if "metadata" in globals(): del metadata': 'if "metadata" in globals():\n   del metadata #noqa',
        },
        cell_type="code",
        drop_lines_with_substrings=drop_code_lines_containing,
    )

    _l = grep(
        p=outp,
        checks=drop_code_lines_containing,
        exclude=["## backup old files if overwriting (force is True)"],
    )

    assert len(_l) == 0, (p, _l)

    # if fix_stars:
    #     try:
    #         __import__("removestar")
    #     except:
    #         raise ModuleNotFoundError(
    #             "Optional interactive-use dependencies missing, install by running: pip install removestar"
    #         )

    #     res = replacestar(
    #         input_path=outp,
    #         output_path=outp,
    #         replace_from="from roux.global_imports import *",
    #         in_place=False,
    #         attributes={"pandarallel": ["parallel_apply"], "rd": [".rd.", ".log."]},
    #         verbose=False,
    #         test=False,
    #         **kws_fix_code,
    #     )
    #     if res is None:
    #         return
    # from roux.workflow.io import check_py
    # check_py(
    #     p=outp,
    #     lint=lint,
    #     format=format,
    # )
    return outp


## post tasks
from roux.lib.sys import run_com


def valid_post_task_deps():
    return run_com("which quarto", returncodes=[0, 1]) != ""


def to_html(
    p,
    # outp=None,
    env="docs",
    kws="",
    verbose=False,
):
    """
    Args:
        verbose: True: include stderr
    """
    if env is not None:
        pre = f"micromamba run -n {env} "
    else:
        pre = ""
    # if outp is None:
    outp = Path(p).with_suffix(".html").as_posix()

    if isinstance(kws, list):
        kws = " -M ".join(kws)
    if verbose:
        kws += " -M warning:false -M error:false"
    ## convert
    run_com(
        f"{pre}quarto render {p} --to html --toc -M code-fold:true -M code-summary:'_' -M code-tools:true -M self-contained:true -M mermaid-theme=default "
        + kws,  # --output-dir {Path(outp).parent.as_posix()} --output {Path(outp).name}",
        verbose=verbose,
    )
    ## clean
    # invalid escape sequence '\/'
    # run_com(
    #     "sed -i '' 's/<\/head>/<style>summary { display: none; }<\/style><\/head>/' "+outp,
    #     verbose=verbose,
    # )
    return outp


def to_nb_kernel(
    p: str,
    kernel: str = None,
    outp: str = None,
):
    """
    Because no-kernel means previous kernel.
    """
    from glob import glob

    if len(glob(p)) > 1:
        # recursive
        d = {}
        for p_ in glob(p):
            d[p_] = to_nb_kernel(
                p_,
                kernel=kernel,  # : str = None,
                outp=outp,  # : str = None,
            )
            print(p_, d[p_])
        return  # d

    import nbformat

    # Load the notebook
    nb = nbformat.read(p, as_version=nbformat.NO_CONVERT)

    # Update the kernelspec (or remove it)
    if "kernelspec" in nb.metadata:
        if kernel is None:
            return nb.metadata.kernelspec.name
        else:
            nb.metadata.kernelspec.name = kernel
            nb.metadata.kernelspec.display_name = kernel
            # Or to remove it entirely:
            # del nb.metadata["kernelspec"]
            # Save the modified notebook
            outp = p if outp is None else outp
            nbformat.write(nb, outp)
            return kernel


## edits of notebook cells by exact text
class NbEditor:
    """
    Edits of a notebook's cells by exact text, saved on exit (if any edit and no error).

    Each edit finds its cell by a text that must be in exactly one cell of the kind (and once in it), so a stale or
    ambiguous anchor fails instead of editing the wrong cell; the edited code cells' outputs are cleared; the file
    keeps its JSON indent (`to_replaced_nb` replaces without these checks).

    Usage:
        with NbEditor('nbs_x/run.ipynb') as nb:
            nb.replace('old text', 'new text')           ## in exactly one code cell, once
            nb.insert_after('anchor text', 'source')     ## a new code cell after the cell with the anchor
            nb.remove('anchor text')                     ## the cell with the anchor
            nb.tag('anchor text', 'parameters')
            nb.untag('anchor text', 'skip-execution')

        ## from the shell (the edits in the order given; multi-line texts: bash $'...\\n...')
        python -m roux.workflow.nb nbs_x/run.ipynb --replace 'old text' 'new text' --tag 'anchor text' skip-execution

    Parameters:
        path (str): the notebook (.ipynb).
        kinds (tuple): the cell types searched by default.
    """

    def __init__(self, path, kinds=("code",)):
        import json

        self.path = Path(path)
        self.raw = self.path.read_text()
        self.nb = json.loads(self.raw)
        self.kinds = kinds
        self.edited = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and self.edited:
            self.save()

    @staticmethod
    def src(c):
        """The source text of a cell."""
        return "".join(c["source"])

    def has(self, text, kinds=None):
        """Whether a cell of `kinds` has `text` (e.g. to skip an edit already made)."""
        return any(
            text in self.src(c)
            for c in self.nb["cells"]
            if c["cell_type"] in (kinds or self.kinds)
        )

    def set_source(self, c, s):
        """Set a cell's source; a code cell's outputs are cleared."""
        c["source"] = s.splitlines(keepends=True)
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None
        self.edited += 1

    def find(self, text, kinds=None):
        """The one cell of `kinds` with `text` (once in it); an error otherwise."""
        hits = [
            c
            for c in self.nb["cells"]
            if c["cell_type"] in (kinds or self.kinds) and text in self.src(c)
        ]
        assert len(hits) == 1, (self.path.name, text[:80], f"{len(hits)} cells")
        assert self.src(hits[0]).count(text) == 1, (
            self.path.name,
            text[:80],
            "repeated in the cell",
        )
        return hits[0]

    def replace(self, old, new, kinds=None):
        """Replace `old` by `new` in the one cell with `old`."""
        c = self.find(old, kinds)
        self.set_source(c, self.src(c).replace(old, new))
        return c

    def insert_after(self, anchor, source, tags=None):
        """A new code cell with `source` after the cell with `anchor`."""
        import uuid

        c = self.find(anchor)
        new = {
            "cell_type": "code",
            "execution_count": None,
            "id": uuid.uuid4().hex[:8],
            "metadata": {"tags": tags} if tags else {},
            "outputs": [],
            "source": [],
        }
        self.set_source(new, source)
        self.nb["cells"].insert(self.nb["cells"].index(c) + 1, new)
        return new

    def remove(self, anchor):
        """Remove the cell with `anchor`."""
        self.nb["cells"].remove(self.find(anchor))
        self.edited += 1

    def tag(self, anchor, tag):
        """Add `tag` to the cell with `anchor`."""
        c = self.find(anchor)
        tags = c.setdefault("metadata", {}).setdefault("tags", [])
        if tag not in tags:
            tags.append(tag)
            self.edited += 1

    def untag(self, anchor, tag):
        """Remove `tag` from the cell with `anchor`."""
        c = self.find(anchor)
        tags = c.get("metadata", {}).get("tags", [])
        if tag in tags:
            tags.remove(tag)
            self.edited += 1

    def save(self):
        """Write the notebook, with the indent of the file as read."""
        import json

        indent = 1 if self.raw.startswith('{\n "') else 2
        self.path.write_text(
            json.dumps(self.nb, indent=indent, ensure_ascii=False) + "\n"
        )
        logging.info(f"edited {self.path} ({self.edited} edits)")


def replace_in_cells(
    nb_path,
    replaces: dict,
    cell_type: str = "code",
    skip_done: bool = True,
):
    """
    Replace texts in a notebook's cells, each in exactly one cell (once); the edited code cells' outputs cleared.

    Parameters:
        nb_path (str): the notebook, edited in place.
        replaces (dict): {old text: new text}.
        cell_type (str): the type of the cells.
        skip_done (bool): skip a replacement already made (the new text in a cell, and the old one in no cell or a
            part of the new one), so that re-runs are idempotent.

    Returns:
        int: the number of edits.
    """
    with NbEditor(nb_path, kinds=(cell_type,)) as nb:
        for old, new in replaces.items():
            ## done: the new text is there, and the old one gone (or part of the new one, e.g. lines appended)
            if skip_done and nb.has(new) and (old in new or not nb.has(old)):
                continue
            nb.replace(old, new)
        return nb.edited


def main(argv=None):
    """The edits of `NbEditor` from the shell, in the order given (saved only if all succeed)."""
    import argparse

    class Ordered(argparse.Action):
        def __call__(self, parser, ns, values, option_string=None):
            ns.edits = (ns.edits or []) + [(self.dest, values)]

    ap = argparse.ArgumentParser(
        prog="python -m roux.workflow.nb",
        description="Edits of a notebook's cells by exact text (each anchor in exactly one cell).",
    )
    ap.add_argument("nb_path")
    ap.add_argument(
        "--replace",
        nargs=2,
        metavar=("OLD", "NEW"),
        action=Ordered,
        help="replace (skipped if done)",
    )
    ap.add_argument(
        "--tag",
        nargs=2,
        metavar=("ANCHOR", "TAG"),
        action=Ordered,
        help="add a cell tag",
    )
    ap.add_argument(
        "--tag-exact",
        nargs=2,
        metavar=("SOURCE", "TAG"),
        action=Ordered,
        help="add a cell tag to the one cell whose whole source is SOURCE (e.g. a bare variable shown)",
    )
    ap.add_argument(
        "--insert-after",
        nargs=2,
        metavar=("ANCHOR", "SOURCE"),
        action=Ordered,
        help="a new code cell",
    )
    ap.add_argument(
        "--remove", nargs=1, metavar="ANCHOR", action=Ordered, help="remove a cell"
    )
    ap.add_argument(
        "--markdown",
        action="store_true",
        help="the anchors in the markdown cells (e.g. a heading); default: the code cells",
    )
    ap.set_defaults(edits=None)
    a = ap.parse_args(argv)
    if not a.edits:
        ap.error("no edit given")
    with NbEditor(a.nb_path, kinds=("markdown",) if a.markdown else ("code",)) as nb:
        for op, v in a.edits:
            if op == "replace":
                if not (
                    nb.has(v[1]) and (v[0] in v[1] or not nb.has(v[0]))
                ):  ## as replace_in_cells: idempotent
                    nb.replace(*v)
            elif op == "tag":
                nb.tag(*v)
            elif op == "tag_exact":
                hits = [
                    c
                    for c in nb.nb["cells"]
                    if c["cell_type"] in nb.kinds and nb.src(c).strip() == v[0].strip()
                ]
                assert len(hits) == 1, (a.nb_path, v[0][:80], f"{len(hits)} cells")
                tags = hits[0].setdefault("metadata", {}).setdefault("tags", [])
                if v[1] not in tags:
                    tags.append(v[1])
                    nb.edited += 1
            elif op == "insert_after":
                nb.insert_after(*v)
            elif op == "remove":
                nb.remove(*v)
        print(f"{a.nb_path}: {nb.edited} edit(s)")


if __name__ == "__main__":
    main()
