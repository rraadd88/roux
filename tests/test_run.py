"""The `roux` CLI (roux/run.py)."""


def test_help():
    """`roux --help` formats every command's help (argparse reads a bare `%` in a docstring as a format)."""
    import argparse

    from roux.run import parser

    assert "run-workflow" in parser.format_help()
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, sub in a.choices.items():
                assert sub.format_help(), name
