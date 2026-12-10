"""One pipeline's source files, tokenized for the run page's code comparison.

Highlighting happens here, with Pygments, so the frontend renders plain
``[category, text]`` pairs and needs no highlighter and no raw HTML.
"""
from __future__ import annotations

from pathlib import Path

from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String

from .registry import REPO_ROOT, Run, Source

# first match wins: Operator.Word ("and", "in", ...) before Operator
_CATEGORIES = [
    (Name.Decorator, "dec"),
    (Name.Function, "fn"),
    (Name.Class, "cls"),
    (Name.Builtin, "bi"),
    (Name.Exception, "bi"),
    (Keyword, "kw"),
    (Operator.Word, "kw"),
    (String, "str"),
    (Comment, "com"),
    (Number, "num"),
    (Operator, "op"),
]

# stripnl would drop leading blank lines and shift every line number
_LEXER = PythonLexer(stripnl=False, ensurenl=False)


def _category(ttype) -> str:
    return next((cat for t, cat in _CATEGORIES if ttype in t), "")


def tokenize(text: str) -> list[list[tuple[str, str]]]:
    """One list of ``(category, text)`` per source line; no text holds a newline."""
    lines: list[list[tuple[str, str]]] = [[]]
    for ttype, value in _LEXER.get_tokens(text):
        cat = _category(ttype)
        for i, part in enumerate(value.split("\n")):
            if i:
                lines.append([])
            if not part:
                continue
            line = lines[-1]
            if line and line[-1][0] == cat:
                line[-1] = (cat, line[-1][1] + part)
            else:
                line.append((cat, part))
    if text.endswith("\n"):
        lines.pop()   # the empty line after the final newline
    return lines


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


def _pane(title: str, path: Path | None) -> dict:
    return {"title": title,
            "file": None if path is None else _rel(path),
            "lines": None if path is None else tokenize(path.read_text(errors="replace"))}


def pipeline_code(run: Run, source: Source, module: str) -> dict:
    """The agent's original script beside ``source``'s plan for ``module``; just
    the plan when ``source`` is the agent's own scripts."""
    plan = source.files[module]
    if source is run.originals:
        return {"module": module, "panes": [_pane("agent's skrub plan", plan)]}
    original = run.originals.files.get(module) if run.originals else None
    return {"module": module, "panes": [
        _pane("original", original),
        _pane(f"skrubify · {source.label or source.name}", plan)]}
