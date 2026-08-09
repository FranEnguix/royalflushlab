"""LaTeX escaping and simple table-building helpers."""

from __future__ import annotations

_SPECIAL_CHARS = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def escape(value: object) -> str:
    text = str(value)
    return "".join(_SPECIAL_CHARS.get(ch, ch) for ch in text)


def format_mean_sd(mean: float, sd: float | None, n: int, *, digits: int = 4) -> str:
    mean_str = f"{mean:.{digits}f}"
    if sd is None:
        return f"{mean_str} (n={n})"
    return f"{mean_str} $\\pm$ {sd:.{digits}f} (n={n})"


def format_mean_ci(
    mean: float, ci_low: float | None, ci_high: float | None, n: int, *, digits: int = 4
) -> str:
    mean_str = f"{mean:.{digits}f}"
    if ci_low is None or ci_high is None:
        return f"{mean_str} (n={n})"
    return f"{mean_str} [{ci_low:.{digits}f}, {ci_high:.{digits}f}] (n={n})"


def build_table(*, caption: str, label: str, column_names: list[str], rows: list[list[str]]) -> str:
    header = " & ".join(escape(name) for name in column_names) + r" \\"
    body_lines = [" & ".join(cell for cell in row) + r" \\" for row in rows]
    column_spec = "l" * len(column_names)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        f"\\caption{{{escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"
