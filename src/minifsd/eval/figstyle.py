"""One look for the report's plots: the paper's face, at print size.

The paper is IEEEtran, set in Times at 10 pt with 8 pt captions in columns
252 pt (3.5 in) wide. Plots are drawn at that width, so 8 pt in matplotlib
prints as 8 pt, and in STIX, the Times clone that matplotlib ships with, so
their text matches the captions under them.

matplotlib fixes a text's face when the text is made, not when the figure is
saved, so a whole plot function runs inside the style:

    @figstyle.styled
    def plot(...) -> Figure:
        fig = mpl_figure.Figure(figsize=(figstyle.COLUMN_IN, 2.4))
"""

import functools
from collections.abc import Callable
from typing import Any

import matplotlib
from matplotlib import typing as mpl_typing

COLUMN_IN = 3.5  # IEEEtran's column, 252 pt
TEXT_IN = 7.16  # both columns and the gap, 516 pt, for figure*
FACE = "STIXGeneral"
RC: dict[mpl_typing.RcKeyType, Any] = {
    # The face itself, not "serif": a text keeps the family it was made
    # with and looks "serif" up when drawn, by then outside the style.
    "font.family": [FACE],
    "mathtext.fontset": "stix",  # $...$ in labels matches too
    "font.size": 8,  # the captions' size
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
}


def styled[**P, R](plot: Callable[P, R]) -> Callable[P, R]:
    """Runs plot with RC in force, and only while it runs."""

    @functools.wraps(plot)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with matplotlib.rc_context(RC):
            return plot(*args, **kwargs)

    return wrapper
