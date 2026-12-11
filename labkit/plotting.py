from collections.abc import Sequence
import re
from string import ascii_uppercase
from typing import Any, Literal

from matplotlib.axes import Axes
from matplotlib.axis import XAxis, YAxis
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm
import seaborn as sns
from statsmodels.graphics.gofplots import plotting_pos

# A mathtext segment: text between unescaped dollar signs, e.g. "$\sqrt{2}$". The capturing group
# makes re.split keep the segments, so they land at the odd indices of the result.
_MATH_SEGMENT = re.compile(r"((?<!\\)\$.*?(?<!\\)\$)")

# A word: a run of letters (any alphabet, so "naïve" is one word), allowing inner apostrophes
# ("don't"). Hyphens and digits split words, as in str.title(): "drug-naive" -> "Drug-Naive".
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")


def apply_plot_style() -> None:
    """
    Applies the house plotting style to every figure made after the call.

    Starts from matplotlib's ggplot style, then seaborn's white theme with the colorblind
    palette, and sets title and label sizes, frameless legends and no top or right spines. Call
    once in a notebook's setup cell, after the imports; it changes global matplotlib settings
    (rcParams), so figures already drawn are not affected.
    """
    plt.style.use("ggplot")
    sns.set_theme(style="white", palette="colorblind")
    plt.rcParams["figure.titlesize"] = 16
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.frameon"] = False
    plt.rc("axes.spines", top=False, right=False)


def _capitalise_words(text: str) -> str:
    """Upper-cases the first letter of each word, leaving the rest of the word as written."""
    return _WORD.sub(lambda match: match[0][0].upper() + match[0][1:], text)


def _titlecase_outside_math(text: str) -> str:
    """Title-cases text but leaves mathtext segments ("$...$") untouched."""
    parts = _MATH_SEGMENT.split(text)
    return "".join(part if i % 2 else _capitalise_words(part) for i, part in enumerate(parts))


def titlecase_legend(ax: Axes, title: str | None = None) -> None:
    """
    Title-cases an axis's legend title and entry labels in place.

    Seaborn builds legends from the data, so a hue column "status" with values such as
    "drug-naive" gives a legend titled "status" with an entry "drug-naive". This turns them into
    "Status" and "Drug-Naive" without touching the data, so palettes and orders keyed by the raw
    values keep working.

    Mathtext between dollar signs is left as written, so "missing $\\sqrt{2}$" becomes
    "Missing $\\sqrt{2}$" rather than the unparseable "$\\Sqrt{2}$".

    Only the first letter of each word is raised; the rest is left as written, so acronyms
    survive ("naive SD" becomes "Naive SD", not "Naive Sd").

    Args:
        ax: The axis that holds the legend.
        title: Replacement legend title. If None, the existing title is title-cased instead.

    Raises:
        ValueError: If the axis has no legend.
    """
    legend = ax.get_legend()
    if legend is None:
        raise ValueError("Axis has no legend to title-case.")

    legend.set_title(
        title if title is not None else _titlecase_outside_math(legend.get_title().get_text())
    )
    for text in legend.get_texts():
        text.set_text(_titlecase_outside_math(text.get_text()))


def add_panel_labels(
    axes: NDArray[np.object_] | Axes,
    labels: Sequence[str] = ascii_uppercase,
    column_wise: bool = False,
) -> None:
    """
    Adds bold panel labels to each axis's left title slot, overwriting any current title in this slot.

    Centre and right titles are untouched, so a panel can keep its own title alongside the label.
    All inputs are checked before any axis is changed, so an error leaves the figure as it was.

    Args:
        axes: The axes to which panel labels are to be added. Accepts a single Axes object or an
            array of Axes objects of any shape, such as the one returned by `plt.subplots`.
        labels: The labels to add to each panel. Will be added in order, row-wise unless
            `column_wise` is True. Extra labels are ignored. Defaults to A-Z.
        column_wise: Boolean flag to specify labels are to be added column-wise. Defaults to False
            (row-wise).

    Raises:
        ValueError: More axes supplied than labels.
        TypeError: Axes array contains non-Axes objects.
    """

    if isinstance(axes, Axes):
        axes = np.array([axes])

    flat_axes = axes.ravel(order="F" if column_wise else "C")

    label_count = len(labels)
    axis_count = len(flat_axes)

    if label_count < axis_count:
        raise ValueError(f"Fewer labels than axes. Needed {axis_count} labels, got {label_count}.")

    confirmed_axes: list[Axes] = []
    for ax in flat_axes:
        if not isinstance(ax, Axes):
            raise TypeError(f"Axes array contains non-Axes object. Got {type(ax).__name__}")
        confirmed_axes.append(ax)

    for ax, label in zip(confirmed_axes, labels):
        ax.set_title(label=label, fontweight="bold", loc="left")


def _set_log_scale(
    ax: Axes, axis: Literal["x", "y"], subs: Sequence[float] | None = None
) -> XAxis | YAxis:
    """
    Sets the named axis of `ax` to a log scale and returns it, for formatting afterwards.

    Setting a scale resets the axis's tick locator, so the `subs` locator is applied here, after
    the scale, where it cannot be undone by it.
    """
    match axis:
        case "x":
            ax.set_xscale("log")
            labelled_axis = ax.xaxis
        case "y":
            ax.set_yscale("log")
            labelled_axis = ax.yaxis
        case _:
            raise ValueError(f"Invalid axis {axis}, expected 'x' or 'y'.")

    if subs is not None:
        labelled_axis.set_major_locator(locator=LogLocator(base=10, subs=subs))

    return labelled_axis


def format_log_percent_axis(
    ax: Axes,
    axis: Literal["x", "y"],
    full_scale: float = 1.0,
    subs: Sequence[float] | None = None,
) -> None:
    """
    Sets a specified axis within an Axes to a log scale, with percentage tick labels.

    Major ticks are labelled as significant-figure percentages and minor tick labels are blank.

    Args:
        ax: The Axes containing the axis to be formatted.
        axis: The axis to format, must be 'x' or 'y'.
        full_scale: The value representing 100%. Defaults to 1.0.
        subs: Multiples of each power of ten to place major ticks at, e.g. (1, 2, 5) for
            1, 2, 5, 10, 20, 50, ... Defaults to None, keeping matplotlib's ticks (one per decade).

    Raises:
        ValueError: An invalid axis is supplied.
    """

    def log_percentage_formatter(value: float, _position: int | None) -> str:
        return f"{(value / full_scale) * 100:g}%"

    labelled_axis = _set_log_scale(ax=ax, axis=axis, subs=subs)
    labelled_axis.set_major_formatter(formatter=FuncFormatter(log_percentage_formatter))
    labelled_axis.set_minor_formatter(formatter=NullFormatter())


def format_log_numerical_axis(
    ax: Axes, axis: Literal["x", "y"], subs: Sequence[float] | None = None
) -> None:
    """
    Sets a specified axis within an Axes to a log scale, with plain, thousand separated labels.

    Major ticks are labelled as thousand separated, plain numbers (1,000 rather than 10³), with
    no scientific notation below 10¹⁶. Minor tick labels are blank.

    Args:
        ax: The Axes containing the axis to be formatted.
        axis: The axis to format, must be 'x' or 'y'.
        subs: Multiples of each power of ten to place major ticks at, e.g. (1, 2, 5) for
            1, 2, 5, 10, 20, 50, ... Defaults to None, keeping matplotlib's ticks (one per decade).

    Raises:
        ValueError: An invalid axis is supplied.
    """

    def log_decimal_formatter(value: float, _position: int | None) -> str:
        # The .16 precision keeps g from switching to scientific notation at 1e6
        return f"{value:,.16g}"

    labelled_axis = _set_log_scale(ax=ax, axis=axis, subs=subs)
    labelled_axis.set_major_formatter(formatter=FuncFormatter(log_decimal_formatter))
    labelled_axis.set_minor_formatter(formatter=NullFormatter())


def add_reference_line(
    ax: Axes,
    value: float,
    orientation: Literal["v", "h"],
    label: str | None = None,
    label_position: float = 0.02,
    label_kwargs: dict[str, Any] | None = None,
    **line_kwargs: Any,
) -> Line2D:
    """
    Adds an optionally labelled horizontal or vertical reference line to the axis.

    Additional keyword args passed to axvline/axhline.

    Line defaults to a light-grey, 0.8 alpha, dashed line, but can be overridden by supplying
    additional keyword arguments.

    Annotation defaults to grey text, but this may be overridden by supplying the label_kwargs dict.
    Default 'ha' and 'va' values of left and bottom make text grow up and away from the line start.

    Args:
        ax: The axis to add the reference line to.
        value: The position along the axis to add the reference line.
        orientation: The orientation of the reference line. "h" for horizontal and "v" for vertical.
        label: An optional label for the reference line. Defaults to None.
        label_position: The label's position along the line, in panel fractions: on the y axis
            for vertical lines and the x axis for horizontal lines. Values outside of [0,1]
            place the label outside of the panel.
        label_kwargs: Optional arguments to overwrite default label arguments.
        **line_kwargs: Optional additional keyword arguments passed to axvline/axhline.

    Returns:
        Line2D: The line object.

    Raises:
        ValueError: An invalid orientation is supplied.
    """
    default_line_styling_dict: dict[str, Any] = {
        "linestyle": "--",
        "alpha": 0.8,
        "color": "lightgrey",
        "zorder": 0,
    }

    line_styling_dict = default_line_styling_dict | line_kwargs

    default_label_styling_dict: dict[str, Any] = {
        "ha": "left",
        "va": "bottom",
        "color": "gray",
    }

    if not label_kwargs:
        label_kwargs = {}
    label_styling_dict = default_label_styling_dict | label_kwargs

    match orientation:
        case "v":
            ref_line = ax.axvline(x=value, **line_styling_dict)
            anchor_point = (value, label_position)
            coord_system = ax.get_xaxis_transform()
            offset = (3, 0)
            rotation = 90
        case "h":
            ref_line = ax.axhline(y=value, **line_styling_dict)
            anchor_point = (label_position, value)
            coord_system = ax.get_yaxis_transform()
            offset = (0, 3)
            rotation = 0
        case _:
            raise ValueError(
                f"Invalid orientation {orientation} provided. "
                "Expected 'v' for vertical or 'h' for horizontal."
            )

    if label:
        ax.annotate(
            text=label,
            xy=anchor_point,
            xycoords=coord_system,
            xytext=offset,
            textcoords="offset points",
            rotation=rotation,
            **label_styling_dict,
        )

    return ref_line


def add_qq_plot_confidence_envelope(
    ax: Axes,
    n: int,
    rng: np.random.Generator,
    n_sims: int = 1000,
    confidence: float = 0.95,
    a: float = 0.0,
    **fill_kwargs: Any,
) -> PolyCollection:
    """
    Adds a confidence envelope to a Q-Q plot generated by `statsmodels.graphics.gofplots.qqplot`,
    based on `n_sims` random samples of a normal distribution.

    Retrieves plotting positions used by statsmodels from `plotting_pos`, converting them to normal
    quantile values using `norm.ppf`.

    Statsmodels generates plotting positions using the formula (i-a)/(n + 1 - a - b) for i in
    [1, n+1). qqplot sets b = a, simplifying the formula to (i-a)/(n + 1 - 2a) for i in [1, n+1).

    Assumes plotted data is standardised to a mean of 0 and SD of 1.

    For each point, the chance of it landing outside the band = 1 - confidence, meaning the average
    number of points landing outside the band = n * chance outside. For example, with a confidence of
    0.95 and an n of 142, chance outside = 1 - 0.95 = 0.05, therefore average number of points outside
    = 142 * 0.05 = 7.1.

    Args:
        ax: The axes containing the Q-Q plot.
        n: The number of observations within the dataset.
        rng: The random number generator used to generate the sample datasets.
        n_sims: The number of simulated standard normal samples the confidence band is based on.
            Defaults to 1000.
        confidence: The confidence level. Defaults to 0.95.
        a: The plotting position offset (statsmodels alpha parameter) of an expected order
            statistic. Must match that passed to `qqplot`. Defaults to 0.0.
        fill_kwargs: Overrides for the default styling used in the `fill_between` call drawing the
            confidence band. Defaults to a lightgrey band, with an alpha of 0.8 and zorder of 0.

    Returns:
        PolyCollection: The filled band, drawn on `ax`.

    Raises:
        ValueError: n < 2 provided.
        ValueError: n_sims < 100 provided. Minimum set to 100 to prevent meaningless confidence
            intervals.
        ValueError: confidence not in (0,1).
        ValueError: a not in [0,1).
    """

    if n < 2:
        raise ValueError(f"n must be >= 2. n of {n} received.")
    if n_sims < 100:
        raise ValueError(f"n_sims must be >= 100. n_sims of {n_sims} received.")
    if not 0 < confidence < 1:
        raise ValueError(
            f"Confidence must be between 0 and 1. Confidence of {confidence} received."
        )
    if not 0 <= a < 1:
        raise ValueError(f"a must be in [0,1). a of {a} received.")

    default_fill_between_kwargs: dict[str, Any] = {
        "color": "lightgrey",
        "alpha": 0.8,
        "zorder": 0,
    }
    fill_between_kwargs = default_fill_between_kwargs | fill_kwargs

    # Retrieve the plotting positions used by statsmodels, converted to normal quantiles
    quantiles = norm.ppf(plotting_pos(n, a))
    normal_sims = np.sort(rng.standard_normal(size=(n_sims, n)), axis=1)
    alpha_half = (1 - confidence) / 2
    quantile_levels = [alpha_half, alpha_half + confidence]
    lower, upper = np.quantile(normal_sims, quantile_levels, axis=0)
    conf_band = ax.fill_between(quantiles, lower, upper, **fill_between_kwargs)
    return conf_band
