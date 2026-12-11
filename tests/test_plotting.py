import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from labkit.plotting import (
    add_panel_labels,
    add_qq_plot_confidence_envelope,
    add_reference_line,
    apply_plot_style,
    format_log_numerical_axis,
    format_log_percent_axis,
    titlecase_legend,
)


@pytest.fixture
def restore_rcparams():
    saved = plt.rcParams.copy()
    yield
    plt.rcParams.update(saved)


def test_apply_plot_style_sets_house_settings(restore_rcparams):
    apply_plot_style()
    assert plt.rcParams["figure.titlesize"] == 16
    assert plt.rcParams["axes.titlesize"] == 12
    assert plt.rcParams["axes.labelsize"] == 11
    assert plt.rcParams["legend.frameon"] is False
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False


@pytest.fixture
def ax_with_legend():
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="control")
    ax.plot([1, 0], label="drug-naive")
    ax.legend(title="status")
    yield ax
    plt.close(fig)


def entry_labels(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_title_and_entries_title_cased(ax_with_legend):
    titlecase_legend(ax_with_legend)
    assert ax_with_legend.get_legend().get_title().get_text() == "Status"
    assert entry_labels(ax_with_legend) == ["Control", "Drug-Naive"]


def test_explicit_title_used_as_given(ax_with_legend):
    titlecase_legend(ax_with_legend, title="Disease status")
    assert ax_with_legend.get_legend().get_title().get_text() == "Disease status"
    assert entry_labels(ax_with_legend) == ["Control", "Drug-Naive"]


def test_mathtext_left_untouched_and_still_draws():
    fig, ax = plt.subplots()
    ax.plot([0, 1], label=r"missing $\sqrt{2}$ value")
    ax.plot([1, 0], label=r"cost \$5")
    ax.legend(title=r"$\alpha$ level")
    titlecase_legend(ax)
    assert entry_labels(ax) == [r"Missing $\sqrt{2}$ Value", r"Cost \$5"]
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == r"$\alpha$ Level"
    fig.canvas.draw()  # raises ValueError if the mathtext was mangled
    plt.close(fig)


def test_axis_without_legend_raises():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="no legend"):
        titlecase_legend(ax)
    plt.close(fig)


def left_titles(axes):
    return [ax.get_title(loc="left") for ax in axes.ravel()]


@pytest.fixture
def grid_2x2():
    fig, axes = plt.subplots(nrows=2, ncols=2)
    yield axes
    plt.close(fig)


def test_panel_labels_row_wise_by_default(grid_2x2):
    add_panel_labels(grid_2x2)
    assert left_titles(grid_2x2) == ["A", "B", "C", "D"]
    assert grid_2x2[0, 0].title.get_text() == ""  # centre title untouched
    assert grid_2x2[0, 0]._left_title.get_fontweight() == "bold"


def test_panel_labels_column_wise(grid_2x2):
    add_panel_labels(grid_2x2, column_wise=True)
    # Read back row by row: the left column holds A, B and the right column C, D
    assert left_titles(grid_2x2) == ["A", "C", "B", "D"]


def test_panel_labels_single_axis():
    fig, ax = plt.subplots()
    add_panel_labels(ax, labels=["i"])
    assert ax.get_title(loc="left") == "i"
    plt.close(fig)


def test_panel_labels_too_few_labels_raises(grid_2x2):
    with pytest.raises(ValueError, match="Needed 4 labels, got 2"):
        add_panel_labels(grid_2x2, labels=["A", "B"])
    assert left_titles(grid_2x2) == ["", "", "", ""]


def test_panel_labels_non_axes_raises_before_labelling(grid_2x2):
    mixed = np.array([grid_2x2[0, 0], "not an axis"], dtype=object)
    with pytest.raises(TypeError, match="Got str"):
        add_panel_labels(mixed)
    assert grid_2x2[0, 0].get_title(loc="left") == ""


@pytest.fixture
def log_data_ax():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [0.001, 0.1, 10])
    yield ax
    plt.close(fig)


def labels(texts):
    return [text.get_text() for text in texts if text.get_text()]


def test_log_percent_axis_labels_and_scale(log_data_ax):
    format_log_percent_axis(log_data_ax, "y")
    log_data_ax.figure.canvas.draw()
    assert log_data_ax.get_yscale() == "log"
    assert {"0.1%", "1%", "10%", "100%", "1000%"} <= set(labels(log_data_ax.get_yticklabels()))
    assert labels(log_data_ax.yaxis.get_minorticklabels()) == []


def test_log_percent_axis_full_scale(log_data_ax):
    format_log_percent_axis(log_data_ax, "y", full_scale=10)
    log_data_ax.figure.canvas.draw()
    assert {"1%", "10%", "100%"} <= set(labels(log_data_ax.get_yticklabels()))


def test_log_percent_axis_x_only(log_data_ax):
    format_log_percent_axis(log_data_ax, "x")
    assert log_data_ax.get_xscale() == "log"
    assert log_data_ax.get_yscale() == "linear"


def test_log_percent_axis_invalid_axis_raises(log_data_ax):
    with pytest.raises(ValueError, match="expected 'x' or 'y'"):
        format_log_percent_axis(log_data_ax, "z")  # pyrefly: ignore[bad-argument-type]


@pytest.fixture
def plain_ax():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    yield ax
    plt.close(fig)


def test_reference_line_vertical_default_style(plain_ax):
    line = add_reference_line(plain_ax, 0.5, "v")
    assert np.array_equal(line.get_xdata(), [0.5, 0.5])
    assert line.get_linestyle() == "--"
    assert line.get_color() == "lightgrey"
    assert len(plain_ax.texts) == 0


def test_reference_line_horizontal(plain_ax):
    line = add_reference_line(plain_ax, 0.3, "h")
    assert np.array_equal(line.get_ydata(), [0.3, 0.3])


def test_reference_line_overrides(plain_ax):
    line = add_reference_line(
        plain_ax, 0.5, "v", label="Ref", label_kwargs={"color": "black"}, color="red"
    )
    assert line.get_color() == "red"
    assert line.get_linestyle() == "--"  # unspecified defaults kept
    (text,) = plain_ax.texts
    assert text.get_text() == "Ref"
    assert text.get_color() == "black"


def test_reference_line_label_default_grey_and_position(plain_ax):
    add_reference_line(plain_ax, 0.5, "v", label="V")
    add_reference_line(plain_ax, 0.4, "h", label="H", label_position=0.7)
    vertical, horizontal = plain_ax.texts
    assert vertical.get_color() == "gray"
    assert vertical.xy == (0.5, 0.02)
    assert horizontal.xy == (0.7, 0.4)


def test_reference_line_invalid_orientation_raises(plain_ax):
    with pytest.raises(ValueError, match="Invalid orientation"):
        add_reference_line(plain_ax, 0.5, "d")  # pyrefly: ignore[bad-argument-type]


def test_titlecase_keeps_acronyms_and_inner_capitals():
    fig, ax = plt.subplots()
    ax.plot([0, 1], label="naive SD")
    ax.plot([1, 0], label="Difference-Based MAD")
    ax.plot([0, 0], label="don't stop")
    ax.plot([1, 1], label="naïve value")
    ax.legend(title="method")
    titlecase_legend(ax)
    assert entry_labels(ax) == ["Naive SD", "Difference-Based MAD", "Don't Stop", "Naïve Value"]
    plt.close(fig)


@pytest.fixture
def large_values_ax():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [10, 1_000, 10_000_000])
    yield ax
    plt.close(fig)


def test_log_numerical_axis_plain_separated_labels(large_values_ax):
    format_log_numerical_axis(large_values_ax, "y")
    large_values_ax.figure.canvas.draw()
    assert large_values_ax.get_yscale() == "log"
    tick_labels = set(labels(large_values_ax.get_yticklabels()))
    assert {"100", "1,000", "10,000", "1,000,000", "10,000,000"} <= tick_labels
    assert labels(large_values_ax.yaxis.get_minorticklabels()) == []


def test_log_numerical_axis_small_values(log_data_ax):
    format_log_numerical_axis(log_data_ax, "y")
    log_data_ax.figure.canvas.draw()
    assert {"0.001", "0.1", "10"} <= set(labels(log_data_ax.get_yticklabels()))


def test_log_numerical_axis_invalid_axis_raises(log_data_ax):
    with pytest.raises(ValueError, match="expected 'x' or 'y'"):
        format_log_numerical_axis(log_data_ax, "z")  # pyrefly: ignore[bad-argument-type]


def test_log_numerical_axis_subs_place_one_two_five_ticks():
    fig, ax = plt.subplots()
    ax.plot([150, 14_000], [1, 2])
    ax.set_xlim(142, 14_200)
    format_log_numerical_axis(ax, "x", subs=(1, 2, 5))
    fig.canvas.draw()
    # The locator also returns ticks just outside the limits, which are not drawn
    visible = [
        text.get_text()
        for tick, text in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True)
        if 142 <= tick <= 14_200
    ]
    assert visible == ["200", "500", "1,000", "2,000", "5,000", "10,000"]
    plt.close(fig)


def test_log_percent_axis_subs(log_data_ax):
    format_log_percent_axis(log_data_ax, "y", subs=(1, 5))
    log_data_ax.figure.canvas.draw()
    assert {"0.5%", "1%", "5%", "10%"} <= set(labels(log_data_ax.get_yticklabels()))


def test_qq_envelope_matches_statsmodels_positions_and_contains_normal_quantiles(plain_ax):
    from scipy.stats import norm
    from statsmodels.graphics.gofplots import ProbPlot

    n = 50
    band = add_qq_plot_confidence_envelope(plain_ax, n, np.random.default_rng(0), a=0.375)
    vertices = np.asarray(band.get_paths()[0].vertices)
    # statsmodels' cached property is untyped, so convert explicitly
    expected_x = np.asarray(ProbPlot(np.zeros(n), a=0.375).theoretical_quantiles)  # pyrefly: ignore
    assert np.allclose(np.unique(vertices[:, 0]), np.sort(expected_x))
    # The band should straddle the expected positions of a normal sample
    lower = vertices[1 : n + 1, 1]
    upper = vertices[-2 : -n - 2 : -1, 1]
    assert np.all(lower < norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)))
    assert np.all(upper > norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)))


def test_qq_envelope_is_reproducible_and_styleable(plain_ax):
    first = add_qq_plot_confidence_envelope(plain_ax, 30, np.random.default_rng(1), color="red")
    second = add_qq_plot_confidence_envelope(plain_ax, 30, np.random.default_rng(1))
    assert np.array_equal(
        np.asarray(first.get_paths()[0].vertices), np.asarray(second.get_paths()[0].vertices)
    )
    assert first.get_zorder() == 0  # unspecified defaults kept
    assert np.allclose(np.asarray(first.get_facecolor())[0, :3], (1.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 1}, "n must be >= 2"),
        ({"n_sims": 10}, "n_sims must be >= 100"),
        ({"confidence": 1.0}, "Confidence must be between 0 and 1"),
        ({"a": 1.0}, r"a must be in \[0,1\)"),
    ],
)
def test_qq_envelope_invalid_inputs_raise(plain_ax, kwargs, match):
    arguments = {"n": 20, "rng": np.random.default_rng(0)} | kwargs
    with pytest.raises(ValueError, match=match):
        add_qq_plot_confidence_envelope(plain_ax, **arguments)
