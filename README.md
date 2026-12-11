# labkit

A small utility library containing functions for commonly performed tasks. 

## Install:

To expand into your own personal utility package, an editable install is likely preferable, to prevent repeated pip reinstalls upon code changes.

### Use in a pixi project

Add it as an editable path dependency in that project's `pixi.toml`, then run `pixi install`:

```toml
[pypi-dependencies]
labkit = { path = "../labkit", editable = true }
```

Editable means changes here are picked up by every project after a kernel restart, with no
reinstall.

### Regular install

To install a fixed copy instead, leave out `editable` in the pixi project:

```toml
[pypi-dependencies]
labkit = { path = "../labkit" }
```

Or install it with pip into any environment:

```bash
pip install /path/to/labkit
```

A regular install copies the code at install time, so later changes here only appear after
reinstalling (`pixi install`, or `pip install` again). Raise `version` in `pyproject.toml` when
you change the code, or pip may treat the install as already up to date and skip it. labkit is not
on PyPI, so `pip install labkit` by name will not find it.

## Development

```bash
pixi run test        # pytest
pixi run lint        # ruff check --fix, then ruff format
pixi run typecheck   # pyrefly
```

## Contents

- `labkit.text.value_norm`: normalises a Series or Index of strings to plain ASCII (e.g. "naïve" to
  "naive"); works on column names.
- `labkit.network.retry_with_backoff`: decorator that retries a call on transient errors,
  waiting `base_seconds ** attempt` seconds between tries and re-raising after the last.
- `labkit.plotting.apply_plot_style`: applies the house plot style globally (ggplot base,
  seaborn white theme with the colorblind palette, title/label sizes, frameless legends, no top or
  right spines); call once in a notebook's setup cell.
- `labkit.plotting.titlecase_legend`: title-cases a legend's title and entries in place (e.g. a
  seaborn hue legend "status" / "drug-naive" becomes "Status" / "Drug-Naive"), leaving the data
  and any palette keyed by the raw values untouched.
- `labkit.plotting.add_panel_labels`: labels the panels of a figure A, B, C, … in bold in each
  axis's left title slot, row by row (or down the columns with `column_wise=True`); takes a single
  axis or the array from `plt.subplots`, and checks every input before changing anything.
- `labkit.plotting.format_log_percent_axis`: sets an axis to a log scale with significant-figure
  percentage tick labels (0.1%, 1%, 10%, …) and blank minor labels; `full_scale` sets the value
  shown as 100%.
- `labkit.plotting.format_log_numerical_axis`: sets an axis to a log scale with plain,
  thousand-separated tick labels (1,000 rather than 10³; no scientific notation below 10¹⁶) and
  blank minor labels. Both log-axis formatters take `subs`, e.g. `(1, 2, 5)`, to place major
  ticks at those multiples of each power of ten.
- `labkit.plotting.add_reference_line`: draws a horizontal or vertical reference line in the house
  style (dashed, light grey, behind the data) with an optional grey label placed beside it by an
  offset in points, so it sits correctly on linear and log axes; `label_position` moves the label
  along the line, extra keywords restyle the line and `label_kwargs` the label. Returns the line.
- `labkit.caching.typed_cache`: caches a function with a joblib `Memory` (`memory.cache`) and
  casts the result back to the function's own type, so type checkers and IDE hints keep its
  parameters and return type; extra keywords (e.g. `ignore=[...]`) go to `Memory.cache`.
- `labkit.plotting.add_qq_plot_confidence_envelope`: shades a simulated pointwise envelope behind
  a statsmodels Q-Q plot of standardised data, at statsmodels' own plotting positions (pass the
  same `a` as the plot), so points outside it show departures beyond normal sampling variation.
- `labkit.stats.run_tests`: runs a mapping of named tests (each returning a pair that unpacks to
  statistic and p-value, e.g. scipy and statsmodels tests; fix extra settings with
  `functools.partial`) on one sample or on several groups, and returns a table indexed by test.
