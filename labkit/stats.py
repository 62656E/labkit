from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd


def run_tests(tests: Mapping[str, Callable[..., Any]], *data: Any) -> pd.DataFrame:
    """
    Runs each test in tests, a mapping of test name to functions, on data.

    Assumes each test takes data as (a) positional argument(s), and returns a pair that unpacks to
    (statistic, p-value).

    Other arguments for the functions should be fixed during the instantiation of `tests` using
    `functools.partial`.

    Args:
        tests: A mapping of test names to test functions.
        *data: The data to which the tests are to be applied. May be a single array for
            single-sample tests, or multiple for group comparisons.

    Returns:
        pd.DataFrame: The results of each test, containing the columns:
            - Test: The name of the test.
            - Statistic: The statistic output by a given test.
            - p: The p value output by a given test.

    Raises:
        TypeError: The test does not return a pair which can be unpacked to statistic, p-value.

    Examples:
        For example, testing for heteroscedasticity within a dataset can be performed using the
        `scipy.stats.levene` test function. If applying this to heavy-tailed or non-normal data,
        one may wish to apply the "Brown-Forsythe" variant of this test, which uses the group
        median in place of the group mean used in the original Levene test. To specify this, we
        can use a partial in the mapping, such as:

            "Brown-Forsythe": partial(levene, center="median")

        This supplies the `center="median"` argument when calling the function. It also happens to
        be SciPy's default for this argument, and so is not strictly necessary, however clarity as
        to how outputs were arrived at suggests specifying them is a good idea, and it illustrates
        the use of `partial`.
    """

    test_results = []
    for test, func in tests.items():
        result = func(*data)

        try:
            statistic, p_val = result
        except (TypeError, ValueError) as e:
            raise TypeError(f"Test `{test}` must return (statistic, p-value)") from e

        test_results.append(
            {
                "Test": test,
                "Statistic": statistic,
                "p": p_val,
            }
        )

    return pd.DataFrame(test_results).set_index("Test")
