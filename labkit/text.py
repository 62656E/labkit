from typing import cast

import pandas as pd


def value_norm[S: pd.Series | pd.Index](values: S) -> S:
    """
    Normalises strings to plain ASCII, e.g. "Drug-naïve" becomes "Drug-naive".

    Characters are decomposed (Unicode NFKD, so "ï" becomes "i" plus a combining diaeresis) and
    anything that is not ASCII is then dropped. Works on a Series of values or on an Index, such as
    a DataFrame's column names, and returns the same type it was given.

    Args:
        values: A Series or Index of strings.

    Returns:
        The normalised strings, as the same type as `values`.
    """
    # The .str chain returns the same kind of object it was called on, but pandas' type stubs
    # declare a general Series | Index, so cast back to the input type for type checkers
    normalised = (
        values.str.normalize(form="NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode(encoding="ascii", errors="ignore")
    )
    return cast(S, normalised)
