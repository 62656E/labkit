import pandas as pd

from labkit.text import value_norm


def test_series_accents_removed_and_type_kept():
    result = value_norm(pd.Series(["Drug-naïve", "Healthy Control-3"]))
    assert isinstance(result, pd.Series)
    assert result.tolist() == ["Drug-naive", "Healthy Control-3"]


def test_index_accents_removed_and_type_kept():
    result = value_norm(pd.Index(["Drug-naïve_SE-16", "PROBE_ID"]))
    assert isinstance(result, pd.Index)
    assert result.tolist() == ["Drug-naive_SE-16", "PROBE_ID"]


def test_column_names_normalised():
    df = pd.DataFrame(columns=["Drug-naïve_SE-16", "Detection Pval"])
    df.columns = value_norm(df.columns)
    assert df.columns.tolist() == ["Drug-naive_SE-16", "Detection Pval"]


def test_missing_values_stay_missing():
    result = value_norm(pd.Series(["Drug-naïve", None]))
    assert result.isna().tolist() == [False, True]
