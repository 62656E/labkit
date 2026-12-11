from email.message import Message
from urllib.error import HTTPError

import pytest

from labkit import network
from labkit.network import retry_with_backoff


def make_flaky(n_failures: int, error: BaseException):
    """Returns a function that raises `error` for its first `n_failures` calls, and a call log."""
    calls: list[tuple] = []

    def flaky(x, y=0):
        calls.append((x, y))
        if len(calls) <= n_failures:
            raise error
        return x + y

    return flaky, calls


def http_error(code: int) -> HTTPError:
    return HTTPError(url="https://example.org", code=code, msg="error", hdrs=Message(), fp=None)


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    """Records sleep durations instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(network.time, "sleep", recorded.append)
    return recorded


def test_success_first_try_does_not_sleep(sleeps):
    flaky, calls = make_flaky(n_failures=0, error=http_error(403))
    assert retry_with_backoff()(flaky)(1, y=2) == 3
    assert len(calls) == 1
    assert sleeps == []


def test_retries_then_succeeds_passing_arguments_through(sleeps):
    flaky, calls = make_flaky(n_failures=2, error=http_error(403))
    assert retry_with_backoff(max_attempts=5)(flaky)(1, y=2) == 3
    assert calls == [(1, 2)] * 3
    assert sleeps == [2, 4]


def test_reraises_last_error_after_max_attempts(sleeps):
    flaky, calls = make_flaky(n_failures=99, error=http_error(403))
    with pytest.raises(HTTPError) as excinfo:
        retry_with_backoff(max_attempts=3)(flaky)(1)
    assert excinfo.value.code == 403
    assert len(calls) == 3
    assert sleeps == [2, 4]  # no sleep after the final attempt


def test_unlisted_exception_is_not_retried(sleeps):
    flaky, calls = make_flaky(n_failures=99, error=ValueError("bad input"))
    with pytest.raises(ValueError):
        retry_with_backoff()(flaky)(1)
    assert len(calls) == 1
    assert sleeps == []


def test_custom_exceptions_and_base(sleeps):
    flaky, _ = make_flaky(n_failures=1, error=ConnectionError())
    assert retry_with_backoff(exceptions=(ConnectionError,), base_seconds=3)(flaky)(1) == 1
    assert sleeps == [3]


def test_wraps_preserves_name_and_docstring():
    def documented():
        """Docstring."""

    decorated = retry_with_backoff()(documented)
    assert decorated.__name__ == "documented"
    assert decorated.__doc__ == "Docstring."


def test_max_attempts_below_one_rejected():
    with pytest.raises(ValueError):
        retry_with_backoff(max_attempts=0)
