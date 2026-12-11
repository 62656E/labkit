from collections.abc import Callable
from functools import wraps
import time
from urllib.error import HTTPError, URLError


def retry_with_backoff[**P, T](
    exceptions: tuple[type[BaseException], ...] = (HTTPError, URLError),
    max_attempts: int = 3,
    base_seconds: float = 2,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Creates a decorator retrying calls that fail with transient errors, waiting longer after each
    failure (exponential backoff).

    The decorated function is tried up to `max_attempts` times in total, sleeping
    `base_seconds ** attempt` seconds after each failed attempt except the last, then the last
    error is re-raised. Exceptions not listed in `exceptions` are raised immediately.

    Used with arguments, e.g. `@retry_with_backoff(max_attempts=5)`, or with the defaults as
    `@retry_with_backoff()`.

    Args:
        exceptions: The exception types that trigger a retry. Defaults to urllib's HTTPError and
            URLError; pass e.g. `requests.exceptions.RequestException` for requests-based calls.
        max_attempts: The total number of attempts, including the first. Must be at least 1.
        base_seconds: The base of the backoff; waits are base_seconds ** 1, ** 2, and so on.

    Returns:
        A decorator applying the retry behaviour to a function.

    Raises:
        ValueError: If `max_attempts` is less than 1.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1. Got {max_attempts}.")

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    time.sleep(base_seconds**attempt)
            raise RuntimeError("Unreachable: retry loop exited without returning or raising.")

        return wrapper

    return decorator
