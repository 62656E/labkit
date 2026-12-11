from collections.abc import Callable
from typing import Any, cast

from joblib import Memory


def typed_cache[F: Callable[..., Any]](memory: Memory, func: F, **cache_kwargs: Any) -> F:
    """
    Preserves typing of joblib cached functions to allow for type checker and IDE type hinting.

    `Memory.cache` returns a joblib `MemorizedFunc`, whose call signature is `(*args, **kwargs)`,
    so type checkers lose the wrapped function's parameters and return type: no hints, and no
    checking of arguments. This casts the cached function back to the type of `func`. Nothing
    changes at run time; the returned object is joblib's ordinary cached function.

    Args:
        memory: The joblib `Memory` that stores the cached results.
        func: The function to cache.
        **cache_kwargs: Passed to `Memory.cache`, e.g. `ignore=["arg_name"]` to leave an
            argument out of the cache key.

    Returns:
        The cached function, typed as `func`.
    """
    return cast(F, memory.cache(func=func, **cache_kwargs))
