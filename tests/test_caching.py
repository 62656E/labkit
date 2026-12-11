from joblib import Memory
import pytest

from labkit.caching import typed_cache


@pytest.fixture
def memory(tmp_path):
    return Memory(location=tmp_path, verbose=0)


def make_counted_add():
    calls = []

    def add(a: int, b: int, verbose: bool = False) -> int:
        calls.append((a, b, verbose))
        return a + b

    return add, calls


def test_second_call_loads_from_cache(memory):
    add, calls = make_counted_add()
    cached_add = typed_cache(memory, add)
    assert cached_add(1, 2) == 3
    assert cached_add(1, 2) == 3
    assert len(calls) == 1


def test_new_arguments_recompute(memory):
    add, calls = make_counted_add()
    cached_add = typed_cache(memory, add)
    cached_add(1, 2)
    assert cached_add(2, 2) == 4
    assert len(calls) == 2


def test_cache_kwargs_passed_to_joblib(memory):
    add, calls = make_counted_add()
    cached_add = typed_cache(memory, add, ignore=["verbose"])
    cached_add(1, 2, verbose=False)
    cached_add(1, 2, verbose=True)  # ignored argument, so still a cache hit
    assert len(calls) == 1


def test_invalid_cache_kwargs_raise_on_first_call(memory):
    add, _ = make_counted_add()
    cached_add = typed_cache(memory, add, ignore=["not_an_argument"])  # joblib checks lazily
    with pytest.raises(ValueError, match="not_an_argument"):
        cached_add(1, 2)
