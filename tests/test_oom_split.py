import pytest
import torch

from src.models import oom_split


def test_oom_split_halves_until_it_fits():
    calls = []

    def fn(items):
        calls.append(len(items))
        if len(items) > 2:
            raise torch.cuda.OutOfMemoryError("too big")
        return [x * 10 for x in items]

    assert oom_split(fn, [1, 2, 3, 4, 5]) == [10, 20, 30, 40, 50]   # order kept
    assert calls[0] == 5 and max(calls[1:]) <= 3


def test_oom_split_reraises_for_a_single_item():
    def fn(items):
        raise torch.cuda.OutOfMemoryError("never fits")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        oom_split(fn, [1, 2])
