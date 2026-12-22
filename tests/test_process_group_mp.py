# -*- coding: utf-8 -*-
"""R68 / M4: real multi-process CPU ProcessGroup self-test (spawn, 2 OS processes)."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
import tgai_go.train as T  # noqa: E402


def test_multiprocess_group_selftest_2_ranks():
    res = T.run_multiprocess_selftest(2, timeout=90)
    assert len(res) == 2
    for r in res:
        assert r.get("ok") is True, r
        assert r["sum"] == [[3.0, 3.0], [3.0, 3.0]]
        assert r["mean"] == [[1.5, 1.5], [1.5, 1.5]]
        assert r["gather"] == [[0, 10], [1, 11]]
        assert r["bcast"] == [1.0, -1.0]
    assert res[0]["rs"] == [[1.0, 3.0], [5.0, 7.0]]
    assert res[1]["rs"] == [[9.0, 11.0], [13.0, 15.0]]
