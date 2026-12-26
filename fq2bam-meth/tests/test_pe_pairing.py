"""Python mirror of fm_is_proper_fr_pair for pytest (must match linear_extend.mojo)."""

from __future__ import annotations


def _mapped_span(qlen: int, sl: int, sr: int) -> int:
    sl = max(0, sl)
    sr = max(0, sr)
    if sl + sr >= qlen:
        return qlen
    return qlen - sl - sr


def _pe_insert_size_abs(
    pos1: int,
    qlen1: int,
    sl1: int,
    sr1: int,
    pos2: int,
    qlen2: int,
    sl2: int,
    sr2: int,
) -> int:
    if pos1 <= pos2:
        return pos2 + _mapped_span(qlen2, sl2, sr2) - pos1
    return pos1 + _mapped_span(qlen1, sl1, sr1) - pos2


def fm_is_proper_fr_pair_py(
    tid1: int,
    pos1_0: int,
    flag1: int,
    sl1: int,
    sr1: int,
    qlen1: int,
    tid2: int,
    pos2_0: int,
    flag2: int,
    sl2: int,
    sr2: int,
    qlen2: int,
    max_insert: int,
) -> bool:
    if tid1 < 0 or tid2 < 0 or tid1 != tid2:
        return False
    if (flag1 & 4) or (flag2 & 4):
        return False
    rev1 = bool(flag1 & 16)
    rev2 = bool(flag2 & 16)
    orient_ok = False
    if (not rev1) and rev2 and pos1_0 <= pos2_0:
        orient_ok = True
    elif rev1 and (not rev2) and pos2_0 <= pos1_0:
        orient_ok = True
    if not orient_ok:
        return False
    isize = _pe_insert_size_abs(pos1_0, qlen1, sl1, sr1, pos2_0, qlen2, sl2, sr2)
    return 0 <= isize <= max_insert


def test_proper_fr_orientations():
    qlen = 150
    max_is = 1000
    assert fm_is_proper_fr_pair_py(0, 100, 0, 0, 0, qlen, 0, 200, 16, 0, 0, qlen, max_is)
    assert fm_is_proper_fr_pair_py(0, 300, 16, 0, 0, qlen, 0, 100, 0, 0, 0, qlen, max_is)
    assert not fm_is_proper_fr_pair_py(0, 100, 0, 0, 0, qlen, 0, 200, 0, 0, 0, qlen, max_is)
    assert not fm_is_proper_fr_pair_py(0, 100, 16, 0, 0, qlen, 0, 200, 16, 0, 0, qlen, max_is)
    assert not fm_is_proper_fr_pair_py(0, 400, 0, 0, 0, qlen, 0, 100, 16, 0, 0, qlen, max_is)
    assert not fm_is_proper_fr_pair_py(1, 100, 0, 0, 0, qlen, 2, 200, 16, 0, 0, qlen, max_is)