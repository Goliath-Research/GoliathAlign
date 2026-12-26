"""Regression: GPU-FM BAM emission must not touch CPython under ``parallelize``.

PR #21 called ``_fm_pe_max_insert()`` → ``_env_int`` → ``Python.import_module("os")``
once per read pair inside ``_emit_bam_from_batch``, which runs on a DeviceContext CPU
worker thread overlapping FASTQ I/O. That segfaulted on Python 3.14 (obmalloc /
``PyUnicode_New``) without the GIL.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FM_SRC = ROOT / "fq2bam-meth/src/linear_gpu_fm.mojo"

_FORBIDDEN = re.compile(
    r"\b(_env_int\(|_env_str\(|Python\.import_module|_fm_pe_max_insert\()"
)


def _function_body(source: str, name: str) -> str:
    head = f"def {name}("
    start = source.find(head)
    assert start >= 0, f"missing {head}"
    sig_close = source.find(") raises", start)
    if sig_close < 0:
        sig_close = source.find(") ->", start)
    assert sig_close >= 0, f"missing signature end for {name}"
    body_start = source.find(":", sig_close) + 1
    tail = source[body_start:]
    m = re.search(r"^def ", tail, re.MULTILINE)
    end = body_start + (m.start() if m else len(tail))
    return source[body_start:end]


def _nested_closure_body(source: str, closure_name: str, anchor: str) -> str:
    """Body of ``def <closure_name>`` immediately before ``anchor``."""
    anchor_pos = source.rfind(anchor)
    assert anchor_pos >= 0, f"missing anchor {anchor!r}"
    head = f"def {closure_name}("
    start = source.rfind(head, 0, anchor_pos)
    assert start >= 0, f"missing {head} before {anchor}"
    sig_close = source.find("}:", start)
    assert sig_close >= 0 and sig_close < anchor_pos
    body_start = sig_close + 2
    return source[body_start:anchor_pos]


def test_emit_bam_from_batch_has_no_cpython_calls() -> None:
    text = FM_SRC.read_text(encoding="utf-8")
    body = _function_body(text, "_emit_bam_from_batch")
    hit = _FORBIDDEN.search(body)
    assert hit is None, (
        f"CPython/env helper in _emit_bam_from_batch (parallel worker path): {hit.group(0) if hit else ''}"
    )
    assert "fm_max_insert" in body, "expected hoisted fm_max_insert parameter"


def test_ov_work_closure_has_no_cpython_calls() -> None:
    text = FM_SRC.read_text(encoding="utf-8")
    body = _nested_closure_body(text, "ov_work", "parallelize(ov_work, 2, 2)")
    hit = _FORBIDDEN.search(body)
    assert hit is None, (
        f"CPython/env helper in ov_work closure: {hit.group(0) if hit else ''}"
    )