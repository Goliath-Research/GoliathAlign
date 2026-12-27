"""Unit tests for Illumina FR proper-pair predicate (F1R2 and F2R1)."""

from linear_extend import fm_is_proper_fr_pair
from std.sys import exit


def main():
    var max_is = 1000
    var qlen = 150
    # Inward F1R2 (R1 forward, R2 reverse, pos1 <= pos2)
    if not fm_is_proper_fr_pair(
        0, 100, 0, 0, 0, qlen, 0, 200, 16, 0, 0, qlen, max_is
    ):
        print("FAIL F1R2 inward")
        exit(1)
    # Inward F2R1 (R1 reverse, R2 forward, pos2 <= pos1)
    if not fm_is_proper_fr_pair(
        0, 300, 16, 0, 0, qlen, 0, 100, 0, 0, 0, qlen, max_is
    ):
        print("FAIL F2R1 inward")
        exit(1)
    # FF same strand
    if fm_is_proper_fr_pair(
        0, 100, 0, 0, 0, qlen, 0, 200, 0, 0, 0, qlen, max_is
    ):
        print("FAIL FF should reject")
        exit(1)
    # RR same strand
    if fm_is_proper_fr_pair(
        0, 100, 16, 0, 0, qlen, 0, 200, 16, 0, 0, qlen, max_is
    ):
        print("FAIL RR should reject")
        exit(1)
    # Outward RF (R1 fwd, R2 rev but pos1 > pos2)
    if fm_is_proper_fr_pair(
        0, 400, 0, 0, 0, qlen, 0, 100, 16, 0, 0, qlen, max_is
    ):
        print("FAIL outward F1R2 should reject")
        exit(1)
    # Insert too large
    if fm_is_proper_fr_pair(
        0, 0, 0, 0, 0, qlen, 0, 2000, 16, 0, 0, qlen, max_is
    ):
        print("FAIL insert cap")
        exit(1)
    # Short-fragment read-through FR: identical starts with trailing/leading adapter clips
    if not fm_is_proper_fr_pair(
        0, 200, 0, 0, 30, qlen, 0, 200, 16, 30, 0, qlen, max_is
    ):
        print("FAIL read-through same-start FR")
        exit(1)
    # Short-fragment read-through FR: fwd starts 5 bp past rev due to 5' clip
    if not fm_is_proper_fr_pair(
        0, 205, 0, 5, 25, qlen, 0, 200, 16, 25, 0, qlen, max_is
    ):
        print("FAIL read-through clipped FR")
        exit(1)
    # True outward RF overlapping without matching ends must still be rejected
    if fm_is_proper_fr_pair(
        0, 260, 0, 0, 0, qlen, 0, 200, 16, 0, 0, qlen, max_is
    ):
        print("FAIL overlapping outward RF should reject")
        exit(1)
    print("OK linear_pe_pair")