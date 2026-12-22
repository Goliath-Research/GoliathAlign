# Mojo long-read smoke/unit tests (run in CI with -I gpu-common/src -I longread/src).

from std.collections import List

from gpu_device import select_device
from gpu_kernels import probe_device_context
from longread_align import INVALID_KMER, encode_kmers_device, encode_kmers_host
from longread_core import (
    Minimizer,
    MinimizerIndex,
    align_one_read,
    banded_edit_cigar,
    cigar_string,
    minimizers_from_codes,
    reverse_complement_bytes,
)
from motif_engine import evaluate, load_sites, rc_iupac, Sites
from motif_profile import accumulate_kmer_meth_device, accumulate_kmer_meth_host


def _bytes(s: String) -> List[UInt8]:
    var out = List[UInt8]()
    for b in s.as_bytes():
        out.append(b)
    return out^


def _check(cond: Bool, msg: String) raises:
    if not cond:
        raise Error("FAIL: " + msg)


def test_kmer_encoding() raises:
    var codes = encode_kmers_host(_bytes("ACGATCGATN"), 4)
    _check(len(codes) == 7, "7 4-mers")
    _check(codes[0] == 24, "ACGA code")
    _check(codes[6] == INVALID_KMER, "N window invalid")
    var resolved = select_device("auto")
    var backend = probe_device_context(resolved)
    var seq = _bytes("ACGTACGTTTGACNNACGGATCAGTacgt")
    var d = encode_kmers_device(resolved, backend, seq, 5)
    var h = encode_kmers_host(seq, 5)
    _check(len(d) == len(h), "device/host length")
    for i in range(len(h)):
        _check(d[i] == h[i], "device/host k-mer " + String(i))
    print("ok kmer encoding backend=", backend)


def test_banded_cigar() raises:
    var q = _bytes("ACGTACGTAC")
    var r = _bytes("ACGTTACGTAC")
    var res = banded_edit_cigar(q, 0, len(q), r, 0, len(r))
    _check(not res.star, "not star")
    _check(cigar_string(res.runs) == "3M1D7M", "cigar " + cigar_string(res.runs))
    _check(res.nm == 1, "nm")
    print("ok banded cigar")


def test_align_both_strands() raises:
    # Deterministic pseudo-random 3 kb contig.
    var refseq = List[UInt8]()
    var acgt: List[UInt8] = [65, 67, 71, 84]
    var x: UInt64 = 12345
    for _ in range(3000):
        x = x * 6364136223846793005 + 1442695040888963407
        refseq.append(acgt[Int((x >> 33) & 3)])
    var names = List[String]()
    names.append("ctg")
    var seqs = List[List[UInt8]]()
    seqs.append(refseq.copy())
    var index = MinimizerIndex(names^, seqs^, 13, 5)
    var rcodes = encode_kmers_host(refseq, 13)
    index.add_contig_codes(0, rcodes)
    var read = List[UInt8]()
    for i in range(500, 1300):
        read.append(refseq[i])
    var rev = reverse_complement_bytes(read)
    var cf = encode_kmers_host(read, 13)
    var cr = encode_kmers_host(rev, 13)
    var fwd = align_one_read(read, rev, cf, 0, cr, 0, index)
    _check(fwd.flag == 0 and fwd.pos_1based == 501 and fwd.cigar == "800M", "fwd " + fwd.cigar)
    var back = align_one_read(rev, read, cr, 0, cf, 0, index)
    _check(back.flag == 16 and back.pos_1based == 501 and back.cigar == "800M", "rev " + back.cigar)
    print("ok align both strands")


def test_motif_hist_and_rc() raises:
    var m = List[UInt32]()
    var t = List[UInt32]()
    var codes = List[Int32]()
    var meth = List[UInt32]()
    for i in range(8):
        codes.append(Int32(i % 3))
        meth.append(UInt32(i % 2))
    var resolved = select_device("auto")
    var backend = probe_device_context(resolved)
    accumulate_kmer_meth_device(resolved, backend, codes, meth, 4, m, t)
    var hm = List[UInt32]()
    var ht = List[UInt32]()
    accumulate_kmer_meth_host(codes, meth, 4, hm, ht)
    for i in range(4):
        _check(m[i] == hm[i] and t[i] == ht[i], "hist bin " + String(i))
    var rc = rc_iupac(_bytes("GATCRY"))
    _check(String(unsafe_from_utf8=Span(rc)) == "RYGATC", "rc iupac")
    print("ok motif histogram backend=", backend)


def _ref_minimizers(codes: List[UInt32], w: Int) -> List[Minimizer]:
    var n = len(codes)
    var out = List[Minimizer]()
    if n <= 0:
        return out^
    var hashes = List[UInt64]()
    for p in range(n):
        if codes[p] == INVALID_KMER:
            hashes.append(0)
        else:
            var k = UInt64(codes[p])
            k = (~k) + (k << 21)
            k ^= k >> 24
            k = (k + (k << 3)) + (k << 8)
            k ^= k >> 14
            k = (k + (k << 2)) + (k << 4)
            k ^= k >> 28
            k = k + (k << 31)
            hashes.append(k)
    var last = -1
    var win = w if w > 1 else 1
    if n <= win:
        var have = False; var bh: UInt64 = 0; var bp = -1
        for p in range(n):
            if codes[p] != INVALID_KMER and (not have or hashes[p] < bh):
                have = True; bh = hashes[p]; bp = p
        if have: out.append(Minimizer(bh, bp))
        return out^
    for i in range(n - win + 1):
        var have = False; var bh: UInt64 = 0; var bp = -1
        for j in range(i, i + win):
            if codes[j] != INVALID_KMER and (not have or hashes[j] < bh):
                have = True; bh = hashes[j]; bp = j
        if have and bp != last:
            out.append(Minimizer(bh, bp))
            last = bp
    return out^


def test_minimizer_deque_ties() raises:
    # Include N gaps and repeated patterns so equal hashes collide across windows.
    var seq = _bytes("ACGTACGTNNNNACGTACGTACGTCCCCAAAATTTTACGT")
    var codes = encode_kmers_host(seq, 4)
    for w in range(1, 9):
        var got = minimizers_from_codes(codes, 0, len(codes), w)
        var ref_m = _ref_minimizers(codes, w)
        _check(len(got) == len(ref_m), "deque minimizer count w=" + String(w))
        for i in range(len(got)):
            _check(
                got[i].pos == ref_m[i].pos and got[i].hash == ref_m[i].hash,
                "deque minimizer mismatch w=" + String(w) + " i=" + String(i),
            )
    var rc_in = String("ACGTNacgtACGTNacgtACGTNacgtACGTNacgtACGTNacgtACGTNacgt")
    var rc = reverse_complement_bytes(_bytes(rc_in))
    var rc2 = reverse_complement_bytes(rc)
    _check(len(rc2) == 54 and rc2[0] == 65 and rc2[53] == 116, "simd rc roundtrip")
    print("ok minimizer deque and simd rc")


def main() raises:
    test_kmer_encoding()
    test_minimizer_deque_ties()
    test_banded_cigar()
    test_align_both_strands()
    test_motif_hist_and_rc()
    print("longread mojo tests passed")
