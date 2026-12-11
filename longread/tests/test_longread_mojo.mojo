# Mojo long-read smoke/unit tests (run in CI with -I gpu-common/src -I longread/src).

from std.collections import List

from gpu_device import select_device
from gpu_kernels import probe_device_context
from longread_align import INVALID_KMER, encode_kmers_device, encode_kmers_host
from longread_core import (
    MinimizerIndex,
    align_one_read,
    banded_edit_cigar,
    cigar_string,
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


def main() raises:
    test_kmer_encoding()
    test_banded_cigar()
    test_align_both_strands()
    test_motif_hist_and_rc()
    print("longread mojo tests passed")
