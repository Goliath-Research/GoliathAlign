# Seed-and-extend + SAM emit for linear MojoFq2bamMeth.

from std.collections import Dict, List
from std.python import Python

from linear_index import LinearIndex
from linear_seed import extract_kmers, seed_hits
from string_optional import optional_find
from utility import reverse_complement


struct LinearHit(Copyable, Movable):
    var query_name: String
    var flag: Int
    var contig: String
    var pos: Int  # 1-based
    var mapq: Int
    var cigar: String
    var seq: String
    var qual: String
    var rnext: String
    var pnext: Int
    var tlen: Int

    def __init__(
        out self,
        query_name: String,
        flag: Int,
        contig: String,
        pos: Int,
        mapq: Int,
        cigar: String,
        seq: String,
        qual: String = "*",
        rnext: String = "*",
        pnext: Int = 0,
        tlen: Int = 0,
    ):
        self.query_name = query_name
        self.flag = flag
        self.contig = contig
        self.pos = pos
        self.mapq = mapq
        self.cigar = cigar
        self.seq = seq
        self.qual = qual
        self.rnext = rnext
        self.pnext = pnext
        self.tlen = tlen


def _vote_and_verify(
    index: LinearIndex,
    name: String,
    seq: String,
    hits: List[String],
) raises -> LinearHit:
    """K-mer majority vote → gapless verify."""
    var qlen = seq.byte_length()
    if len(hits) == 0:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var counts = Dict[String, Int]()
    for h in hits:
        var parts = h.split(":")
        if len(parts) < 2:
            continue
        var key = String(parts[0]) + ":" + String(parts[1])
        if key in counts:
            counts[key] = counts[key] + 1
        else:
            counts[key] = 1

    var best_key = String("")
    var best_n = 0
    var keys = List[String]()
    for key in counts:
        keys.append(key)
    for key in keys:
        var n = counts[key]
        if n > best_n:
            best_n = n
            best_key = key.copy()

    if best_n <= 0 or best_key.byte_length() == 0:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var bp = best_key.split(":")
    if len(bp) < 2:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")
    var contig = String(bp[0])
    var seed_off = Int(String(bp[1]))
    var window = index.contig_window(contig, seed_off, qlen)
    if window.byte_length() == qlen and window == seq:
        var mq = 20
        if best_n >= 3:
            mq = 40
        if best_n >= 5:
            mq = 60
        return LinearHit(
            name, 0, contig, seed_off + 1, mq, String(qlen) + "M", seq, "*"
        )
    return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")


def _seed_stride() raises -> Int:
    from std.python import Python

    var os_mod = Python.import_module("os")
    var raw = String(os_mod.environ.get("METHYLGRAPHER_LINEAR_SEED_STRIDE", "3"))
    var n = Int(raw)
    if n < 1:
        return 3
    return n


def _upper_byte(b: UInt8) -> UInt8:
    if b >= 97 and b <= 122:
        return b - 32
    return b


def _verify_locus(
    index: LinearIndex,
    name: String,
    seq: String,
    cid: Int,
    start0: Int,
    votes: Int,
    base_flag: Int,
    max_diff: Int,
    max_soft: Int,
    max_indel: Int,
) raises -> LinearHit:
    """Verify a candidate locus with gapless, soft-clip, and single-indel passes."""
    var qlen = seq.byte_length()
    if qlen < 24 or cid < 0 or start0 < 0:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var mq = 20
    if votes >= 3:
        mq = 40
    if votes >= 5:
        mq = 60

    var sb = seq.as_bytes()
    var window = index.contig_window_id(cid, start0, qlen)
    if window.byte_length() == qlen:
        var wb = window.as_bytes()
        var nm = 0
        var i = 0
        while i < qlen:
            if _upper_byte(wb[i]) != _upper_byte(sb[i]):
                nm += 1
            i += 1
        if nm <= max_diff:
            return LinearHit(
                name,
                base_flag,
                index.contig_name(cid),
                start0 + 1,
                mq,
                String(qlen) + "M",
                seq,
                "*",
            )

        # Optimal end soft-clip scan (+1 match, -3 mismatch) within max_soft.
        var lim_l = max_soft
        if lim_l > qlen - 24:
            lim_l = qlen - 24
        var sl = 0
        var score_l = 0
        var il = 0
        while il < lim_l:
            if _upper_byte(wb[il]) == _upper_byte(sb[il]):
                score_l += 1
            else:
                score_l -= 3
            if score_l <= 0:
                sl = il + 1
            il += 1

        var lim_r = max_soft
        if lim_r > qlen - sl - 24:
            lim_r = qlen - sl - 24
        var sr = 0
        var score_r = 0
        var ir = 0
        while ir < lim_r:
            var jr = qlen - 1 - ir
            if _upper_byte(wb[jr]) == _upper_byte(sb[jr]):
                score_r += 1
            else:
                score_r -= 3
            if score_r <= 0:
                sr = ir + 1
            ir += 1

        var alen = qlen - sl - sr
        if alen >= 24:
            var nm_sc = 0
            var jm = sl
            while jm < qlen - sr:
                if _upper_byte(wb[jm]) != _upper_byte(sb[jm]):
                    nm_sc += 1
                jm += 1
            if nm_sc <= max_diff:
                var cigar = String("")
                if sl > 0:
                    cigar = cigar + String(sl) + "S"
                cigar = cigar + String(alen) + "M"
                if sr > 0:
                    cigar = cigar + String(sr) + "S"
                return LinearHit(
                    name,
                    base_flag,
                    index.contig_name(cid),
                    start0 + sl + 1,
                    mq,
                    cigar,
                    seq,
                    "*",
                )

    # Pass B: single 1..max_indel bp deletion or insertion (left- or right-anchored).
    if max_indel > 0:
        var best_cost = max_diff + 1
        var best_pos = 0
        var best_op = 0  # 1 = I, 2 = D
        var best_at = 0
        var best_len = 0
        var dlen = 1
        while dlen <= max_indel:
            var gap_pen = 2 + (dlen // 4)
            # Deletion of dlen ref bases after query offset g (1 <= g < qlen).
            var ds = 0
            while ds < 2:
                var s0 = start0 if ds == 0 else start0 - dlen
                ds += 1
                if s0 < 0:
                    continue
                var w_del = index.contig_window_id(cid, s0, qlen + dlen)
                if w_del.byte_length() != qlen + dlen:
                    continue
                var wd = w_del.as_bytes()
                var pref = List[Int](length=qlen + 1, fill=0)
                var pi = 0
                while pi < qlen:
                    var mm = 0
                    if _upper_byte(wd[pi]) != _upper_byte(sb[pi]):
                        mm = 1
                    pref[pi + 1] = pref[pi] + mm
                    pi += 1
                var suff_mm = 0
                var g = qlen - 1
                while g >= 1:
                    if _upper_byte(wd[g + dlen]) != _upper_byte(sb[g]):
                        suff_mm += 1
                    var cost = gap_pen + pref[g] + suff_mm
                    if cost < best_cost:
                        best_cost = cost
                        best_pos = s0
                        best_op = 2
                        best_at = g
                        best_len = dlen
                    g -= 1

            # Insertion of dlen query bases after query offset g (1 <= g < qlen - dlen).
            if qlen > dlen + 2:
                var ins_n = qlen - dlen
                var is_ = 0
                while is_ < 2:
                    var s0_i = start0 if is_ == 0 else start0 + dlen
                    is_ += 1
                    if s0_i < 0:
                        continue
                    var w_ins = index.contig_window_id(cid, s0_i, ins_n)
                    if w_ins.byte_length() != ins_n:
                        continue
                    var wi = w_ins.as_bytes()
                    var pref_i = List[Int](length=ins_n + 1, fill=0)
                    var qi = 0
                    while qi < ins_n:
                        var mm_i = 0
                        if _upper_byte(wi[qi]) != _upper_byte(sb[qi]):
                            mm_i = 1
                        pref_i[qi + 1] = pref_i[qi] + mm_i
                        qi += 1
                    var suff_i = 0
                    var gi = ins_n - 1
                    while gi >= 1:
                        if _upper_byte(wi[gi]) != _upper_byte(sb[gi + dlen]):
                            suff_i += 1
                        var cost_i = gap_pen + pref_i[gi] + suff_i
                        if cost_i < best_cost:
                            best_cost = cost_i
                            best_pos = s0_i
                            best_op = 1
                            best_at = gi
                            best_len = dlen
                        gi -= 1

            dlen += 1

        if best_cost <= max_diff and best_op != 0:
            var cigar_i: String
            if best_op == 2:
                cigar_i = (
                    String(best_at)
                    + "M"
                    + String(best_len)
                    + "D"
                    + String(qlen - best_at)
                    + "M"
                )
            else:
                cigar_i = (
                    String(best_at)
                    + "M"
                    + String(best_len)
                    + "I"
                    + String(qlen - best_at - best_len)
                    + "M"
                )
            return LinearHit(
                name,
                base_flag,
                index.contig_name(cid),
                best_pos + 1,
                mq,
                cigar_i,
                seq,
                "*",
            )

    return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")


def _extend_dense_strand(
    index: LinearIndex,
    name: String,
    seq: String,
    seed_kmers: List[String],
    stride: Int,
    base_flag: Int,
    occ_cap_override: Int = 0,
) raises -> LinearHit:
    """Vote + gapless/softclip/indel verify on one strand (0=fwd, 16=rc)."""
    var vote = index.vote_dense_seeds(seed_kmers, stride, occ_cap_override)
    if vote.cid >= 0 and vote.votes > 0:
        var os_mod = Python.import_module("os")
        var max_diff = Int(
            String(os_mod.environ.get("METHYLGRAPHER_LINEAR_MAX_DIFF", "14"))
        )
        var max_soft = Int(
            String(os_mod.environ.get("METHYLGRAPHER_LINEAR_MAX_SOFT", "20"))
        )
        var max_indel = Int(
            String(os_mod.environ.get("METHYLGRAPHER_LINEAR_MAX_INDEL", "8"))
        )
        return _verify_locus(
            index,
            name,
            seq,
            vote.cid,
            vote.start,
            vote.votes,
            base_flag,
            max_diff,
            max_soft,
            max_indel,
        )
    return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")


def rescue_mate_dense(
    index: LinearIndex,
    name: String,
    seq: String,
    mate_contig: String,
    mate_pos: Int,
    mate_flag: Int,
) raises -> LinearHit:
    """Mate rescue inside +/-600 bp around an already-mapped paired mate."""
    var qlen = seq.byte_length()
    if not index.dense or qlen < 24 or mate_contig == "*" or mate_pos <= 0:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var cid = -1
    var ci = 0
    while ci < len(index.contig_names):
        if index.contig_names[ci] == mate_contig:
            cid = ci
            break
        ci += 1
    if cid < 0:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var clen = index.contig_length(cid)
    var win_start = mate_pos - 1 - 600
    if win_start < 0:
        win_start = 0
    var win_end = mate_pos - 1 + 600 + qlen
    if win_end > clen:
        win_end = clen
    var win_len = win_end - win_start
    if win_len < qlen:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    var win_seq = index.contig_window_id(cid, win_start, win_len)
    if win_seq.byte_length() != win_len:
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")
    var wb = win_seq.as_bytes()

    var exp_flag = 16 if (mate_flag & 16) == 0 else 0
    var cand_seq = reverse_complement(seq) if exp_flag == 16 else seq
    var qb = cand_seq.as_bytes()

    var ak = 12
    if ak > qlen:
        ak = qlen
    var anchors = List[Int]()
    var ao = 0
    while ao + ak <= qlen:
        anchors.append(ao)
        ao += 6
    if qlen - ak > 0 and (len(anchors) == 0 or anchors[len(anchors) - 1] != qlen - ak):
        anchors.append(qlen - ak)

    var ai = 0
    while ai < len(anchors):
        var q_off = anchors[ai]
        var pos = 0
        var lim = win_len - ak
        while pos <= lim:
            var anchor_ok = True
            var j = 0
            while j < ak:
                if _upper_byte(wb[pos + j]) != _upper_byte(qb[q_off + j]):
                    anchor_ok = False
                    break
                j += 1
            if anchor_ok:
                var cand_start0 = win_start + pos - q_off
                if cand_start0 >= 0:
                    var hit = _verify_locus(
                        index,
                        name,
                        cand_seq,
                        cid,
                        cand_start0,
                        3,
                        exp_flag,
                        16,
                        24,
                        8,
                    )
                    if hit.contig != "*":
                        return hit^
            pos += 1
        ai += 1

    return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")


def extend_read_with_seeds(
    index: LinearIndex,
    name: String,
    seq: String,
    seed_kmers: List[String],
) raises -> LinearHit:
    """Map using GPU/host seed k-mers (wired into hash locate + extend).

    Dense GRCh38 path: rare-kmer vote with occupancy cap + seed-offset
    correction (never expand multi-million posting lists into Strings).
    """
    var qlen = seq.byte_length()

    if index.dense and len(seed_kmers) > 0:
        var stride = _seed_stride()
        var h_fwd = _extend_dense_strand(index, name, seq, seed_kmers, stride, 0)
        if h_fwd.contig != "*":
            return h_fwd^
        var rc = reverse_complement(seq)
        var rc_seeds = extract_kmers(rc, index.k)
        var h_rc = _extend_dense_strand(index, name, rc, rc_seeds, stride, 16)
        if h_rc.contig != "*":
            return h_rc^
        # Pass 2: high-occupancy retry for repetitive k-mers.
        var h_fwd2 = _extend_dense_strand(
            index, name, seq, seed_kmers, stride, 0, 4096
        )
        if h_fwd2.contig != "*":
            return h_fwd2^
        var h_rc2 = _extend_dense_strand(
            index, name, rc, rc_seeds, stride, 16, 4096
        )
        if h_rc2.contig != "*":
            return h_rc2^
        return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")

    # Toy / non-dense: GPU/host k-mers → string postings → gapless verify.
    var hits = List[String]()
    if len(seed_kmers) > 0:
        var stride = _seed_stride()
        var qi = 0
        while qi < len(seed_kmers):
            var found = index.lookup_kmer(seed_kmers[qi])
            for h in found:
                hits.append(h.copy())
            qi += stride
    else:
        hits = seed_hits(index, seq)
    var voted = _vote_and_verify(index, name, seq, hits)
    if voted.contig != "*":
        return voted^

    # Fixture / tiny-index only: exact substring (cap total bases).
    var total = index.total_bases()
    if total > 0 and total <= 2_000_000:
        for c in index.contigs:
            if case .some(off) = optional_find(c.seq, seq):
                return LinearHit(
                    name, 0, c.name, off + 1, 60, String(qlen) + "M", seq, "*"
                )
        var rc = reverse_complement(seq)
        for c in index.contigs:
            if case .some(off2) = optional_find(c.seq, rc):
                return LinearHit(
                    name, 16, c.name, off2 + 1, 60, String(qlen) + "M", seq, "*"
                )
    return LinearHit(name, 4, "*", 0, 0, "*", seq, "*")


def extend_read(index: LinearIndex, name: String, seq: String) raises -> LinearHit:
    """Map one read: exact substring, else k-mer vote + gapless verify."""
    var empty = List[String]()
    return extend_read_with_seeds(index, name, seq, empty)


struct PairedHits(Copyable, Movable):
    var r1: LinearHit
    var r2: LinearHit

    def __init__(out self, r1: LinearHit, r2: LinearHit):
        self.r1 = r1.copy()
        self.r2 = r2.copy()


def _mapped_query_span(qlen: Int, soft_l: Int, soft_r: Int) -> Int:
    var sl = soft_l
    var sr = soft_r
    if sl < 0:
        sl = 0
    if sr < 0:
        sr = 0
    if sl + sr >= qlen:
        return qlen
    return qlen - sl - sr


def _pe_insert_size_abs(
    pos1: Int,
    qlen1: Int,
    sl1: Int,
    sr1: Int,
    pos2: Int,
    qlen2: Int,
    sl2: Int,
    sr2: Int,
) -> Int:
    """Outer fragment size (0-based pos) for an FR pair, BWA-shaped."""
    if pos1 <= pos2:
        return pos2 + _mapped_query_span(qlen2, sl2, sr2) - pos1
    return pos1 + _mapped_query_span(qlen1, sl1, sr1) - pos2


def fm_is_proper_fr_pair(
    tid1: Int,
    pos1_0: Int,
    flag1: Int,
    sl1: Int,
    sr1: Int,
    qlen1: Int,
    tid2: Int,
    pos2_0: Int,
    flag2: Int,
    sl2: Int,
    sr2: Int,
    qlen2: Int,
    max_insert: Int,
) -> Bool:
    """Illumina inward FR (F1R2 / F2R1) including overlapping read-through pairs."""
    if tid1 < 0 or tid2 < 0 or tid1 != tid2:
        return False
    if (flag1 & 4) != 0 or (flag2 & 4) != 0:
        return False
    var rev1 = (flag1 & 16) != 0
    var rev2 = (flag2 & 16) != 0
    if rev1 == rev2:
        return False
    var pf: Int
    var slf: Int
    var spanf: Int
    var pr: Int
    var srr: Int
    var spanr: Int
    if not rev1:
        pf = pos1_0
        slf = sl1 if sl1 > 0 else 0
        spanf = _mapped_query_span(qlen1, sl1, sr1)
        pr = pos2_0
        srr = sr2 if sr2 > 0 else 0
        spanr = _mapped_query_span(qlen2, sl2, sr2)
    else:
        pf = pos2_0
        slf = sl2 if sl2 > 0 else 0
        spanf = _mapped_query_span(qlen2, sl2, sr2)
        pr = pos1_0
        srr = sr1 if sr1 > 0 else 0
        spanr = _mapped_query_span(qlen1, sl1, sr1)
    var endf = pf + spanf
    var endr = pr + spanr
    var orient_ok = False
    if pf <= pr:
        orient_ok = True
    elif (
        pf > pr
        and pf < endr
        and pf - slf <= pr + 10
        and endf <= endr + srr + 10
    ):
        # Short bisulfite read-through overlap with optional adapter/5' clipping.
        orient_ok = True
    if not orient_ok:
        return False
    var left = pf if pf <= pr else pr
    var right = endf if endf >= endr else endr
    var isize = right - left
    return isize >= 0 and isize <= max_insert


def pair_hits(h1: LinearHit, h2: LinearHit) raises -> PairedHits:
    """Set PE flags / mate fields; proper-pair (0x2) only for FR + insert window."""
    var max_is = 1000
    var a = h1.copy()
    var b = h2.copy()
    a.flag = a.flag | 1 | 64  # paired + read1
    b.flag = b.flag | 1 | 128  # paired + read2
    if a.contig != "*" and b.contig != "*":
        if a.contig == b.contig:
            a.rnext = "="
            b.rnext = "="
        else:
            a.rnext = b.contig
            b.rnext = a.contig
            a.tlen = 0
            b.tlen = 0
        a.pnext = b.pos
        b.pnext = a.pos
        if a.contig == b.contig:
            var qlen1 = a.seq.byte_length()
            var qlen2 = b.seq.byte_length()
            var pos1_0 = a.pos - 1
            var pos2_0 = b.pos - 1
            if fm_is_proper_fr_pair(
                0,
                pos1_0,
                a.flag,
                0,
                0,
                qlen1,
                0,
                pos2_0,
                b.flag,
                0,
                0,
                qlen2,
                max_is,
            ):
                a.flag = a.flag | 2
                b.flag = b.flag | 2
                var tlen = b.pos - a.pos
                if tlen < 0:
                    tlen = -tlen
                tlen = tlen + qlen2
                if a.pos <= b.pos:
                    a.tlen = tlen
                    b.tlen = -tlen
                else:
                    a.tlen = -tlen
                    b.tlen = tlen
            else:
                var tlen = _pe_insert_size_abs(
                    pos1_0, qlen1, 0, 0, pos2_0, qlen2, 0, 0
                )
                if a.pos <= b.pos:
                    a.tlen = tlen
                    b.tlen = -tlen
                else:
                    a.tlen = -tlen
                    b.tlen = tlen
    else:
        # SAM 0x8 = next segment in the template unmapped (set on the mate).
        if a.contig == "*":
            b.flag = b.flag | 8
        if b.contig == "*":
            a.flag = a.flag | 8
        if a.contig != "*":
            b.rnext = a.contig
            b.pnext = a.pos
        if b.contig != "*":
            a.rnext = b.contig
            a.pnext = b.pos
    return PairedHits(a, b)


def hit_to_sam_line(h: LinearHit) -> String:
    return (
        h.query_name
        + "\t"
        + String(h.flag)
        + "\t"
        + h.contig
        + "\t"
        + String(h.pos)
        + "\t"
        + String(h.mapq)
        + "\t"
        + h.cigar
        + "\t"
        + h.rnext
        + "\t"
        + String(h.pnext)
        + "\t"
        + String(h.tlen)
        + "\t"
        + h.seq
        + "\t"
        + h.qual
    )
