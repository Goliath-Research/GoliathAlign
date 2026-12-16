# MojoLongReadAlign core (MIT): minimizer index, diagonal chaining, banded
# edit-distance CIGAR. Native Mojo port of longread/python/longread_align.py;
# results are identical to the Python reference engine (parity-tested in
# longread/tests/test_longread_align.py and on real E. coli Nanopore reads).

from std.collections import Dict, List
from std.memory import Pointer

from longread_align import INVALID_KMER

comptime CIG_M: UInt8 = 77  # 'M'
comptime CIG_I: UInt8 = 73  # 'I'
comptime CIG_D: UInt8 = 68  # 'D'
comptime CIG_S: UInt8 = 83  # 'S'
comptime OP_ABSENT: UInt8 = 0
comptime OP_START: UInt8 = 1
comptime COST_INF: Int = 1000000000
comptime MAX_BUCKET_HITS = 128
comptime DP_BAND = 32
comptime DP_MAX_SLICE = 4096
comptime DP_CHUNK = 1024

@always_inline
def wang_hash(key_in: UInt64) -> UInt64:
    """64-bit Wang hash; wrapping UInt64 arithmetic == Python's & 2**64-1."""
    var key = key_in
    key = (~key) + (key << 21)
    key ^= key >> 24
    key = (key + (key << 3)) + (key << 8)
    key ^= key >> 14
    key = (key + (key << 2)) + (key << 4)
    key ^= key >> 28
    key = key + (key << 31)
    return key

@fieldwise_init
struct Minimizer(Copyable, Movable, ImplicitlyCopyable):
    var hash: UInt64
    var pos: Int

def minimizers_from_codes(
    codes: List[UInt32], start: Int, n_kmers: Int, w: Int
) -> List[Minimizer]:
    """Python ``extract_minimizers`` over codes[start : start + n_kmers]."""
    var out = List[Minimizer]()
    if n_kmers <= 0:
        return out^
    var win = w if w > 1 else 1
    var hashes = List[UInt64]()
    var valid = List[Bool]()
    hashes.reserve(n_kmers)
    valid.reserve(n_kmers)
    for p in range(n_kmers):
        var c = codes[start + p]
        if c == INVALID_KMER:
            hashes.append(0)
            valid.append(False)
        else:
            hashes.append(wang_hash(UInt64(c)))
            valid.append(True)
    if n_kmers <= win:
        var have = False
        var best_h: UInt64 = 0
        var best_p = -1
        for p in range(n_kmers):
            if valid[p] and (not have or hashes[p] < best_h):
                have = True
                best_h = hashes[p]
                best_p = p
        if have:
            out.append(Minimizer(best_h, best_p))
        return out^
    # O(n) monotonic deque preserving exact leftmost-minimum tie-breaking
    # (pop strictly > from back so earlier equal hashes stay ahead at head).
    var dq = List[Int](length=n_kmers, fill=0)
    var head = 0
    var tail = 0
    var last_pos = -1
    for p in range(n_kmers):
        if valid[p]:
            var hp = hashes[p]
            while tail > head and hashes[dq[tail - 1]] > hp:
                tail -= 1
            dq[tail] = p
            tail += 1
        var min_keep = p - win + 1
        while tail > head and dq[head] < min_keep:
            head += 1
        if p >= win - 1 and tail > head:
            var best_p = dq[head]
            if best_p != last_pos:
                out.append(Minimizer(hashes[best_p], best_p))
                last_pos = best_p
    return out^

struct MinimizerIndex(Movable):
    var names: List[String]
    var seqs: List[List[UInt8]]
    var k: Int
    var w: Int
    # hash -> packed (contig_idx << 40) | pos, insertion order = contig, pos
    var buckets: Dict[UInt64, List[Int]]

    def __init__(out self, var names: List[String], var seqs: List[List[UInt8]], k: Int, w: Int):
        self.names = names^
        self.seqs = seqs^
        self.k = k
        self.w = w
        self.buckets = Dict[UInt64, List[Int]]()

    def add_contig_codes(mut self, contig_idx: Int, codes: List[UInt32]) raises:
        var n_kmers = len(codes)
        var mins = minimizers_from_codes(codes, 0, n_kmers, self.w)
        for m in mins:
            var packed = (contig_idx << 40) | m.pos
            if m.hash in self.buckets:
                self.buckets[m.hash].append(packed)
            else:
                var l = List[Int]()
                l.append(packed)
                self.buckets[m.hash] = l^

def effective_k(seqs: List[List[UInt8]], k: Int) -> Int:
    """Python MinimizerIndex.build: eff_k = min(k, max(5, min contig length))."""
    var min_len = -1
    for s in seqs:
        if min_len < 0 or len(s) < min_len:
            min_len = len(s)
    var floor5 = min_len if min_len > 5 else 5
    return k if k < floor5 else floor5

@fieldwise_init
struct Anchor(Copyable, Movable, ImplicitlyCopyable):
    var r: Int
    var q: Int

struct Chain(Copyable, Movable):
    var contig: Int
    var is_rev: Bool
    var anchors: List[Anchor]
    var score: Int

    def __init__(out self, contig: Int, is_rev: Bool, var anchors: List[Anchor]):
        self.contig = contig
        self.is_rev = is_rev
        self.score = len(anchors)
        self.anchors = anchors^

@fieldwise_init
struct Hit(Copyable, Movable, ImplicitlyCopyable):
    var diag: Int
    var r: Int
    var q: Int

comptime _DIAG_OFFSET = 1 << 36
comptime _ORD_BITS = 26

def _finalize_cluster(contig: Int, is_rev: Bool, cluster: List[Hit], mut chains: List[Chain]):
    if len(cluster) == 0:
        return
    var diags = List[Int]()
    for h in cluster:
        diags.append(h.diag)
    sort(diags)
    var med = diags[len(diags) // 2]
    # tight sorted by (q, r)
    var keys = List[Int]()
    for h in cluster:
        var d = h.diag - med
        if d < 0:
            d = -d
        if d <= 24:
            keys.append((h.q << 32) | h.r)
    if len(keys) == 0:
        return
    sort(keys)
    var collinear = List[Anchor]()
    var last_r = -1
    var last_q = -1
    for key in keys:
        var q = key >> 32
        var r = key & 0xFFFFFFFF
        if r > last_r and q > last_q:
            collinear.append(Anchor(r, q))
            last_r = r
            last_q = q
    if len(collinear) == 0:
        return
    chains.append(Chain(contig, is_rev, collinear^))

def chain_strand(
    codes: List[UInt32], start: Int, n_kmers: Int, is_rev: Bool, index: MinimizerIndex,
    mut chains: List[Chain],
) raises:
    var mins = minimizers_from_codes(codes, start, n_kmers, index.w)
    if len(mins) == 0:
        return
    var n_contigs = len(index.names)
    var per_contig = List[List[Hit]]()
    for _ in range(n_contigs):
        per_contig.append(List[Hit]())
    var contig_order = List[Int]()
    for m in mins:
        if m.hash not in index.buckets:
            continue
        ref locs = index.buckets[m.hash]
        if len(locs) == 0 or len(locs) > MAX_BUCKET_HITS:
            continue
        for packed in locs:
            var c = packed >> 40
            var rpos = packed & ((1 << 40) - 1)
            if len(per_contig[c]) == 0:
                contig_order.append(c)
            per_contig[c].append(Hit(rpos - m.pos, rpos, m.pos))
    for c in contig_order:
        ref hits = per_contig[c]
        # Stable sort by diagonal (Python list.sort is stable).
        var keys = List[Int]()
        for i in range(len(hits)):
            keys.append(((hits[i].diag + _DIAG_OFFSET) << _ORD_BITS) | i)
        sort(keys)
        var cluster = List[Hit]()
        var anchor_diag = hits[keys[0] & ((1 << _ORD_BITS) - 1)].diag
        for key in keys:
            var h = hits[key & ((1 << _ORD_BITS) - 1)]
            var dd = h.diag - anchor_diag
            if dd < 0:
                dd = -dd
            if dd <= 32:
                cluster.append(h)
            else:
                _finalize_cluster(c, is_rev, cluster, chains)
                cluster = List[Hit]()
                cluster.append(h)
                anchor_diag = h.diag
        if len(cluster) > 0:
            _finalize_cluster(c, is_rev, cluster, chains)

@fieldwise_init
struct CigarRun(Copyable, Movable, ImplicitlyCopyable):
    var n: Int
    var op: UInt8

def _push_run(mut runs: List[CigarRun], n: Int, op: UInt8):
    if n <= 0:
        return
    if len(runs) > 0 and runs[len(runs) - 1].op == op:
        runs[len(runs) - 1].n += n
    else:
        runs.append(CigarRun(n, op))

struct EditResult(Movable):
    var runs: List[CigarRun]
    var star: Bool
    var matches: Int
    var nm: Int

    def __init__(out self, var runs: List[CigarRun], star: Bool, matches: Int, nm: Int):
        self.runs = runs^
        self.star = star
        self.matches = matches
        self.nm = nm

def _slices_equal(q: List[UInt8], qs: Int, qn: Int, r: List[UInt8], rs: Int, rn: Int) -> Bool:
    if qn != rn:
        return False
    if qn == 0:
        return True
    var qp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(q.unsafe_ptr()) + qs)
    var rp = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(r.unsafe_ptr()) + rs)
    var i = 0
    while i + 32 <= qn:
        if not qp.unsafe_load[width=32](i).eq(rp.unsafe_load[width=32](i)).reduce_and():
            return False
        i += 32
    while i < qn:
        if qp[unsafe_offset=i] != rp[unsafe_offset=i]:
            return False
        i += 1
    return True

def banded_edit_cigar(
    q: List[UInt8], qs: Int, n: Int, r: List[UInt8], rs: Int, m: Int, band: Int = DP_BAND
) -> EditResult:
    """Python ``_banded_edit_cigar`` on q[qs:qs+n] vs r[rs:rs+m] (same tie-breaks)."""
    if n == m and _slices_equal(q, qs, n, r, rs, m):
        var runs = List[CigarRun]()
        runs.append(CigarRun(n, CIG_M))
        return EditResult(runs^, False, n, 0)
    if n == 0 or m == 0:
        return EditResult(List[CigarRun](), True, 0, n if n > m else m)

    if (n if n > m else m) > DP_MAX_SLICE:
        var runs = List[CigarRun]()
        var tot_m = 0
        var tot_nm = 0
        var qi = 0
        var ri = 0
        while qi < n and ri < m:
            var qn = n - qi if n - qi < DP_CHUNK else DP_CHUNK
            var rn = m - ri if m - ri < DP_CHUNK else DP_CHUNK
            var sub = banded_edit_cigar(q, qs + qi, qn, r, rs + ri, rn, band)
            for run in sub.runs:
                _push_run(runs, run.n, run.op)
            tot_m += sub.matches
            tot_nm += sub.nm
            qi += qn
            ri += rn
        if qi < n:
            _push_run(runs, n - qi, CIG_I)
            tot_nm += n - qi
        if ri < m:
            _push_run(runs, m - ri, CIG_D)
            tot_nm += m - ri
        return EditResult(runs^, False, tot_m, tot_nm)

    var width = band
    var row_w = 2 * width + 1
    var cells = (n + 1) * row_w
    var cost = List[Int](length=cells, fill=0)
    var op = List[UInt8](length=cells, fill=OP_ABSENT)
    # Row 0: j in [0, min(width, m)], offset o = j - i + width.
    var r0_hi = width if width < m else m
    for d in range(r0_hi + 1):
        cost[d + width] = d * 2
        op[d + width] = CIG_D
    cost[width] = 0
    op[width] = OP_START

    for i in range(1, n + 1):
        var j_lo = i - width if i - width > 0 else 0
        var j_hi = m if m < i + width else i + width
        var q_ch = q[qs + i - 1]
        var base = i * row_w
        var prev = (i - 1) * row_w
        for j in range(j_lo, j_hi + 1):
            var o = j - i + width
            var best_cost = COST_INF
            var best_op = CIG_M
            # Diagonal: prev row key j-1 -> same offset o.
            if j - 1 >= 0 and op[prev + o] != OP_ABSENT:
                var c = cost[prev + o] + (0 if q_ch == r[rs + j - 1] else 1)
                if c < best_cost:
                    best_cost = c
                    best_op = CIG_M
            # Insertion: prev row key j -> offset o + 1.
            if o + 1 < row_w and op[prev + o + 1] != OP_ABSENT:
                var c = cost[prev + o + 1] + 2
                if c < best_cost:
                    best_cost = c
                    best_op = CIG_I
            # Deletion: this row key j-1 -> offset o - 1.
            if o - 1 >= 0 and op[base + o - 1] != OP_ABSENT:
                var c = cost[base + o - 1] + 2
                if c < best_cost:
                    best_cost = c
                    best_op = CIG_D
            cost[base + o] = best_cost
            op[base + o] = best_op

    var last = n * row_w
    var end_j = -1
    var m_off = m - n + width
    if m_off >= 0 and m_off < row_w and op[last + m_off] != OP_ABSENT:
        end_j = m
    else:
        var any_present = False
        var best = 0
        for o in range(row_w):
            if op[last + o] != OP_ABSENT:
                if not any_present or cost[last + o] < best:
                    any_present = True
                    best = cost[last + o]
                    end_j = o + n - width
        if not any_present:
            var l_min = n if n < m else m
            var runs = List[CigarRun]()
            runs.append(CigarRun(l_min, CIG_M))
            if n > l_min:
                runs.append(CigarRun(n - l_min, CIG_I))
            if m > l_min:
                runs.append(CigarRun(m - l_min, CIG_D))
            var mt = 0
            for t in range(l_min):
                if q[qs + t] == r[rs + t]:
                    mt += 1
            var diff = n - m if n > m else m - n
            return EditResult(runs^, False, mt, (l_min - mt) + diff)

    # Traceback (ops collected reversed, then reversed like Python).
    var raw = List[UInt8]()
    for _ in range(m - end_j):
        raw.append(CIG_D)
    var ci = n
    var cj = end_j
    var matches = 0
    var nm = 0
    while ci > 0 or cj > 0:
        var o = cj - ci + width
        var cur: UInt8
        if o >= 0 and o < row_w and op[ci * row_w + o] != OP_ABSENT:
            cur = op[ci * row_w + o]
        else:
            cur = CIG_I if ci > 0 else CIG_D
        if cur == CIG_M:
            if q[qs + ci - 1] == r[rs + cj - 1]:
                matches += 1
            else:
                nm += 1
            raw.append(CIG_M)
            ci -= 1
            cj -= 1
        elif cur == CIG_I:
            nm += 1
            raw.append(CIG_I)
            ci -= 1
        else:
            nm += 1
            raw.append(CIG_D)
            cj -= 1
    var runs = List[CigarRun]()
    var t = len(raw) - 1
    while t >= 0:
        _push_run(runs, 1, raw[t])
        t -= 1
    return EditResult(runs^, False, matches, nm)

def cigar_string(runs: List[CigarRun]) -> String:
    var s = String()
    for run in runs:
        s += String(run.n)
        var b = List[UInt8]()
        b.append(run.op)
        s += String(unsafe_from_utf8=Span(b))
    return s

@always_inline
def round_half_even(x: Float64) -> Int:
    """Python3 ``round(x)`` (banker's rounding) for non-negative x."""
    var f = Int(x)
    var frac = x - Float64(f)
    if frac > 0.5:
        return f + 1
    if frac < 0.5:
        return f
    return f if f % 2 == 0 else f + 1

struct AlignOut(Copyable, Movable):
    var flag: Int
    var contig: Int
    var pos_1based: Int
    var mapq: Int
    var cigar: String
    var nm: Int
    var score: Int

    def __init__(out self, flag: Int, contig: Int, pos_1based: Int, mapq: Int, cigar: String, nm: Int, score: Int):
        self.flag = flag
        self.contig = contig
        self.pos_1based = pos_1based
        self.mapq = mapq
        self.cigar = cigar
        self.nm = nm
        self.score = score

    @staticmethod
    def unmapped() -> AlignOut:
        return AlignOut(4, -1, 0, 0, String("*"), -1, -1)

def reverse_complement_bytes(seq: List[UInt8]) -> List[UInt8]:
    """Python ``str.translate(ACGTNacgtn -> TGCANtgcan)[::-1]``."""
    var n = len(seq)
    var out = List[UInt8](length=n, fill=UInt8(0))
    if n == 0:
        return out^
    for k in range(n):
        out[k] = seq[n - 1 - k]
    var op = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    var i = 0
    while i + 32 <= n:
        var v = op.unsafe_load[width=32](i)
        var r = v.eq(65).select(SIMD[DType.uint8, 32](84), v)
        r = v.eq(84).select(SIMD[DType.uint8, 32](65), r)
        r = v.eq(67).select(SIMD[DType.uint8, 32](71), r)
        r = v.eq(71).select(SIMD[DType.uint8, 32](67), r)
        r = v.eq(97).select(SIMD[DType.uint8, 32](116), r)
        r = v.eq(116).select(SIMD[DType.uint8, 32](97), r)
        r = v.eq(99).select(SIMD[DType.uint8, 32](103), r)
        r = v.eq(103).select(SIMD[DType.uint8, 32](99), r)
        op.unsafe_store[width=32](i, r)
        i += 32
    while i < n:
        var b = out[i]
        if b == 65:
            b = 84
        elif b == 84:
            b = 65
        elif b == 67:
            b = 71
        elif b == 71:
            b = 67
        elif b == 97:
            b = 116
        elif b == 116:
            b = 97
        elif b == 99:
            b = 103
        elif b == 103:
            b = 99
        out[i] = b
        i += 1
    return out^

def align_one_read(
    seq_fwd: List[UInt8], seq_rev: List[UInt8],
    codes_fwd: List[UInt32], fwd_start: Int,
    codes_rev: List[UInt32], rev_start: Int,
    index: MinimizerIndex,
) raises -> AlignOut:
    """Python ``align_one_read`` core. Codes come from encode_kmers_device."""
    var read_len = len(seq_fwd)
    var k = index.k
    var n_kmers = read_len - k + 1 if read_len >= k else 0
    var chains = List[Chain]()
    chain_strand(codes_fwd, fwd_start, n_kmers, False, index, chains)
    chain_strand(codes_rev, rev_start, n_kmers, True, index, chains)
    var min_score = 1 if read_len < 120 else 2
    if len(chains) == 0:
        return AlignOut.unmapped()
    # Stable sort by score descending.
    var keys = List[Int]()
    for i in range(len(chains)):
        keys.append(((1 << 30) - chains[i].score) << 32 | i)
    sort(keys)
    ref best = chains[keys[0] & 0xFFFFFFFF]
    if best.score < min_score:
        return AlignOut.unmapped()
    var second_score = chains[keys[1] & 0xFFFFFFFF].score if len(keys) > 1 else 0
    var is_rev = best.is_rev
    ref ref_seq = index.seqs[best.contig]

    var first_r = best.anchors[0].r
    var first_q = best.anchors[0].q
    var last_r = best.anchors[len(best.anchors) - 1].r
    var last_q = best.anchors[len(best.anchors) - 1].q

    var left_pad = first_q if first_q < first_r else first_r
    var q_start = first_q - left_pad
    var r_start = first_r - left_pad
    var right_rem_q = read_len - (last_q + k)
    var right_rem_r = len(ref_seq) - (last_r + k)
    var rem = right_rem_q if right_rem_q < right_rem_r else right_rem_r
    var r_end = last_r + k + rem
    var q_end = last_q + k + rem
    # Python slicing clamps to [0, len]; mirror it.
    var qn = q_end - q_start
    if q_end > read_len:
        qn = read_len - q_start
    var rn = r_end - r_start
    if r_end > len(ref_seq):
        rn = len(ref_seq) - r_start
    if qn < 0:
        qn = 0
    if rn < 0:
        rn = 0

    var res: EditResult
    if is_rev:
        res = banded_edit_cigar(seq_rev, q_start, qn, ref_seq, r_start, rn)
    else:
        res = banded_edit_cigar(seq_fwd, q_start, qn, ref_seq, r_start, rn)
    if res.star:
        return AlignOut.unmapped()
    var span_len = qn if qn > rn else rn
    if span_len > 0 and (Float64(res.matches) / Float64(span_len)) < 0.65:
        return AlignOut.unmapped()

    var cig = String()
    if q_start > 0:
        cig += String(q_start) + "S"
    cig += cigar_string(res.runs)
    if q_end < read_len:
        cig += String(read_len - q_end) + "S"

    var mapq: Int
    if second_score <= 0:
        mapq = 60
    else:
        var denom = best.score if best.score > 1 else 1
        var ratio = Float64(best.score - second_score) / Float64(denom)
        var rq = round_half_even(60.0 * ratio)
        mapq = rq if rq < 60 else 60
        if mapq < 1:
            mapq = 1
    return AlignOut(16 if is_rev else 0, best.contig, r_start + 1, mapq, cig, res.nm, res.matches)
