# MojoMotifProfile engine entrypoint (MIT).
#
# Heavy loops of longread/python/motif_profile.py run here in native Mojo:
#   E  motif mod_pos          -> IUPAC scan of both strands + per-site
#                                methylation accumulation (evaluate_motif core)
#   X  motif mod_pos          -> mark methylated sites explained by a motif
#   W  left right pre suf T x -> oriented-window k-mer methylation histogram
#                                (GPU atomic kernel on CUDA/HIP, host loop on CPU)
# Python keeps only I/O (HDF5 / JSON) and the small candidate bookkeeping.
#
# Sites TSV: contig_idx \t pos_1based \t strand(0='+',1='-') \t mC \t uC,
# in the Python loader's dict order (deduplicated).

from std.collections import List
from std.memory import bitcast
from std.sys import argv
from std.time import perf_counter_ns

from gpu_device import select_device
from gpu_kernels import probe_device_context
from longread_mapper import load_fasta
from motif_profile import accumulate_kmer_meth_device, is_gpu_backend


@always_inline
def iupac_mask(b: UInt8) -> UInt8:
    # A=1 C=2 G=4 T=8
    if b == 65: return 1
    if b == 67: return 2
    if b == 71: return 4
    if b == 84: return 8
    if b == 82: return 5   # R AG
    if b == 89: return 10  # Y CT
    if b == 83: return 6   # S CG
    if b == 87: return 9   # W AT
    if b == 75: return 12  # K GT
    if b == 77: return 3   # M AC
    if b == 66: return 14  # B CGT
    if b == 68: return 13  # D AGT
    if b == 72: return 11  # H ACT
    if b == 86: return 7   # V ACG
    if b == 78: return 15  # N
    return 0


@always_inline
def base_mask(b: UInt8) -> UInt8:
    if b == 65: return 1
    if b == 67: return 2
    if b == 71: return 4
    if b == 84: return 8
    return 0


@always_inline
def base_code(b: UInt8) -> Int:
    if b == 65: return 0
    if b == 67: return 1
    if b == 71: return 2
    if b == 84: return 3
    return -1


def rc_iupac(m: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8]()
    var i = len(m) - 1
    while i >= 0:
        var b = m[i]
        var c = b
        if b == 65: c = 84
        elif b == 84: c = 65
        elif b == 67: c = 71
        elif b == 71: c = 67
        elif b == 82: c = 89
        elif b == 89: c = 82
        elif b == 75: c = 77
        elif b == 77: c = 75
        elif b == 66: c = 86
        elif b == 86: c = 66
        elif b == 68: c = 72
        elif b == 72: c = 68
        out.append(c)
        i -= 1
    return out^


struct Sites(Movable):
    var contig: List[Int]
    var pos: List[Int]
    var strand: List[Int]
    var mc: List[Int]
    var uc: List[Int]
    # dense lookup: per contig, index (pos-1)*2 + strand -> site idx or -1
    var lookup: List[List[Int32]]
    var explained: List[Bool]

    def __init__(out self):
        self.contig = List[Int]()
        self.pos = List[Int]()
        self.strand = List[Int]()
        self.mc = List[Int]()
        self.uc = List[Int]()
        self.lookup = List[List[Int32]]()
        self.explained = List[Bool]()


def _parse_int(data: List[UInt8], s: Int, e: Int) -> Int:
    var v = 0
    var neg = False
    var i = s
    if i < e and data[i] == 45:
        neg = True
        i += 1
    while i < e:
        v = v * 10 + Int(data[i] - 48)
        i += 1
    return -v if neg else v


def load_sites(path: String, seqs: List[List[UInt8]]) raises -> Sites:
    var out = Sites()
    for c in range(len(seqs)):
        out.lookup.append(List[Int32](length=len(seqs[c]) * 2 + 2, fill=-1))
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    var n = len(data)
    var i = 0
    var cols = List[Int](length=5, fill=0)
    while i < n:
        var j = i
        var col = 0
        var start = i
        while j < n and data[j] != 10:
            if data[j] == 9:
                if col < 5:
                    cols[col] = _parse_int(data, start, j)
                col += 1
                start = j + 1
            j += 1
        if j > i:
            if col < 5:
                cols[col] = _parse_int(data, start, j)
            var c = cols[0]
            var p = cols[1]
            var st = cols[2]
            var idx = len(out.pos)
            out.contig.append(c)
            out.pos.append(p)
            out.strand.append(st)
            out.mc.append(cols[3])
            out.uc.append(cols[4])
            out.explained.append(False)
            if p >= 1 and p <= len(seqs[c]):
                out.lookup[c][(p - 1) * 2 + st] = Int32(idx)
        i = j + 1
    return out^


def _match_at(seq: List[UInt8], start: Int, mm: List[UInt8]) -> Bool:
    for j in range(len(mm)):
        if (base_mask(seq[start + j]) & mm[j]) == 0:
            return False
    return True


struct EvalStats(Copyable, Movable):
    var n_sites: Int
    var n_cov: Int
    var n_meth: Int
    var cov_sum: Int
    var frac_sum: Float64

    def __init__(out self):
        self.n_sites = 0
        self.n_cov = 0
        self.n_meth = 0
        self.cov_sum = 0
        self.frac_sum = 0.0


def _visit(mut st: EvalStats, sites: Sites, idx: Int, thr: Float64):
    st.n_sites += 1
    if idx < 0:
        return
    var tot = sites.mc[idx] + sites.uc[idx]
    if tot > 0:
        st.n_cov += 1
        st.cov_sum += tot
        var frac = Float64(sites.mc[idx]) / Float64(tot)
        st.frac_sum += frac
        if frac >= thr:
            st.n_meth += 1


def evaluate(
    motif: List[UInt8], mod_pos: Int, seqs: List[List[UInt8]], mut sites: Sites,
    thr: Float64, mark_explained: Bool,
) -> EvalStats:
    """Same visiting order as Python evaluate_motif (+ hits, then - hits, per contig)."""
    var st = EvalStats()
    var m_len = len(motif)
    var fm = List[UInt8]()
    for b in motif:
        fm.append(iupac_mask(b))
    var rc = rc_iupac(motif)
    var rm = List[UInt8]()
    for b in rc:
        rm.append(iupac_mask(b))
    var rc_off = m_len - mod_pos
    for c in range(len(seqs)):
        ref seq = seqs[c]
        var L = len(seq)
        if L < m_len:
            continue
        for s in range(L - m_len + 1):
            if _match_at(seq, s, fm):
                var p = s + mod_pos
                var idx = Int(sites.lookup[c][(p - 1) * 2 + 0]) if p >= 1 and p <= L else -1
                if mark_explained:
                    if idx >= 0:
                        sites.explained[idx] = True
                else:
                    _visit(st, sites, idx, thr)
        for s in range(L - m_len + 1):
            if _match_at(seq, s, rm):
                var p = s + rc_off + 1
                var idx = Int(sites.lookup[c][(p - 1) * 2 + 1]) if p >= 1 and p <= L else -1
                if mark_explained:
                    if idx >= 0:
                        sites.explained[idx] = True
                else:
                    _visit(st, sites, idx, thr)
    return st^


def _code_to_string(code: Int, pre: Int, suf: Int, spacer: Int) -> String:
    var n = pre + suf
    var b = List[UInt8](length=n, fill=65)
    var acgt: List[UInt8] = [65, 67, 71, 84]
    var c = code
    var i = n - 1
    while i >= 0:
        b[i] = acgt[c & 3]
        c >>= 2
        i -= 1
    var out = List[UInt8]()
    for t in range(pre):
        out.append(b[t])
    for _ in range(spacer):
        out.append(78)
    for t in range(pre, n):
        out.append(b[t])
    return String(unsafe_from_utf8=Span(out))


def window_hist(
    left: Int, right: Int, pre: Int, suf: Int, target: UInt8, exclude_explained: Bool,
    seqs: List[List[UInt8]], sites: Sites, thr: Float64,
    resolved: String, backend: String, mut out: String, job: Int,
) raises:
    """Python discover_denovo_motifs window counting; bins in first-appearance order."""
    var wlen = left + right + 1
    var spacer = wlen - pre - suf
    var n_bins = 1 << (2 * (pre + suf))
    var codes = List[Int32]()
    var meth = List[UInt32]()
    var first = List[Int](length=n_bins, fill=-1)
    var order = List[Int]()
    var win = List[UInt8](length=wlen, fill=0)
    for i in range(len(sites.pos)):
        var c = sites.contig[i]
        ref seq = seqs[c]
        var tot = sites.mc[i] + sites.uc[i]
        var p = sites.pos[i]
        if tot <= 0 or p < 1 or p > len(seq):
            continue
        var is_m = (Float64(sites.mc[i]) / Float64(tot)) >= thr
        if exclude_explained and is_m and sites.explained[i]:
            continue
        var idx = p - 1
        var ok = True
        if sites.strand[i] == 0:
            if idx - left < 0 or idx + right >= len(seq):
                ok = False
            else:
                for t in range(wlen):
                    win[t] = seq[idx - left + t]
        else:
            if idx - right < 0 or idx + left >= len(seq):
                ok = False
            else:
                # reverse complement of seq[idx-right .. idx+left]
                for t in range(wlen):
                    var b = seq[idx + left - t]
                    var r: UInt8 = b
                    if b == 65: r = 84
                    elif b == 84: r = 65
                    elif b == 67: r = 71
                    elif b == 71: r = 67
                    win[t] = r
        if not ok:
            continue
        var code = 0
        var valid = True
        for t in range(wlen):
            var bc = base_code(win[t])
            if bc < 0:
                valid = False
                break
            if t < pre or t >= wlen - suf:
                code = (code << 2) | bc
        if not valid or win[left] != target:
            continue
        codes.append(Int32(code))
        meth.append(UInt32(1) if is_m else UInt32(0))
        if first[code] < 0:
            first[code] = len(codes) - 1
            order.append(code)
    var mc = List[UInt32]()
    var tc = List[UInt32]()
    accumulate_kmer_meth_device(resolved, backend, codes, meth, n_bins, mc, tc)
    for code in order:
        out += "W\t" + String(job) + "\t" + _code_to_string(code, pre, suf, spacer)
        out += "\t" + String(Int(mc[code])) + "\t" + String(Int(tc[code])) + "\n"


def _flag_value(args: List[String], name: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == name or args[i] == "-" + name:
            return args[i + 1]
    return default


def _to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8]()
    for b in s.as_bytes():
        out.append(b)
    return out^


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(len(raw)):
        args.append(String(raw[i]))
    var ref_path = _flag_value(args, "-ref", "")
    var sites_path = _flag_value(args, "-sites", "")
    var jobs_path = _flag_value(args, "-jobs", "")
    var out_path = _flag_value(args, "-out", "")
    var report_path = _flag_value(args, "-report", "")
    var device = _flag_value(args, "-device", "auto")
    var thr = Float64(_flag_value(args, "-threshold", "0.5"))
    if ref_path == "" or sites_path == "" or jobs_path == "" or out_path == "":
        raise Error("usage: motif_engine -ref REF.fa -sites S.tsv -jobs J.tsv -out O.tsv [-report R] [-device D] [-threshold T]")
    var t0 = perf_counter_ns()
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    var dl = device.lower()
    if (dl == "nvidia" or dl == "cuda" or dl == "amd" or dl == "hip" or dl == "rocm") and not is_gpu_backend(backend):
        raise Error("device=" + device + " requested but DeviceContext backend is " + backend + " (no silent CPU fallback)")
    var engine_backend = String("mojo-cpu")
    if backend.startswith("devicecontext-cuda"):
        engine_backend = String("mojo-cuda")
    elif backend.startswith("devicecontext-hip"):
        engine_backend = String("mojo-rocm")

    var names = List[String]()
    var seqs = List[List[UInt8]]()
    load_fasta(ref_path, names, seqs)
    var sites = load_sites(sites_path, seqs)
    var t_load = perf_counter_ns()

    var jobs_text: String
    with open(jobs_path, "r") as f:
        jobs_text = f.read()
    var out = String()
    var job = 0
    var n_e = 0
    var n_w = 0
    for line_ref in jobs_text.split("\n"):
        var line = String(line_ref)
        if line == "":
            continue
        var parts = line.split("\t")
        var op = String(parts[0])
        if op == "E" or op == "X":
            var motif = _to_bytes(String(parts[1]))
            var mpos = Int(String(parts[2]))
            var st = evaluate(motif, mpos, seqs, sites, thr, op == "X")
            if op == "E":
                n_e += 1
                var bits = bitcast[DType.uint64](st.frac_sum)
                out += "E\t" + String(job) + "\t" + String(st.n_sites) + "\t" + String(st.n_cov)
                out += "\t" + String(st.n_meth) + "\t" + String(st.cov_sum) + "\t" + String(bits) + "\n"
        elif op == "W":
            n_w += 1
            var target = _to_bytes(String(parts[5]))[0]
            window_hist(
                Int(String(parts[1])), Int(String(parts[2])), Int(String(parts[3])), Int(String(parts[4])),
                target, String(parts[6]) == "1", seqs, sites, thr, resolved, backend, out, job,
            )
        else:
            raise Error("unknown motif_engine job op: " + op)
        job += 1
    var t_jobs = perf_counter_ns()
    with open(out_path, "w") as f:
        f.write(out)
    if report_path != "":
        var rep = String()
        rep += "engine_backend=" + engine_backend + "\n"
        rep += "device_context=" + backend + "\n"
        rep += "resolved_device=" + resolved + "\n"
        rep += "histogram_stage=" + (String("devicecontext-kernel") if is_gpu_backend(backend) else String("mojo-host")) + "\n"
        rep += "scan_stage=mojo-host\n"
        rep += "sites=" + String(len(sites.pos)) + "\n"
        rep += "eval_jobs=" + String(n_e) + "\n"
        rep += "window_jobs=" + String(n_w) + "\n"
        rep += "ms_load=" + String(Float64(t_load - t0) / 1e6) + "\n"
        rep += "ms_jobs=" + String(Float64(t_jobs - t_load) / 1e6) + "\n"
        with open(report_path, "w") as f:
            f.write(rep)
