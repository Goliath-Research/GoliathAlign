# MojoLongReadAlign engine entrypoint (MIT).
#
# Reads a reference FASTA and a normalized reads TSV
# (qname \t template_seq \t qual [\t tags...]) written by
# longread/python/longread_align.py, then runs k-mer encoding on the probed
# backend (CUDA / HIP DeviceContext kernel, or native Mojo host loop on CPU),
# minimizer indexing, diagonal chaining and banded edit-distance CIGAR in
# native Mojo. Emits one result row per read:
#   read_idx \t flag \t contig_idx \t pos_1based \t mapq \t cigar \t nm \t as
# plus a key=value report file naming the backend that actually executed.

from max.algorithm import parallelize
from std.collections import List
from std.memory import Pointer
from std.sys import argv
from std.time import perf_counter_ns

from gpu_device import select_device
from gpu_kernels import probe_device_context
from longread_align import encode_kmers_device, is_gpu_backend
from longread_core import (
    AlignOut,
    MinimizerIndex,
    align_one_read,
    effective_k,
    reverse_complement_bytes,
)


def _upper(b: UInt8) -> UInt8:
    if b >= 97 and b <= 122:
        return b - 32
    return b


def load_fasta(path: String, mut names: List[String], mut seqs: List[List[UInt8]]) raises:
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    var n = len(data)
    var i = 0
    var cur = List[UInt8]()
    var have = False
    while i < n:
        var j = i
        while j < n and data[j] != 10:
            j += 1
        var e = j
        while e > i and (data[e - 1] == 13 or data[e - 1] == 32 or data[e - 1] == 9):
            e -= 1
        var s = i
        while s < e and (data[s] == 32 or data[s] == 9):
            s += 1
        if e > s:
            if data[s] == 62:  # '>'
                if have:
                    seqs.append(cur^)
                    cur = List[UInt8]()
                var t = s + 1
                while t < e and data[t] != 32 and data[t] != 9:
                    t += 1
                names.append(String(unsafe_from_utf8=Span(data)[s + 1 : t]))
                have = True
            else:
                for p in range(s, e):
                    cur.append(_upper(data[p]))
        i = j + 1
    if have:
        seqs.append(cur^)
    if len(names) == 0:
        raise Error("Reference FASTA contains no contigs: " + path)


struct ReadBatch(Movable):
    var seqs: List[List[UInt8]]

    def __init__(out self):
        self.seqs = List[List[UInt8]]()


def load_reads_tsv(path: String) raises -> ReadBatch:
    """Second column of each line is the template sequence (upper-cased)."""
    var out = ReadBatch()
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    var n = len(data)
    var i = 0
    while i < n:
        var j = i
        while j < n and data[j] != 10:
            j += 1
        if j > i:
            var t1 = i
            while t1 < j and data[t1] != 9:
                t1 += 1
            var t2 = t1 + 1
            while t2 < j and data[t2] != 9:
                t2 += 1
            var seq = List[UInt8]()
            if t1 < j:
                seq.reserve(t2 - t1 - 1)
                for p in range(t1 + 1, t2):
                    seq.append(_upper(data[p]))
            out.seqs.append(seq^)
        i = j + 1
    return out^


def _flag_value(args: List[String], name: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == name or args[i] == "-" + name:
            return args[i + 1]
    return default


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(len(raw)):
        args.append(String(raw[i]))
    var ref_path = _flag_value(args, "-ref", "")
    var reads_path = _flag_value(args, "-reads", "")
    var out_path = _flag_value(args, "-out", "")
    var report_path = _flag_value(args, "-report", "")
    var device = _flag_value(args, "-device", "auto")
    var k_req = Int(_flag_value(args, "-k", "13"))
    var w = Int(_flag_value(args, "-w", "5"))
    if ref_path == "" or reads_path == "" or out_path == "":
        raise Error("usage: longread_mapper -ref REF.fa -reads READS.tsv -out OUT.tsv [-report R] [-device D] [-k K] [-w W]")

    var t0 = perf_counter_ns()
    var resolved = select_device(device)
    var backend = probe_device_context(resolved)
    var dev_lower = device.lower()
    if (
        dev_lower == "nvidia"
        or dev_lower == "cuda"
        or dev_lower == "amd"
        or dev_lower == "hip"
        or dev_lower == "rocm"
        or dev_lower == "apple"
        or dev_lower == "metal"
    ) and not is_gpu_backend(backend):
        raise Error("device=" + device + " requested but DeviceContext backend is " + backend + " (no silent CPU fallback)")
    var engine_backend = String("mojo-cpu")
    if backend.startswith("devicecontext-cuda"):
        engine_backend = String("mojo-cuda")
    elif backend.startswith("devicecontext-hip"):
        engine_backend = String("mojo-rocm")
    elif backend.startswith("devicecontext-metal"):
        engine_backend = String("mojo-metal")

    var names = List[String]()
    var seqs = List[List[UInt8]]()
    load_fasta(ref_path, names, seqs)
    var k = effective_k(seqs, k_req)
    var t_ref = perf_counter_ns()

    var index = MinimizerIndex(names^, seqs^, k, w)
    for c in range(len(index.seqs)):
        var codes = encode_kmers_device(resolved, backend, index.seqs[c], k)
        index.add_contig_codes(c, codes)
    var t_index = perf_counter_ns()

    var batch = load_reads_tsv(reads_path)
    var n_reads = len(batch.seqs)
    # One concatenated buffer (fwd reads, then rev-comp reads) -> one kernel
    # launch. Windows crossing read boundaries are never read back.
    var all_bases = List[UInt8]()
    var fwd_off = List[Int]()
    var rev_off = List[Int]()
    var revs = List[List[UInt8]]()
    for r in range(n_reads):
        fwd_off.append(len(all_bases))
        all_bases.extend(Span(batch.seqs[r]))
    for r in range(n_reads):
        var rc = reverse_complement_bytes(batch.seqs[r])
        rev_off.append(len(all_bases))
        all_bases.extend(Span(rc))
        revs.append(rc^)
    var codes_all = encode_kmers_device(resolved, backend, all_bases, k)
    var t_encode = perf_counter_ns()

    var rows = List[String](length=n_reads, fill=String(""))
    var mapped_flags = List[UInt8](length=n_reads, fill=UInt8(0))
    var errors = List[String](length=n_reads, fill=String(""))
    var seqs_addr = Int(Pointer(to=batch.seqs))
    var revs_addr = Int(Pointer(to=revs))
    var codes_addr = Int(Pointer(to=codes_all))
    var foff_addr = Int(Pointer(to=fwd_off))
    var roff_addr = Int(Pointer(to=rev_off))
    var idx_addr = Int(Pointer(to=index))

    def align_worker(r: Int) {
        imm seqs_addr,
        imm revs_addr,
        imm codes_addr,
        imm foff_addr,
        imm roff_addr,
        imm idx_addr,
        mut rows,
        mut mapped_flags,
        mut errors,
    }:
        try:
            var seqs_p = Pointer[List[List[UInt8]], ImmAnyOrigin](unsafe_from_address=seqs_addr)
            var revs_p = Pointer[List[List[UInt8]], ImmAnyOrigin](unsafe_from_address=revs_addr)
            var codes_p = Pointer[List[UInt32], ImmAnyOrigin](unsafe_from_address=codes_addr)
            var foff_p = Pointer[List[Int], ImmAnyOrigin](unsafe_from_address=foff_addr)
            var roff_p = Pointer[List[Int], ImmAnyOrigin](unsafe_from_address=roff_addr)
            var idx_p = Pointer[MinimizerIndex, ImmAnyOrigin](unsafe_from_address=idx_addr)
            var res = align_one_read(
                seqs_p[][r],
                revs_p[][r],
                codes_p[],
                foff_p[][r],
                codes_p[],
                roff_p[][r],
                idx_p[],
            )
            if res.flag != 4:
                mapped_flags[r] = UInt8(1)
            rows[r] = (
                String(r)
                + "\t"
                + String(res.flag)
                + "\t"
                + String(res.contig)
                + "\t"
                + String(res.pos_1based)
                + "\t"
                + String(res.mapq)
                + "\t"
                + res.cigar
                + "\t"
                + String(res.nm)
                + "\t"
                + String(res.score)
                + "\n"
            )
        except e:
            errors[r] = String(e)

    if n_reads > 0:
        parallelize(align_worker, n_reads)
    _ = (len(batch.seqs), len(revs), len(codes_all), len(fwd_off), len(rev_off), index.k)

    var n_mapped = 0
    var total_bytes = 0
    for r in range(n_reads):
        if errors[r].byte_length() > 0:
            raise Error(errors[r])
        n_mapped += Int(mapped_flags[r])
        total_bytes += rows[r].byte_length()
    var out_buf = List[UInt8]()
    out_buf.reserve(total_bytes)
    for r in range(n_reads):
        out_buf.extend(rows[r].as_bytes())
    var out = String(unsafe_from_utf8=Span(out_buf))
    var t_align = perf_counter_ns()
    with open(out_path, "w") as f:
        f.write(out)

    if report_path != "":
        var rep = String()
        rep += "engine_backend=" + engine_backend + "\n"
        rep += "device_context=" + backend + "\n"
        rep += "resolved_device=" + resolved + "\n"
        rep += "kmer_stage=" + (String("devicecontext-kernel") if is_gpu_backend(backend) else String("mojo-host")) + "\n"
        rep += "align_stage=mojo-host\n"
        rep += "k=" + String(k) + "\n"
        rep += "reads=" + String(n_reads) + "\n"
        rep += "mapped=" + String(n_mapped) + "\n"
        rep += "ms_ref=" + String(Float64(t_ref - t0) / 1e6) + "\n"
        rep += "ms_index=" + String(Float64(t_index - t_ref) / 1e6) + "\n"
        rep += "ms_encode=" + String(Float64(t_encode - t_index) / 1e6) + "\n"
        rep += "ms_align=" + String(Float64(t_align - t_encode) / 1e6) + "\n"
        with open(report_path, "w") as f:
            f.write(rep)
    print("MojoLongReadAlign engine_backend=", engine_backend, " reads=", n_reads, " mapped=", n_mapped)
