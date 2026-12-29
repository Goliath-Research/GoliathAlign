# Unit + Python-parity test for native Mojo k-way BAM merge (linear_bam_merge.mojo).

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.python import Python, PythonObject
from std.sys import exit

from linear_bam_merge import _DUP_SENTINEL, merge_sorted_bam_runs
from linear_bgzf import MojoBamWriter


def _put_u32(mut b: List[UInt8], off: Int, val: UInt32):
    b[off] = UInt8(val & 0xFF)
    b[off + 1] = UInt8((val >> 8) & 0xFF)
    b[off + 2] = UInt8((val >> 16) & 0xFF)
    b[off + 3] = UInt8((val >> 24) & 0xFF)


def _put_i32(mut b: List[UInt8], off: Int, val: Int32):
    _put_u32(b, off, UInt32(val))


def _put_u64(mut b: List[UInt8], off: Int, val: UInt64):
    _put_u32(b, off, UInt32(val & 0xFFFFFFFF))
    _put_u32(b, off + 4, UInt32((val >> 32) & 0xFFFFFFFF))


def _make_bam_rec(qname: String, tid: Int, pos: Int, flag: Int) -> List[UInt8]:
    var qb = (qname + "\0").as_bytes()
    var l_qname = len(qb)
    var qlen = 10
    var seq_bytes = qlen // 2
    var block_size = 32 + l_qname + 4 + seq_bytes + qlen
    var rec = List[UInt8](length=4 + block_size, fill=UInt8(0))
    _put_i32(rec, 0, Int32(block_size))
    _put_i32(rec, 4, Int32(tid))
    _put_i32(rec, 8, Int32(pos))
    _put_u32(rec, 12, UInt32((4681 << 16) | (60 << 8) | l_qname))
    _put_u32(rec, 16, UInt32((flag << 16) | 1))
    _put_i32(rec, 20, Int32(qlen))
    _put_i32(rec, 24, Int32(-1))
    _put_i32(rec, 28, Int32(-1))
    _put_i32(rec, 32, Int32(0))
    unsafe_memcpy(
        dest=Pointer[UInt8, MutAnyOrigin](
            unsafe_from_address=Int(rec.unsafe_ptr()) + 36
        ),
        src=qb.unsafe_ptr(),
        count=l_qname,
    )
    var coff = 36 + l_qname
    _put_u32(rec, coff, UInt32((qlen << 4) | 0))
    var soff = coff + 4
    var s = 0
    while s < seq_bytes:
        rec[soff + s] = UInt8(0x12)
        s += 1
    var qoff = soff + seq_bytes
    var q = 0
    while q < qlen:
        rec[qoff + q] = UInt8(40)
        q += 1
    return rec^


def _write_run(
    store: PythonObject,
    runs_dir: String,
    builtins: PythonObject,
    qnames: List[String],
    tids: List[Int],
    poss: List[Int],
    dhis: List[UInt64],
    dlos: List[UInt64],
    scores: List[UInt32],
    pairs: List[UInt32],
    perm_in: List[UInt32],
    dupperm_in: List[UInt32],
) raises:
    var n = len(qnames)
    var coords = List[UInt64](length=n, fill=UInt64(0))
    var rlens = List[UInt32](length=n, fill=UInt32(0))
    var recs_blob = List[UInt8]()
    var j = 0
    while j < n:
        var oi = Int(perm_in[j])
        var r = _make_bam_rec(qnames[oi], tids[oi], poss[oi], 65)
        rlens[oi] = UInt32(len(r))
        coords[oi] = (
            (UInt64(1) << 63)
            if tids[oi] < 0
            else ((UInt64(tids[oi]) << 32) | UInt64(poss[oi]))
        )
        recs_blob.extend(Span(r))
        j += 1
    var run_idx = Int(py=store.n_runs())
    var bp = runs_dir + "/run_00000" + String(run_idx) + ".bam.bin"
    var fh = builtins.open(bp, "wb")
    var ctypes_mod = Python.import_module("ctypes")
    _ = fh.write(ctypes_mod.string_at(Int(recs_blob.unsafe_ptr()), len(recs_blob)))
    fh.close()
    _ = recs_blob^
    _ = store.write_keys(
        n,
        Int(coords.unsafe_ptr()),
        Int(dhis.unsafe_ptr()),
        Int(dlos.unsafe_ptr()),
        Int(scores.unsafe_ptr()),
        Int(pairs.unsafe_ptr()),
        Int(rlens.unsafe_ptr()),
        Int(perm_in.unsafe_ptr()),
        Int(dupperm_in.unsafe_ptr()),
    )
    if (
        len(coords) == 0
        or len(dhis) == 0
        or len(dlos) == 0
        or len(scores) == 0
        or len(pairs) == 0
        or len(rlens) == 0
        or len(perm_in) == 0
        or len(dupperm_in) == 0
    ):
        exit(1)


def _parse_recs(
    data: PythonObject,
    builtins: PythonObject,
    struct_mod: PythonObject,
) raises -> List[String]:
    var out = List[String]()
    var l_text = Int(py=struct_mod.unpack_from("<i", data, 4)[0])
    var nref = Int(py=struct_mod.unpack_from("<i", data, 8 + l_text)[0])
    var off = 8 + l_text + 4
    var ri = 0
    while ri < nref:
        var ln = Int(py=struct_mod.unpack_from("<i", data, off)[0])
        off += 4 + ln + 4
        ri += 1
    var dlen = Int(py=builtins.len(data))
    while off < dlen:
        var blk = Int(py=struct_mod.unpack_from("<i", data, off)[0])
        var tid = Int(py=struct_mod.unpack_from("<i", data, off + 4)[0])
        var pos = Int(py=struct_mod.unpack_from("<i", data, off + 8)[0])
        var nl = Int(py=data[off + 12])
        var fl = Int(py=struct_mod.unpack_from("<H", data, off + 18)[0])
        var qn = String(data[off + 36 : off + 36 + nl - 1].decode("ascii"))
        out.append(qn + ":" + String(tid) + ":" + String(pos) + ":" + String(fl))
        off += 4 + blk
    return out^


def main() raises:
    var os_mod = Python.import_module("os")
    var shutil = Python.import_module("shutil")
    var sp = Python.import_module("subprocess")
    var sys_mod = Python.import_module("sys")
    var builtins = Python.import_module("builtins")
    var gzip = Python.import_module("gzip")
    var struct_mod = Python.import_module("struct")

    sys_mod.path.insert(0, "fq2bam-meth/python")
    var bam_emit = Python.import_module("bam_emit")

    var base = String("/tmp/mojo_bam_merge_test")
    if Bool(os_mod.path.exists(base)):
        _ = shutil.rmtree(base)
    _ = os_mod.makedirs(base, exist_ok=True)
    var store = bam_emit.BamRunStore(base)
    var runs_dir = String(store.runs_dir())

    # 3 synthetic runs exercising:
    #  - pair 0 (winner, score=200, key=(100,200)) split across run 0 and run 1
    #  - pair 1 (loser dup, score=150, key=(100,200)) split across run 1 and run 2
    #  - pair 2 (singleton/frag, score=300, key=(100,0)) in run 0 -> beaten by both-mapped pair!
    #  - pair 3 (unmapped sentinel, tid=-1) in run 2 -> sorts last, never marked dup
    #  - pair 4 (mate-inconsistent: r0 shares key (100,200) loser, r1 has unique key (500,600))
    #            -> reconcile must clear pair 4's mismatched flag!
    # Run 0: pair2 singleton (pos=50, key=(100,0)), pair0_r1 (pos=100, key=(100,200)), pair4_r1 (pos=120, key=(100,200), score=100)
    var q0 = List[String]()
    q0.append("p2_frag"); q0.append("p0_r1"); q0.append("p4_r1")
    var t0 = List[Int](); t0.append(0); t0.append(0); t0.append(0)
    var p0 = List[Int](); p0.append(50); p0.append(100); p0.append(120)
    var dh0 = List[UInt64](); dh0.append(100); dh0.append(100); dh0.append(100)
    var dl0 = List[UInt64](); dl0.append(0); dl0.append(200); dl0.append(200)
    var sc0 = List[UInt32](); sc0.append(300); sc0.append(200); sc0.append(100)
    var pr0 = List[UInt32](); pr0.append(2); pr0.append(0); pr0.append(4)
    var pm0 = List[UInt32](); pm0.append(0); pm0.append(1); pm0.append(2)
    var dp0 = List[UInt32](); dp0.append(0); dp0.append(1); dp0.append(2)
    _write_run(store, runs_dir, builtins, q0, t0, p0, dh0, dl0, sc0, pr0, pm0, dp0)

    # Run 1: pair1_r1 (pos=80, key=(100,200), score=150), pair0_r2 (pos=200, key=(100,200), score=200)
    var q1 = List[String]()
    q1.append("p1_r1"); q1.append("p0_r2")
    var t1 = List[Int](); t1.append(0); t1.append(0)
    var p1 = List[Int](); p1.append(80); p1.append(200)
    var dh1 = List[UInt64](); dh1.append(100); dh1.append(100)
    var dl1 = List[UInt64](); dl1.append(200); dl1.append(200)
    var sc1 = List[UInt32](); sc1.append(150); sc1.append(200)
    var pr1 = List[UInt32](); pr1.append(1); pr1.append(0)
    var pm1 = List[UInt32](); pm1.append(0); pm1.append(1)
    var dp1 = List[UInt32](); dp1.append(0); dp1.append(1)
    _write_run(store, runs_dir, builtins, q1, t1, p1, dh1, dl1, sc1, pr1, pm1, dp1)

    # Run 2: pair1_r2 (pos=150, key=(100,200)), pair4_r2 (pos=600, key=(500,600)), pair3 unmapped (tid=-1)
    var q2 = List[String]()
    q2.append("p1_r2"); q2.append("p4_r2"); q2.append("p3_unmap")
    var t2 = List[Int](); t2.append(0); t2.append(1); t2.append(-1)
    var p2 = List[Int](); p2.append(150); p2.append(600); p2.append(0)
    var dh2 = List[UInt64](); dh2.append(100); dh2.append(500); dh2.append(_DUP_SENTINEL)
    var dl2 = List[UInt64](); dl2.append(200); dl2.append(600); dl2.append(1)
    var sc2 = List[UInt32](); sc2.append(150); sc2.append(100); sc2.append(0)
    var pr2 = List[UInt32](); pr2.append(1); pr2.append(4); pr2.append(3)
    var pm2 = List[UInt32](); pm2.append(0); pm2.append(1); pm2.append(2)
    var dp2 = List[UInt32](); dp2.append(0); dp2.append(1); dp2.append(2)
    _write_run(store, runs_dir, builtins, q2, t2, p2, dh2, dl2, sc2, pr2, pm2, dp2)

    var sq_names = List[String]()
    sq_names.append("chr1"); sq_names.append("chr2")
    var sq_lens = List[Int]()
    sq_lens.append(10000); sq_lens.append(10000)

    # Merge via Mojo native k-way merger + libdeflate BGZF
    var mojo_bam = base + "/merged_mojo.bam"
    var writer = MojoBamWriter(
        mojo_bam, sq_names, sq_lens, sort_order="coordinate", level=1
    )
    var mojo_dups = merge_sorted_bam_runs(writer, runs_dir, 3, True)
    writer.close()

    # Merge via Python reference BamRunStore.merge_into
    var py_bam = base + "/merged_py.bam"
    var py_sq_names = Python.list()
    _ = py_sq_names.append("chr1")
    _ = py_sq_names.append("chr2")
    var py_sq_lens = Python.list()
    _ = py_sq_lens.append(10000)
    _ = py_sq_lens.append(10000)
    var py_w = bam_emit.BamWriter(py_bam, py_sq_names, py_sq_lens, sort_order="coordinate")
    var py_dups = Int(py=store.merge_into(py_w, True))
    py_w.close()

    if mojo_dups != py_dups or mojo_dups != 3:
        print("FAIL dups_marked mojo=", mojo_dups, " py=", py_dups, " want=3")
        exit(1)

    # Compare every BAM record (qname, tid, pos, flag) in exact order.
    var gf1 = gzip.open(mojo_bam, "rb")
    var b1 = gf1.read()
    gf1.close()
    var gf2 = gzip.open(py_bam, "rb")
    var b2 = gf2.read()
    gf2.close()

    var r1 = _parse_recs(b1, builtins, struct_mod)
    var r2 = _parse_recs(b2, builtins, struct_mod)
    if len(r1) != len(r2) or len(r1) != 8:
        print("FAIL record count mismatch mojo=", len(r1), " py=", len(r2))
        exit(1)
    var k = 0
    while k < len(r1):
        if r1[k] != r2[k]:
            print("FAIL mismatch idx=", k, " mojo=", r1[k], " py=", r2[k])
            exit(1)
        k += 1

    if shutil.which("samtools") is not None:
        _ = sp.run(["samtools", "quickcheck", mojo_bam], check=True)

    print("OK linear_bam_merge dups=", mojo_dups, " exact_parity=true")
    exit(0)
