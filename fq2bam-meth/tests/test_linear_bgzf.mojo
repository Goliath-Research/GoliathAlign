# Unit + parity test for 100% native Mojo parallel BGZF BAM writer (linear_bgzf.mojo).

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.python import Python
from std.sys import exit
from std.time import perf_counter_ns

from linear_bgzf import BGZF_MAX_BLOCK, MojoBamWriter


def _put_u32(mut b: List[UInt8], off: Int, val: UInt32):
    b[off] = UInt8(val & 0xFF)
    b[off + 1] = UInt8((val >> 8) & 0xFF)
    b[off + 2] = UInt8((val >> 16) & 0xFF)
    b[off + 3] = UInt8((val >> 24) & 0xFF)


def _put_i32(mut b: List[UInt8], off: Int, val: Int32):
    _put_u32(b, off, UInt32(val))


def _make_synthetic_bam_records(count: Int) -> List[UInt8]:
    """Build valid uncompressed BAM alignment records (matching BAM1 spec)."""
    var qname = String("read_bgzf_test\0")
    var qb = qname.as_bytes()
    var l_qname = len(qb)
    var qlen = 16  # even length -> 8 bytes 4-bit seq
    var seq_bytes = qlen // 2
    # block_size = 32 + l_qname + 4 (16M) + 8 + 16 + 0 = 60 + 15 = 75
    var block_size = 32 + l_qname + 4 + seq_bytes + qlen
    var rec_len = 4 + block_size
    var out = List[UInt8](length=count * rec_len, fill=UInt8(0))
    for i in range(count):
        var off = i * rec_len
        _put_i32(out, off, Int32(block_size))
        _put_i32(out, off + 4, Int32(0))          # refID = 0
        _put_i32(out, off + 8, Int32(100 + i))    # pos = 100 + i
        var bin_mq_nl = UInt32((4681 << 16) | (60 << 8) | l_qname)
        _put_u32(out, off + 12, bin_mq_nl)
        var flag_nc = UInt32((0 << 16) | 1)       # flag=0, n_cigar=1
        _put_u32(out, off + 16, flag_nc)
        _put_i32(out, off + 20, Int32(qlen))      # l_seq
        _put_i32(out, off + 24, Int32(-1))        # next_refID
        _put_i32(out, off + 28, Int32(-1))        # next_pos
        _put_i32(out, off + 32, Int32(0))         # tlen
        unsafe_memcpy(
            dest=Pointer[UInt8, MutAnyOrigin](
                unsafe_from_address=Int(out.unsafe_ptr()) + off + 36
            ),
            src=qb.unsafe_ptr(),
            count=l_qname,
        )
        var coff = off + 36 + l_qname
        _put_u32(out, coff, UInt32((qlen << 4) | 0))  # 16M
        var soff = coff + 4
        for s in range(seq_bytes):
            out[soff + s] = UInt8(0x12)  # 'AC'
        var qoff = soff + seq_bytes
        for q in range(qlen):
            out[qoff + q] = UInt8(40)    # Phred 40 ('I')
    return out^


def main() raises:
    var os_mod = Python.import_module("os")
    var shutil = Python.import_module("shutil")
    var sp = Python.import_module("subprocess")
    var d = String("/tmp/mojo_bgzf_test")
    _ = os_mod.makedirs(d, exist_ok=True)
    var bam_path = d + "/parallel_test.bam"

    var sq_names = List[String]()
    sq_names.append("chr1")
    sq_names.append("chr2")
    var sq_lens = List[Int]()
    sq_lens.append(100000)
    sq_lens.append(50000)

    # 3500 records * 79 bytes = 276,500 bytes (>4 BGZF 65280-byte blocks).
    var recs = _make_synthetic_bam_records(3500)
    if len(recs) <= BGZF_MAX_BLOCK * 3:
        raise Error("expected multi-block synthetic BAM payload")

    var t0 = perf_counter_ns()
    var writer = MojoBamWriter(
        bam_path, sq_names, sq_lens, sort_order="coordinate", level=1
    )
    var backend = writer.backend_name()
    # Write in mixed slice sizes (spanning partial-buffer and full-block paths).
    var p_base = Int(recs.unsafe_ptr())
    writer.write_raw(p_base, 12345)
    writer.write_raw(p_base + 12345, len(recs) - 12345)
    writer.close()
    var mojo_ms = Float64(perf_counter_ns() - t0) / 1e6

    # Verify BGZF framing and full concatenated decompression via Python gzip/zlib.
    var builtins = Python.import_module("builtins")
    var gzip = Python.import_module("gzip")
    var struct_mod = Python.import_module("struct")
    var fh = builtins.open(bam_path, "rb")
    var raw_bgzf = fh.read()
    fh.close()
    var total_bgzf = Int(py=builtins.len(raw_bgzf))
    if total_bgzf < 28:
        raise Error("BGZF file too short")
    # Verify exact 28-byte BGZF EOF marker at end.
    var expected_eof = builtins.bytes.fromhex(
        "1f8b08040000000000ff0600424302001b0003000000000000000000"
    )
    if not Bool(raw_bgzf[-28:] == expected_eof):
        raise Error("missing or corrupt BGZF EOF block")

    # Walk every BGZF member header (ID1/ID2/BC/BSIZE) up to EOF.
    var pos = 0
    var n_blocks = 0
    while pos < total_bgzf:
        var id1 = Int(py=raw_bgzf[pos])
        var id2 = Int(py=raw_bgzf[pos + 1])
        var si1 = Int(py=raw_bgzf[pos + 12])
        var si2 = Int(py=raw_bgzf[pos + 13])
        if id1 != 31 or id2 != 139 or si1 != 66 or si2 != 67:
            raise Error("bad BGZF member header at offset " + String(pos))
        var bsize = Int(py=struct_mod.unpack_from("<H", raw_bgzf, pos + 16)[0])
        pos += bsize + 1
        n_blocks += 1
    if pos != total_bgzf:
        raise Error("BGZF block sizes did not sum to file length")
    if n_blocks < 5:
        raise Error("expected >= 5 BGZF blocks (incl EOF), got " + String(n_blocks))

    var gf = gzip.open(bam_path, "rb")
    var decomp = gf.read()
    gf.close()
    var decomp_len = Int(py=builtins.len(decomp))
    var bam_magic = builtins.bytes.fromhex("42414d01")
    if not Bool(decomp.startswith(bam_magic)):
        raise Error("missing BAM magic after BGZF decompress")
    # Compare trailing uncompressed bytes directly against original `recs`.
    var recs_tail = Int(len(recs))
    var got_tail = decomp[-recs_tail:]
    var recs_py = builtins.bytes(
        Python.list()
    )
    _ = recs_py
    var ctypes_mod = Python.import_module("ctypes")
    var expect_py = ctypes_mod.string_at(p_base, recs_tail)
    _ = recs^
    if not Bool(got_tail == expect_py):
        raise Error("BGZF payload roundtrip mismatch")

    if shutil.which("samtools") is not None:
        _ = sp.run(["samtools", "quickcheck", bam_path], check=True)
        var view = sp.run(
            ["samtools", "view", "-c", bam_path],
            check=True,
            capture_output=True,
            text=True,
        )
        var cnt = Int(String(view.stdout).strip())
        if cnt != 3500:
            raise Error("samtools view count expected 3500 got " + String(cnt))

    print(
        "OK linear_bgzf backend=",
        backend,
        " blocks=",
        n_blocks,
        " decomp_bytes=",
        decomp_len,
        " mojo_ms=",
        mojo_ms,
    )
    exit(0)
