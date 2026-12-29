# Native 100% Mojo parallel BGZF writer & BAM v1 serializer (no Python/samtools).
#
# Prefers libdeflate (`libdeflate.so.0`) via `OwnedDLHandle` and falls back cleanly
# to libz (`compress2` + `crc32`). Compresses staged 65,280-byte BGZF chunks in
# parallel with `max.algorithm.parallelize` (one compressor/scratch per worker),
# then streams blocks in exact order via C `fopen`/`fwrite`/`fclose`.

from max.algorithm import parallelize
from std.collections import List, Optional
from std.ffi import OwnedDLHandle, _DLCallable, c_int, external_call
from std.memory import Pointer, unsafe_memcpy
from std.os import getenv

from align_errors import AlignIoError

comptime BGZF_MAX_BLOCK = 65280
# Worst-case compress2 output on 65,280 incompressible bytes + header/trailer headroom.
comptime _ZBUF_CAP = 66560
# Max raw deflate payload bytes so BGZF BSIZE = 25 + raw_len <= 65535.
comptime _BGZF_MAX_RAW = 65510


@always_inline
def _put_u16_le(mut dst: List[UInt8], off: Int, val: UInt16):
    dst[off] = UInt8(val & 0xFF)
    dst[off + 1] = UInt8((val >> 8) & 0xFF)


@always_inline
def _put_u32_le(mut dst: List[UInt8], off: Int, val: UInt32):
    dst[off] = UInt8(val & 0xFF)
    dst[off + 1] = UInt8((val >> 8) & 0xFF)
    dst[off + 2] = UInt8((val >> 16) & 0xFF)
    dst[off + 3] = UInt8((val >> 24) & 0xFF)


@always_inline
def _put_i32_le(mut dst: List[UInt8], off: Int, val: Int32):
    _put_u32_le(dst, off, UInt32(val))


def _append_i32_le(mut dst: List[UInt8], val: Int32):
    var off = len(dst)
    dst.resize(off + 4, UInt8(0))
    _put_i32_le(dst, off, val)


def _open_zlib() raises -> OwnedDLHandle:
    try:
        return OwnedDLHandle("libz.so.1")
    except:
        pass
    try:
        return OwnedDLHandle("libz.so")
    except:
        pass
    return OwnedDLHandle("libz.dylib")


def _c_fopen_wb(path: String) raises -> Int:
    var pb = path.as_bytes()
    var pc = List[UInt8](length=len(pb) + 1, fill=UInt8(0))
    if len(pb) > 0:
        unsafe_memcpy(
            dest=pc.unsafe_ptr(), src=pb.unsafe_ptr(), count=len(pb)
        )
    var mc = List[UInt8](length=3, fill=UInt8(0))
    mc[0] = UInt8(119)  # 'w'
    mc[1] = UInt8(98)   # 'b'
    var fp = external_call["fopen", Int](pc.unsafe_ptr(), mc.unsafe_ptr())
    _ = pc^
    _ = mc^
    if fp == 0:
        raise AlignIoError("fopen", path, "failed to open for binary write").to_error()
    return fp


def _c_fwrite_all(
    fp: Int, ptr: Pointer[UInt8, ImmAnyOrigin], count: Int, path: String
) raises:
    if count <= 0:
        return
    var wrote = external_call["fwrite", UInt64](
        ptr, UInt64(1), UInt64(count), fp
    )
    if wrote != UInt64(count):
        raise AlignIoError(
            "fwrite",
            path,
            "short write: wrote " + String(wrote) + " of " + String(count),
        ).to_error()


def _c_fclose(fp: Int, path: String) raises:
    if fp == 0:
        return
    var rc = external_call["fclose", Int32](fp)
    if rc != 0:
        raise AlignIoError("fclose", path, "fclose returned " + String(rc)).to_error()


def _try_open_libdeflate() -> Optional[OwnedDLHandle]:
    var req = String(getenv("METHYLGRAPHER_BGZF_BACKEND", "").strip()).lower()
    if req == "zlib" or req == "libz":
        return None
    try:
        return OwnedDLHandle("libdeflate.so.0")
    except:
        pass
    try:
        return OwnedDLHandle("libdeflate.so")
    except:
        pass
    try:
        return OwnedDLHandle("libdeflate.dylib")
    except:
        pass
    return None


def _write_bgzf_header(mut out_block: List[UInt8], bsize: Int):
    # RFC 1952 + BGZF BC subfield (18 bytes).
    out_block[0] = UInt8(31)
    out_block[1] = UInt8(139)
    out_block[2] = UInt8(8)
    out_block[3] = UInt8(4)
    out_block[8] = UInt8(0)
    out_block[9] = UInt8(255)
    out_block[10] = UInt8(6)
    out_block[11] = UInt8(0)
    out_block[12] = UInt8(66)  # 'B'
    out_block[13] = UInt8(67)  # 'C'
    out_block[14] = UInt8(2)
    out_block[15] = UInt8(0)
    _put_u16_le(out_block, 16, UInt16(bsize))


def _compress_bgzf_chunk_libdeflate(
    src: Pointer[UInt8, ImmAnyOrigin],
    src_len: Int,
    mut out_block: List[UInt8],
    comp: Int,
    deflate_fn: _DLCallable[UInt64, _],
    crc32_fn: _DLCallable[UInt32, _],
) raises:
    """Wrap one chunk (<= 65280 bytes) into a complete BGZF member via libdeflate."""
    out_block = List[UInt8](length=18 + _BGZF_MAX_RAW + 8, fill=UInt8(0))
    var raw_len = Int(
        deflate_fn(
            comp,
            Int(src),
            UInt64(src_len),
            Int(out_block.unsafe_ptr()) + 18,
            UInt64(_BGZF_MAX_RAW),
        )
    )
    if raw_len <= 0:
        raise Error("libdeflate_deflate_compress failed or overflowed BGZF block")
    var bsize = 25 + raw_len
    if bsize > 65535:
        raise Error("BGZF block BSIZE overflow: " + String(bsize))
    var crc = UInt64(crc32_fn(UInt32(0), Int(src), UInt64(src_len)))
    out_block.resize(18 + raw_len + 8, UInt8(0))
    _write_bgzf_header(out_block, bsize)
    _put_u32_le(out_block, 18 + raw_len, UInt32(crc & 0xFFFFFFFF))
    _put_u32_le(out_block, 22 + raw_len, UInt32(src_len & 0xFFFFFFFF))


def _compress_bgzf_chunk(
    src: Pointer[UInt8, ImmAnyOrigin],
    src_len: Int,
    mut out_block: List[UInt8],
    mut zbuf: List[UInt8],
    mut zlen: List[UInt64],
    compress2: _DLCallable[c_int, _],
    crc32_fn: _DLCallable[UInt64, _],
    level: Int,
) raises:
    """Wrap one chunk (<= 65280 bytes) into a complete BGZF member via libz."""
    zlen[0] = UInt64(_ZBUF_CAP)
    var rc = Int(
        compress2(
            Int(zbuf.unsafe_ptr()),
            Int(zlen.unsafe_ptr()),
            Int(src),
            UInt64(src_len),
            c_int(level),
        )
    )
    var total_z = Int(zlen[0])
    if rc != 0 or total_z < 6:
        raise Error("libz compress2 failed rc=" + String(rc) + " len=" + String(total_z))
    # Reject zlib preset dictionary flag (FDICT bit 5) so raw deflate starts cleanly at +2.
    if (Int(zbuf[1]) & 0x20) != 0:
        raise Error("unexpected zlib FDICT flag in compress2 output")
    var raw_len = total_z - 6
    var bsize = 25 + raw_len
    if bsize > 65535:
        raise Error("BGZF block BSIZE overflow: " + String(bsize))
    var crc = crc32_fn(UInt64(0), Int(src), UInt32(src_len))

    var blk_len = 18 + raw_len + 8
    out_block = List[UInt8](length=blk_len, fill=UInt8(0))
    _write_bgzf_header(out_block, bsize)
    if raw_len > 0:
        unsafe_memcpy(
            dest=Pointer[UInt8, MutAnyOrigin](
                unsafe_from_address=Int(out_block.unsafe_ptr()) + 18
            ),
            src=Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=Int(zbuf.unsafe_ptr()) + 2
            ),
            count=raw_len,
        )
    _put_u32_le(out_block, 18 + raw_len, UInt32(crc & 0xFFFFFFFF))
    _put_u32_le(out_block, 22 + raw_len, UInt32(src_len & 0xFFFFFFFF))


def _flush_pending_libdeflate(
    ld_ref: OwnedDLHandle,
    pending: List[List[UInt8]],
    mut compressed: List[List[UInt8]],
    mut errs: List[String],
    lvl: Int,
    n_workers: Int,
) raises:
    var m = len(pending)
    var alloc_fn = ld_ref.get_function[Int]("libdeflate_alloc_compressor")
    var free_fn = ld_ref.get_function[NoneType]("libdeflate_free_compressor")
    var defl_fn = ld_ref.get_function[UInt64]("libdeflate_deflate_compress")
    var crc_fn = ld_ref.get_function[UInt32]("libdeflate_crc32")

    def ld_worker(wid: Int) {
        imm m,
        imm n_workers,
        imm pending,
        imm alloc_fn,
        imm free_fn,
        imm defl_fn,
        imm crc_fn,
        imm lvl,
        mut compressed,
        mut errs,
    }:
        var lo = (wid * m) // n_workers
        var hi = ((wid + 1) * m) // n_workers
        if lo >= hi:
            return
        var comp = alloc_fn(c_int(lvl))
        if comp == 0:
            errs[lo] = String("libdeflate_alloc_compressor returned NULL")
            return
        var idx = lo
        while idx < hi:
            try:
                ref ch = pending[idx]
                _compress_bgzf_chunk_libdeflate(
                    Pointer[UInt8, ImmAnyOrigin](
                        unsafe_from_address=Int(ch.unsafe_ptr())
                    ),
                    len(ch),
                    compressed[idx],
                    comp,
                    defl_fn,
                    crc_fn,
                )
            except e:
                errs[idx] = String(e)
            idx += 1
        _ = free_fn(comp)

    if n_workers == 1:
        ld_worker(0)
    else:
        parallelize(ld_worker, n_workers, n_workers)


def _flush_pending_zlib(
    zlib_ref: OwnedDLHandle,
    pending: List[List[UInt8]],
    mut compressed: List[List[UInt8]],
    mut errs: List[String],
    lvl: Int,
    n_workers: Int,
) raises:
    var m = len(pending)
    var compress2 = zlib_ref.get_function[c_int]("compress2")
    var crc32_fn = zlib_ref.get_function[UInt64]("crc32")

    def z_worker(wid: Int) {
        imm m,
        imm n_workers,
        imm pending,
        imm compress2,
        imm crc32_fn,
        imm lvl,
        mut compressed,
        mut errs,
    }:
        var lo = (wid * m) // n_workers
        var hi = ((wid + 1) * m) // n_workers
        if lo >= hi:
            return
        var zbuf = List[UInt8](length=_ZBUF_CAP, fill=UInt8(0))
        var zlen = List[UInt64](length=1, fill=UInt64(_ZBUF_CAP))
        var idx = lo
        while idx < hi:
            try:
                ref ch = pending[idx]
                _compress_bgzf_chunk(
                    Pointer[UInt8, ImmAnyOrigin](
                        unsafe_from_address=Int(ch.unsafe_ptr())
                    ),
                    len(ch),
                    compressed[idx],
                    zbuf,
                    zlen,
                    compress2,
                    crc32_fn,
                    lvl,
                )
            except e:
                errs[idx] = String(e)
            idx += 1
        _ = zbuf^
        _ = zlen^

    if n_workers == 1:
        z_worker(0)
    else:
        parallelize(z_worker, n_workers, n_workers)


def _bgzf_eof_block() -> List[UInt8]:
    var eof = List[UInt8](length=28, fill=UInt8(0))
    eof[0] = 0x1F; eof[1] = 0x8B; eof[2] = 0x08; eof[3] = 0x04
    eof[9] = 0xFF; eof[10] = 0x06
    eof[12] = 0x42; eof[13] = 0x43; eof[14] = 0x02
    eof[16] = 0x1B
    eof[18] = 0x03
    return eof^


def _env_int_clamped(name: String, default: Int, lo: Int, hi: Int) -> Int:
    var raw = String(getenv(name, "").strip())
    var val = default
    if raw.byte_length() > 0:
        try:
            val = Int(raw)
        except:
            val = default
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


struct MojoBamWriter(Movable):
    """Streaming parallel BGZF BAM writer in 100% native Mojo."""

    var fp: Int
    var path: String
    var level: Int
    var threads: Int
    var batch_limit: Int
    var closed: Bool
    var backend: String
    var libdeflate: Optional[OwnedDLHandle]
    var zlib: Optional[OwnedDLHandle]
    var buf: List[UInt8]
    var pending: List[List[UInt8]]

    def __init__(out self):
        self.fp = 0
        self.path = String("")
        self.level = 1
        self.threads = 1
        self.batch_limit = 16
        self.closed = True
        self.backend = String("none")
        self.libdeflate = None
        self.zlib = None
        self.buf = List[UInt8]()
        self.pending = List[List[UInt8]]()

    def backend_name(self) -> String:
        return self.backend

    def __init__(
        out self,
        path: String,
        sq_names: List[String],
        sq_lens: List[Int],
        rg_id: String = "mojo1",
        sm: String = "sample",
        lb: String = "lib1",
        pl: String = "ILLUMINA",
        pg_vn: String = "0.1.0-mojo-fm",
        level: Int = 1,
        sort_order: String = "unsorted",
        threads: Int = 0,
    ) raises:
        if len(sq_names) != len(sq_lens):
            raise Error("sq_names/sq_lens length mismatch")
        var so = sort_order
        if (
            so != "unsorted"
            and so != "coordinate"
            and so != "queryname"
            and so != "unknown"
        ):
            so = String("unsorted")
        var lvl = level
        if lvl < 0:
            lvl = 0
        if lvl > 9:
            lvl = 9
        var bam_threads = threads
        if bam_threads > 0:
            if bam_threads > 256:
                bam_threads = 256
        else:
            bam_threads = _env_int_clamped("METHYLGRAPHER_BAM_THREADS", 32, 1, 256)
        var lim = bam_threads * 4
        if lim < 4:
            lim = 4
        if lim > 128:
            lim = 128

        var ld = _try_open_libdeflate()
        if ld:
            self.libdeflate = ld^
            self.zlib = None
            self.backend = String("libdeflate")
        else:
            self.libdeflate = None
            self.zlib = _open_zlib()
            self.backend = String("zlib")
        self.fp = _c_fopen_wb(path)
        self.path = path
        self.level = lvl
        self.threads = bam_threads
        self.batch_limit = lim
        self.closed = False
        self.buf = List[UInt8]()
        self.buf.reserve(BGZF_MAX_BLOCK)
        self.pending = List[List[UInt8]]()

        # Serialize SAM header + BAM binary dictionary matching bam_emit.BamWriter.
        var hd_buf = List[UInt8]()
        var hd_first = "@HD\tVN:1.6\tSO:" + so + "\n"
        hd_buf.extend(hd_first.as_bytes())
        for i in range(len(sq_names)):
            var line = "@SQ\tSN:" + sq_names[i] + "\tLN:" + String(sq_lens[i]) + "\n"
            hd_buf.extend(line.as_bytes())
        var rg_line = (
            "@RG\tID:"
            + rg_id
            + "\tSM:"
            + sm
            + "\tLB:"
            + lb
            + "\tPL:"
            + pl
            + "\tPU:"
            + rg_id
            + "\n"
        )
        hd_buf.extend(rg_line.as_bytes())
        var pg_line = "@PG\tID:MojoFq2bamMeth\tPN:MojoFq2bamMeth\tVN:" + pg_vn + "\n"
        hd_buf.extend(pg_line.as_bytes())

        var blob = List[UInt8]()
        blob.append(UInt8(66))  # 'B'
        blob.append(UInt8(65))  # 'A'
        blob.append(UInt8(77))  # 'M'
        blob.append(UInt8(1))
        _append_i32_le(blob, Int32(len(hd_buf)))
        blob.extend(Span(hd_buf))
        _append_i32_le(blob, Int32(len(sq_names)))
        for i in range(len(sq_names)):
            var nb = sq_names[i].as_bytes()
            _append_i32_le(blob, Int32(len(nb) + 1))
            blob.extend(nb)
            blob.append(UInt8(0))
            _append_i32_le(blob, Int32(sq_lens[i]))

        self.write_raw(Int(blob.unsafe_ptr()), len(blob))
        _ = blob^

    def _flush_pending(mut self) raises:
        var m = len(self.pending)
        if m == 0:
            return
        var compressed = List[List[UInt8]]()
        var errs = List[String]()
        for _ in range(m):
            compressed.append(List[UInt8]())
            errs.append(String(""))
        var n_workers = m if m < self.threads else self.threads
        var lvl = self.level

        if self.libdeflate:
            _flush_pending_libdeflate(
                self.libdeflate.value(),
                self.pending,
                compressed,
                errs,
                lvl,
                n_workers,
            )
        else:
            _flush_pending_zlib(
                self.zlib.value(),
                self.pending,
                compressed,
                errs,
                lvl,
                n_workers,
            )

        for idx in range(m):
            if errs[idx].byte_length() > 0:
                raise Error(errs[idx])
        for idx in range(m):
            ref blk = compressed[idx]
            _c_fwrite_all(
                self.fp,
                Pointer[UInt8, ImmAnyOrigin](
                    unsafe_from_address=Int(blk.unsafe_ptr())
                ),
                len(blk),
                self.path,
            )
        self.pending.clear()

    def write_raw(mut self, addr: Int, n: Int) raises:
        if n <= 0 or addr == 0:
            return
        if self.closed or self.fp == 0:
            raise AlignIoError("write_raw", self.path, "writer already closed").to_error()
        var off = 0
        var cur_len = len(self.buf)
        if cur_len > 0:
            var need = BGZF_MAX_BLOCK - cur_len
            var take = n if n < need else need
            if take > 0:
                self.buf.resize(cur_len + take, UInt8(0))
                unsafe_memcpy(
                    dest=Pointer[UInt8, MutAnyOrigin](
                        unsafe_from_address=Int(self.buf.unsafe_ptr()) + cur_len
                    ),
                    src=Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr),
                    count=take,
                )
                off = take
            if len(self.buf) == BGZF_MAX_BLOCK:
                self.pending.append(self.buf^)
                self.buf = List[UInt8]()
                self.buf.reserve(BGZF_MAX_BLOCK)
                if len(self.pending) >= self.batch_limit:
                    self._flush_pending()

        while off + BGZF_MAX_BLOCK <= n:
            var chunk = List[UInt8](length=BGZF_MAX_BLOCK, fill=UInt8(0))
            unsafe_memcpy(
                dest=chunk.unsafe_ptr(),
                src=Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr + off),
                count=BGZF_MAX_BLOCK,
            )
            self.pending.append(chunk^)
            off += BGZF_MAX_BLOCK
            if len(self.pending) >= self.batch_limit:
                self._flush_pending()

        if off < n:
            var rem = n - off
            var prev = len(self.buf)
            self.buf.resize(prev + rem, UInt8(0))
            unsafe_memcpy(
                dest=Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=Int(self.buf.unsafe_ptr()) + prev
                ),
                src=Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr + off),
                count=rem,
            )

    def close(mut self) raises:
        if self.closed:
            return
        if len(self.buf) > 0:
            self.pending.append(self.buf^)
            self.buf = List[UInt8]()
        self._flush_pending()
        var eof = _bgzf_eof_block()
        _c_fwrite_all(
            self.fp,
            Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=Int(eof.unsafe_ptr())
            ),
            len(eof),
            self.path,
        )
        _ = eof^
        _c_fclose(self.fp, self.path)
        self.fp = 0
        self.closed = True
