# Native 100% Mojo k-way merge-sort + Picard duplicate reconciliation for BAM runs.
#
# Replaces Python `BamRunStore.merge_into` (eliminating the GIL and the ~10 GB
# Python dict in `_reconcile_pe_dup_run_flags`). Streams merged records straight
# into `MojoBamWriter` (parallel libdeflate / zlib BGZF).
#
# Kept in its own CPU-only module (zero GPU kernels) so it compiles fast without
# inflating `linear_gpu_fm.mojo` GPU kernel compilation memory.

from std.collections import Dict, List
from std.ffi import c_int, external_call
from std.memory import Pointer, unsafe_memcpy

from align_errors import AlignIoError
from linear_bgzf import MojoBamWriter

comptime _DUP_SENTINEL: UInt64 = 0xFFFFFFFFFFFFFFFF
comptime _SLOT_EMPTY: UInt64 = 0xFFFFFFFFFFFFFFFF
comptime _SLOT_MULTI: UInt64 = 0xFFFFFFFFFFFFFFFE
comptime _MAX_FLAT_PAIR_ID: UInt64 = 268435456  # 256M -> max ~2 GiB flat table
comptime _IO_BUF_SIZE: Int = 4 * 1024 * 1024
comptime _STAGE_BUF_SIZE: Int = 4 * 1024 * 1024


@always_inline
def _read_u32_le(ptr: Pointer[UInt8, ImmAnyOrigin], off: Int) -> UInt32:
    var b0 = UInt32(ptr[unsafe_offset=off])
    var b1 = UInt32(ptr[unsafe_offset=off + 1])
    var b2 = UInt32(ptr[unsafe_offset=off + 2])
    var b3 = UInt32(ptr[unsafe_offset=off + 3])
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@always_inline
def _read_i32_le(ptr: Pointer[UInt8, ImmAnyOrigin], off: Int) -> Int32:
    return Int32(_read_u32_le(ptr, off))


@always_inline
def _read_u64_le(ptr: Pointer[UInt8, ImmAnyOrigin], off: Int) -> UInt64:
    var lo = UInt64(_read_u32_le(ptr, off))
    var hi = UInt64(_read_u32_le(ptr, off + 4))
    return lo | (hi << 32)


def _fmt_run_path(runs_dir: String, rid: Int, suffix: String) -> String:
    var s = String(rid)
    var pad = String("")
    var need = 6 - s.byte_length()
    var i = 0
    while i < need:
        pad += "0"
        i += 1
    return runs_dir + "/run_" + pad + s + suffix


def _c_str_buf(s: String) -> List[UInt8]:
    var b = s.as_bytes()
    var out = List[UInt8](length=len(b) + 1, fill=UInt8(0))
    if len(b) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=b.unsafe_ptr(), count=len(b))
    return out^


struct _MappedKeys(Movable):
    """Zero-copy mmap of one `run_XXXXXX.keys` file matching `BamRunStore.write_keys`."""

    var addr: Int
    var size: Int
    var n: Int
    var path: String
    var off_dhi: Int
    var off_dlo: Int
    var off_score: Int
    var off_pair: Int
    var off_perm: Int
    var off_dupperm: Int

    def __init__(out self, path: String) raises:
        var pc = _c_str_buf(path)
        var fd = Int(external_call["open", c_int](pc.unsafe_ptr(), c_int(0)))
        _ = pc^
        if fd < 0:
            raise AlignIoError("open", path, "failed to open run keys").to_error()
        var sz = Int(
            external_call["lseek", Int64](c_int(fd), Int64(0), c_int(2))
        )
        if sz < 16:
            _ = external_call["close", c_int](c_int(fd))
            raise Error("run keys file too small: " + path)
        var mapped = external_call["mmap", Int](
            Int(0), UInt64(sz), c_int(1), c_int(1), c_int(fd), Int64(0)
        )
        _ = external_call["close", c_int](c_int(fd))
        if mapped == -1 or mapped == 0:
            raise AlignIoError("mmap", path, "failed to mmap run keys").to_error()

        var base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=mapped)
        # Validate magic b"MJRN\x01\x00\x00\x00"
        if (
            base[unsafe_offset=0] != UInt8(77)
            or base[unsafe_offset=1] != UInt8(74)
            or base[unsafe_offset=2] != UInt8(82)
            or base[unsafe_offset=3] != UInt8(78)
            or base[unsafe_offset=4] != UInt8(1)
            or base[unsafe_offset=5] != UInt8(0)
            or base[unsafe_offset=6] != UInt8(0)
            or base[unsafe_offset=7] != UInt8(0)
        ):
            _ = external_call["munmap", c_int](mapped, UInt64(sz))
            raise Error("bad run keys magic: " + path)

        var n = Int(_read_u64_le(base, 8))
        var expect = 16 + n * 44
        if n < 0 or sz < expect:
            _ = external_call["munmap", c_int](mapped, UInt64(sz))
            raise Error("truncated run keys file: " + path)

        self.addr = mapped
        self.size = sz
        self.n = n
        self.path = path
        var off = 16
        off += n * 8  # coord
        self.off_dhi = off
        off += n * 8
        self.off_dlo = off
        off += n * 8
        self.off_score = off
        off += n * 4
        self.off_pair = off
        off += n * 4
        off += n * 4  # rlen
        self.off_perm = off
        off += n * 4
        self.off_dupperm = off

    def unmap(mut self):
        if self.addr != 0 and self.size > 0:
            _ = external_call["munmap", c_int](self.addr, UInt64(self.size))
            self.addr = 0
            self.size = 0

    @always_inline
    def dhi(self, i: Int) -> UInt64:
        return Pointer[UInt64, ImmAnyOrigin](
            unsafe_from_address=self.addr + self.off_dhi
        )[unsafe_offset=i]

    @always_inline
    def dlo(self, i: Int) -> UInt64:
        return Pointer[UInt64, ImmAnyOrigin](
            unsafe_from_address=self.addr + self.off_dlo
        )[unsafe_offset=i]

    @always_inline
    def score(self, i: Int) -> UInt32:
        return Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=self.addr + self.off_score
        )[unsafe_offset=i]

    @always_inline
    def pair(self, i: Int) -> UInt32:
        return Pointer[UInt32, ImmAnyOrigin](
            unsafe_from_address=self.addr + self.off_pair
        )[unsafe_offset=i]

    @always_inline
    def perm(self, j: Int) -> Int:
        return Int(
            Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=self.addr + self.off_perm
            )[unsafe_offset=j]
        )

    @always_inline
    def dupperm(self, j: Int) -> Int:
        return Int(
            Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=self.addr + self.off_dupperm
            )[unsafe_offset=j]
        )


struct _DupHeapNode(Copyable, Movable):
    var dhi: UInt64
    var dlo: UInt64
    var rid: Int
    var orig: Int
    var pos: Int

    def __init__(out self, dhi: UInt64, dlo: UInt64, rid: Int, orig: Int, pos: Int):
        self.dhi = dhi
        self.dlo = dlo
        self.rid = rid
        self.orig = orig
        self.pos = pos


@always_inline
def _dup_less(a: _DupHeapNode, b: _DupHeapNode) -> Bool:
    if a.dhi != b.dhi:
        return a.dhi < b.dhi
    if a.dlo != b.dlo:
        return a.dlo < b.dlo
    if a.rid != b.rid:
        return a.rid < b.rid
    return a.orig < b.orig


def _dup_heap_push(mut h: List[_DupHeapNode], var node: _DupHeapNode):
    var i = len(h)
    h.append(node^)
    while i > 0:
        var p = (i - 1) >> 1
        if _dup_less(h[i], h[p]):
            var tmp = h[p].copy()
            h[p] = h[i].copy()
            h[i] = tmp^
            i = p
        else:
            break


def _dup_heap_pop(mut h: List[_DupHeapNode]) -> _DupHeapNode:
    var top = h[0].copy()
    var last_idx = len(h) - 1
    var last = h.pop()
    if last_idx > 0:
        h[0] = last^
        var n = len(h)
        var i = 0
        while True:
            var l = (i << 1) + 1
            var r = l + 1
            var s = i
            if l < n and _dup_less(h[l], h[s]):
                s = l
            if r < n and _dup_less(h[r], h[s]):
                s = r
            if s == i:
                break
            var tmp = h[i].copy()
            h[i] = h[s].copy()
            h[s] = tmp^
            i = s
    return top^


def _flush_dup_group(
    keys: List[_MappedKeys],
    mut flags: List[List[UInt8]],
    pending_rid: List[Int],
    pending_orig: List[Int],
    mut singleton_winner: Dict[UInt64, UInt64],
) -> Int:
    var np = len(pending_rid)
    if np == 0:
        return 0
    var r0 = pending_rid[0]
    var o0 = pending_orig[0]
    var g_dhi = keys[r0].dhi(o0)
    if g_dhi == _DUP_SENTINEL:
        return 0
    var g_dlo = keys[r0].dlo(o0)
    var best_pair = keys[r0].pair(o0)
    var best_score = keys[r0].score(o0)
    var best_rid = r0
    var best_orig = o0
    var k = 1
    while k < np:
        var rk = pending_rid[k]
        var ok = pending_orig[k]
        var sc = keys[rk].score(ok)
        var pid = keys[rk].pair(ok)
        if (
            sc > best_score
            or (sc == best_score and pid < best_pair)
            or (
                sc == best_score
                and pid == best_pair
                and (rk < best_rid or (rk == best_rid and ok < best_orig))
            )
        ):
            best_score = sc
            best_pair = pid
            best_rid = rk
            best_orig = ok
        k += 1
    var marked = 0
    k = 0
    while k < np:
        var rk2 = pending_rid[k]
        var ok2 = pending_orig[k]
        if keys[rk2].pair(ok2) != best_pair:
            flags[rk2][ok2] = UInt8(1)
            marked += 1
        k += 1
    if g_dlo == 0:
        singleton_winner[g_dhi] = (UInt64(best_rid) << 32) | UInt64(best_orig)
    return marked


def _markdup_runs_mojo(
    keys: List[_MappedKeys],
    mut flags: List[List[UInt8]],
) raises:
    var heap = List[_DupHeapNode]()
    var n_runs = len(keys)
    var rid = 0
    while rid < n_runs:
        if keys[rid].n > 0:
            var orig = keys[rid].dupperm(0)
            _dup_heap_push(
                heap,
                _DupHeapNode(keys[rid].dhi(orig), keys[rid].dlo(orig), rid, orig, 0),
            )
        rid += 1

    var pending_rid = List[Int]()
    var pending_orig = List[Int]()
    var cur_hi: UInt64 = 0
    var cur_lo: UInt64 = 0
    var singleton_winner = Dict[UInt64, UInt64]()

    while len(heap) > 0:
        var item = _dup_heap_pop(heap)
        if len(pending_rid) > 0 and (item.dhi != cur_hi or item.dlo != cur_lo):
            _ = _flush_dup_group(
                keys, flags, pending_rid, pending_orig, singleton_winner
            )
            pending_rid.clear()
            pending_orig.clear()
        if len(pending_rid) == 0:
            cur_hi = item.dhi
            cur_lo = item.dlo
        pending_rid.append(item.rid)
        pending_orig.append(item.orig)
        var nxt = item.pos + 1
        if nxt < keys[item.rid].n:
            var norig = keys[item.rid].dupperm(nxt)
            _dup_heap_push(
                heap,
                _DupHeapNode(
                    keys[item.rid].dhi(norig),
                    keys[item.rid].dlo(norig),
                    item.rid,
                    norig,
                    nxt,
                ),
            )
    _ = _flush_dup_group(keys, flags, pending_rid, pending_orig, singleton_winner)

    # Picard rule: a both-mapped pair beats any singleton/fragment sharing either end.
    if len(singleton_winner) > 0:
        rid = 0
        while rid < n_runs:
            var n = keys[rid].n
            var i = 0
            while i < n:
                var hi = keys[rid].dhi(i)
                var lo = keys[rid].dlo(i)
                if hi != _DUP_SENTINEL and lo != 0:
                    var slot = singleton_winner.get(hi)
                    if slot:
                        var packed = slot.value()
                        var wr = Int(packed >> 32)
                        var wo = Int(packed & 0xFFFFFFFF)
                        if flags[wr][wo] == 0:
                            flags[wr][wo] = UInt8(1)
                        _ = singleton_winner.pop(hi)
                    var slot2 = singleton_winner.get(lo)
                    if slot2:
                        var packed2 = slot2.value()
                        var wr2 = Int(packed2 >> 32)
                        var wo2 = Int(packed2 & 0xFFFFFFFF)
                        if flags[wr2][wo2] == 0:
                            flags[wr2][wo2] = UInt8(1)
                        _ = singleton_winner.pop(lo)
                i += 1
            rid += 1


def _reconcile_pe_dup_runs_mojo(
    keys: List[_MappedKeys],
    mut flags: List[List[UInt8]],
) -> Int:
    """Align duplicate flags by global pair id using a flat array (no Python dicts)."""
    var n_runs = len(keys)
    var max_pid: UInt64 = 0
    var any_rec = False
    var rid = 0
    while rid < n_runs:
        var n = keys[rid].n
        var i = 0
        while i < n:
            var p = UInt64(keys[rid].pair(i))
            if (not any_rec) or p > max_pid:
                max_pid = p
                any_rec = True
            i += 1
        rid += 1

    if any_rec and max_pid <= _MAX_FLAT_PAIR_ID:
        var table_n = Int(max_pid) + 1
        var first_slot = List[UInt64](length=table_n, fill=_SLOT_EMPTY)
        var second_slot = List[UInt64](length=table_n, fill=_SLOT_EMPTY)
        rid = 0
        while rid < n_runs:
            var n = keys[rid].n
            var i = 0
            while i < n:
                var pid = Int(keys[rid].pair(i))
                var packed = (UInt64(rid) << 32) | UInt64(i)
                var s1 = first_slot[pid]
                if s1 == _SLOT_EMPTY:
                    first_slot[pid] = packed
                elif second_slot[pid] == _SLOT_EMPTY:
                    second_slot[pid] = packed
                else:
                    second_slot[pid] = _SLOT_MULTI
                i += 1
            rid += 1
        var p = 0
        while p < table_n:
            var s1 = first_slot[p]
            var s2 = second_slot[p]
            if s1 != _SLOT_EMPTY and s2 != _SLOT_EMPTY and s2 != _SLOT_MULTI:
                var r0 = Int(s1 >> 32)
                var i0 = Int(s1 & 0xFFFFFFFF)
                var r1 = Int(s2 >> 32)
                var i1 = Int(s2 & 0xFFFFFFFF)
                if (
                    keys[r0].dhi(i0) != _DUP_SENTINEL
                    and keys[r1].dhi(i1) != _DUP_SENTINEL
                ):
                    if flags[r0][i0] != flags[r1][i1]:
                        flags[r0][i0] = UInt8(0)
                        flags[r1][i1] = UInt8(0)
            p += 1
        _ = first_slot^
        _ = second_slot^
    else:
        var s1_map = Dict[UInt64, UInt64]()
        var s2_map = Dict[UInt64, UInt64]()
        rid = 0
        while rid < n_runs:
            var n = keys[rid].n
            var i = 0
            while i < n:
                var pid_u = UInt64(keys[rid].pair(i))
                var packed = (UInt64(rid) << 32) | UInt64(i)
                var cur1 = s1_map.get(pid_u)
                if not cur1:
                    s1_map[pid_u] = packed
                else:
                    var cur2 = s2_map.get(pid_u)
                    if not cur2:
                        s2_map[pid_u] = packed
                    else:
                        s2_map[pid_u] = _SLOT_MULTI
                i += 1
            rid += 1
        for entry in s2_map.items():
            var pid_k = entry.key
            var s2_v = entry.value
            if s2_v == _SLOT_MULTI:
                continue
            var s1_opt = s1_map.get(pid_k)
            if not s1_opt:
                continue
            var s1_v = s1_opt.value()
            var r0 = Int(s1_v >> 32)
            var i0 = Int(s1_v & 0xFFFFFFFF)
            var r1 = Int(s2_v >> 32)
            var i1 = Int(s2_v & 0xFFFFFFFF)
            if (
                keys[r0].dhi(i0) != _DUP_SENTINEL
                and keys[r1].dhi(i1) != _DUP_SENTINEL
            ):
                if flags[r0][i0] != flags[r1][i1]:
                    flags[r0][i0] = UInt8(0)
                    flags[r1][i1] = UInt8(0)

    var marked = 0
    rid = 0
    while rid < n_runs:
        var n = len(flags[rid])
        var i = 0
        while i < n:
            marked += Int(flags[rid][i])
            i += 1
        rid += 1
    return marked


struct _BufferedRunReader(Movable):
    var fp: Int
    var buf: List[UInt8]
    var pos: Int
    var avail: Int
    var eof: Bool

    def __init__(out self, path: String) raises:
        var pc = _c_str_buf(path)
        var mc = _c_str_buf("rb")
        var fp = external_call["fopen", Int](pc.unsafe_ptr(), mc.unsafe_ptr())
        _ = pc^
        _ = mc^
        if fp == 0:
            raise AlignIoError("fopen", path, "failed to open BAM run for read").to_error()
        self.fp = fp
        self.buf = List[UInt8](length=_IO_BUF_SIZE, fill=UInt8(0))
        self.pos = 0
        self.avail = 0
        self.eof = False

    def close(mut self):
        if self.fp != 0:
            _ = external_call["fclose", c_int](self.fp)
            self.fp = 0

    def _refill(mut self):
        if self.eof or self.fp == 0:
            self.pos = 0
            self.avail = 0
            return
        var got = Int(
            external_call["fread", UInt64](
                self.buf.unsafe_ptr(), UInt64(1), UInt64(len(self.buf)), self.fp
            )
        )
        self.pos = 0
        self.avail = got
        if got == 0:
            self.eof = True

    def read_exact(mut self, dst: Pointer[UInt8, MutAnyOrigin], count: Int) -> Int:
        var done = 0
        while done < count:
            var rem = self.avail - self.pos
            if rem <= 0:
                self._refill()
                rem = self.avail - self.pos
                if rem <= 0:
                    return done
            var take = count - done
            if rem < take:
                take = rem
            unsafe_memcpy(
                dest=Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=Int(dst) + done
                ),
                src=Pointer[UInt8, ImmAnyOrigin](
                    unsafe_from_address=Int(self.buf.unsafe_ptr()) + self.pos
                ),
                count=take,
            )
            self.pos += take
            done += take
        return done

    def next_record(mut self, mut rec: List[UInt8]) raises -> Bool:
        if len(rec) < 4:
            rec.resize(4, UInt8(0))
        var got_hdr = self.read_exact(rec.unsafe_ptr(), 4)
        if got_hdr == 0:
            return False
        if got_hdr < 4:
            raise Error("truncated BAM run record header")
        var block = Int(
            _read_u32_le(
                Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(rec.unsafe_ptr())),
                0,
            )
        )
        if block < 32:
            raise Error("corrupt BAM run record block_size=" + String(block))
        var rlen = 4 + block
        if len(rec) < rlen:
            rec.resize(rlen, UInt8(0))
        var body_ptr = Pointer[UInt8, MutAnyOrigin](
            unsafe_from_address=Int(rec.unsafe_ptr()) + 4
        )
        var got_body = self.read_exact(body_ptr, block)
        if got_body < block:
            raise Error("truncated BAM run record body")
        return True


struct _CoordHeapNode(Copyable, Movable):
    var tid_key: UInt64
    var pos_key: UInt64
    var rid: Int

    def __init__(out self, tid_key: UInt64, pos_key: UInt64, rid: Int):
        self.tid_key = tid_key
        self.pos_key = pos_key
        self.rid = rid


@always_inline
def _coord_less(a: _CoordHeapNode, b: _CoordHeapNode) -> Bool:
    if a.tid_key != b.tid_key:
        return a.tid_key < b.tid_key
    if a.pos_key != b.pos_key:
        return a.pos_key < b.pos_key
    return a.rid < b.rid


def _coord_heap_push(mut h: List[_CoordHeapNode], var node: _CoordHeapNode):
    var i = len(h)
    h.append(node^)
    while i > 0:
        var p = (i - 1) >> 1
        if _coord_less(h[i], h[p]):
            var tmp = h[p].copy()
            h[p] = h[i].copy()
            h[i] = tmp^
            i = p
        else:
            break


def _coord_heap_pop(mut h: List[_CoordHeapNode]) -> _CoordHeapNode:
    var top = h[0].copy()
    var last_idx = len(h) - 1
    var last = h.pop()
    if last_idx > 0:
        h[0] = last^
        var n = len(h)
        var i = 0
        while True:
            var l = (i << 1) + 1
            var r = l + 1
            var s = i
            if l < n and _coord_less(h[l], h[s]):
                s = l
            if r < n and _coord_less(h[r], h[s]):
                s = r
            if s == i:
                break
            var tmp = h[i].copy()
            h[i] = h[s].copy()
            h[s] = tmp^
            i = s
    return top^


@always_inline
def _rec_coord_key(rec: List[UInt8], mut tid_key: UInt64, mut pos_key: UInt64):
    var p = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(rec.unsafe_ptr()))
    var tid = Int(_read_i32_le(p, 4))
    if tid < 0:
        tid_key = UInt64(1) << 31
        pos_key = 0
    else:
        tid_key = UInt64(tid)
        pos_key = UInt64(_read_u32_le(p, 8))


def merge_sorted_bam_runs(
    mut writer: MojoBamWriter,
    runs_dir: String,
    n_runs: Int,
    do_markdup: Bool = True,
) raises -> Int:
    """K-way merge coord-sorted BAM runs in pure Mojo straight into `MojoBamWriter`."""
    if n_runs <= 0:
        return 0
    var keys = List[_MappedKeys]()
    var flags = List[List[UInt8]]()
    var rid = 0
    while rid < n_runs:
        var kp = _fmt_run_path(runs_dir, rid, ".keys")
        var mk = _MappedKeys(kp)
        flags.append(List[UInt8](length=mk.n, fill=UInt8(0)))
        keys.append(mk^)
        rid += 1

    var dups_marked = 0
    if do_markdup:
        _markdup_runs_mojo(keys, flags)
        dups_marked = _reconcile_pe_dup_runs_mojo(keys, flags)

    var readers = List[_BufferedRunReader]()
    var heads = List[List[UInt8]]()
    var head_rlen = List[Int]()
    var head_j = List[Int]()
    var heap = List[_CoordHeapNode]()

    rid = 0
    while rid < n_runs:
        var bp = _fmt_run_path(runs_dir, rid, ".bam.bin")
        var rdr = _BufferedRunReader(bp)
        var hbuf = List[UInt8](capacity=512)
        var has_rec = rdr.next_record(hbuf)
        var rlen = 0
        if has_rec:
            var p = Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=Int(hbuf.unsafe_ptr())
            )
            rlen = 4 + Int(_read_u32_le(p, 0))
            var tk: UInt64 = 0
            var pk: UInt64 = 0
            _rec_coord_key(hbuf, tk, pk)
            _coord_heap_push(heap, _CoordHeapNode(tk, pk, rid))
        readers.append(rdr^)
        heads.append(hbuf^)
        head_rlen.append(rlen)
        head_j.append(0)
        rid += 1

    var stage = List[UInt8](length=_STAGE_BUF_SIZE, fill=UInt8(0))
    var stage_off = 0
    while len(heap) > 0:
        var item = _coord_heap_pop(heap)
        var r = item.rid
        var j = head_j[r]
        var orig = keys[r].perm(j)
        var rlen = head_rlen[r]
        if flags[r][orig] != 0:
            # BAM flag uint16 LE lives at offset 18..19; 0x0400 sets bit 2 of byte 19.
            heads[r][19] = heads[r][19] | UInt8(0x04)

        if stage_off + rlen > len(stage):
            if stage_off > 0:
                writer.write_raw(Int(stage.unsafe_ptr()), stage_off)
                stage_off = 0
            if rlen > len(stage):
                writer.write_raw(Int(heads[r].unsafe_ptr()), rlen)
            else:
                unsafe_memcpy(
                    dest=stage.unsafe_ptr(),
                    src=heads[r].unsafe_ptr(),
                    count=rlen,
                )
                stage_off = rlen
        else:
            unsafe_memcpy(
                dest=Pointer[UInt8, MutAnyOrigin](
                    unsafe_from_address=Int(stage.unsafe_ptr()) + stage_off
                ),
                src=heads[r].unsafe_ptr(),
                count=rlen,
            )
            stage_off += rlen

        var has_nxt = readers[r].next_record(heads[r])
        head_j[r] = j + 1
        if has_nxt:
            var p2 = Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=Int(heads[r].unsafe_ptr())
            )
            head_rlen[r] = 4 + Int(_read_u32_le(p2, 0))
            var tk2: UInt64 = 0
            var pk2: UInt64 = 0
            _rec_coord_key(heads[r], tk2, pk2)
            _coord_heap_push(heap, _CoordHeapNode(tk2, pk2, r))

    if stage_off > 0:
        writer.write_raw(Int(stage.unsafe_ptr()), stage_off)
    _ = stage^

    rid = 0
    while rid < n_runs:
        readers[rid].close()
        keys[rid].unmap()
        rid += 1
    return dups_marked
