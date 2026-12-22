# Smoke: Mojo stream map on toy GBZ fixture (no Python quartet_map hot loop).

from std.collections import List
from std.sys import exit
from std.python import Python

from giraffe_gbz import map_gbz_native
from mojo_align_env import giraffe_fixture_root


def main() raises:
    var root = giraffe_fixture_root()
    var gbz_toy = root + "/gbz_toy"
    var os_mod = Python.import_module("os")
    var tmp = Python.import_module("tempfile")
    var td = String(tmp.mkdtemp(prefix="mojo_stream_"))
    os_mod.environ["MOJO_ALIGN_SEGMENTS_CACHE"] = td
    var pathlib = Python.import_module("pathlib")
    var sys_mod = Python.import_module("sys")
    var builtins = Python.import_module("builtins")
    var fixture = pathlib.Path(root)
    var repo = fixture.parents[3]
    _ = sys_mod.path.insert(0, builtins.str(repo / "giraffe" / "python"))
    _ = sys_mod.path.insert(0, builtins.str(repo / "methylgrapher"))
    var segment_pack = Python.import_module("segment_pack")
    var gbz_path = gbz_toy + "/toy.wl.C2T.giraffe.gbz"
    var pack_out = td + "/toy.wl.C2T.giraffe.gbz.mojo_segments"
    _ = segment_pack.build_dense_pack_from_gfa(
        gbz_toy + "/toy.wl.gfa", pack_out, source_gbz=gbz_path
    )
    os_mod.environ["METHYLGRAPHER_GPU_REQUIRE"] = "0"
    os_mod.environ["METHYLGRAPHER_PROFILE_STAGES"] = "1"
    os_mod.environ["MOJO_ALIGN_READ_BATCH"] = "8"

    var out_gaf = td + "/out.gaf"
    var n = map_gbz_native(
        gbz_toy + "/toy.wl.C2T.giraffe.gbz",
        root + "/R1.fastq",
        out_gaf,
        root + "/R2.fastq",
        gbz_toy + "/toy.wl.C2T.dist",
        gbz_toy + "/toy.wl.C2T.shortread.withzip.min",
        gbz_toy + "/toy.wl.C2T.shortread.zipcodes",
        5,
        "cpu",
    )
    print("smoke_mojo_stream_map records=", n, " gaf=", out_gaf)
    var fh = builtins.open(out_gaf, "r")
    var body = String(fh.read())
    fh.close()
    print("gaf_bytes=", body.byte_length())
    if n < 1:
        print("FAIL: expected mapped records")
        exit(1)
    if body.byte_length() < 10:
        print("FAIL: empty GAF")
        exit(1)
    # Must not have gone through Python quartet_map banner
    var seed = String(os_mod.environ.get("METHYLGRAPHER_LAST_SEED_BACKEND", ""))
    print("seed_backend=", seed)
    if "mojo_min_mmap" not in seed:
        print("FAIL: expected mojo_min_mmap seed backend, got ", seed)
        exit(1)
    if "host-nvidia-fallback" in seed or "cupy-" in seed:
        print("FAIL: CuPy/host-nvidia-fallback must not be production seed backend")
        exit(1)
    print("PASS")
    exit(0)
