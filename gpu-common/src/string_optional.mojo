# Mojo 1.3: `String.find` / `rfind` return `Optional[Int]` (.some / .none).
# Use `needle in hay` for presence; use `optional_find` when you need the offset.

def optional_find(hay: String, needle: String) -> Optional[Int]:
    """Byte offset of the first `needle` in `hay`, or none if absent or empty."""
    if needle.byte_length() == 0:
        return Optional[Int](None)
    return hay.find(needle)