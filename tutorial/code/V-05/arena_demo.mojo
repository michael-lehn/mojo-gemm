# One cycle after the other with the same buffer: the high-water mark is
# the size the buffer needs.
from arena import Arena


def main():
    var buffer = List[UInt8](unsafe_uninit_length=100)
    var p = buffer.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var arena = Arena(p.unsafe_offset(1), 99)  # an odd address on purpose
    for cycle in range(3):
        var a = arena.allocate(3, 1)
        var b = arena.allocate(8 * (cycle + 1), 8)
        var c = arena.allocate(16, 16)
        print(
            "cycle",
            cycle,
            " b % 8 =",
            (Int(b.value()) % 8),
            " c % 16 =",
            Int(c.value()) % 16 if c else -1,
            " used",
            arena.used(),
            " high water",
            arena.high_water(),
        )
        _ = a
        arena.reset()
    print("does not fit:", Bool(arena.allocate(100, 1)), " used", arena.used())
    _ = buffer^  # the buffer lives until here
