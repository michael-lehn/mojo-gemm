# One shared arena or one arena per thread: 8 threads allocate 1000000
# blocks of 16 bytes each, and write the first byte of every block.
from std.time import perf_counter_ns
from std.utils import StaticTuple
from arena import Arena
from shared_arena import SharedArena
from threads import Runnable, Thread

comptime THREADS = 8
comptime BLOCKS = 1_000_000  # per thread
comptime SIZE = 16
comptime CACHE_LINE = 128  # Apple M: 128 bytes, x86: 64


struct OnShared(Movable, Runnable):
    var arena: Pointer[SharedArena, MutUntrackedOrigin]

    def __init__(out self, arena: Pointer[SharedArena, MutUntrackedOrigin]):
        self.arena = arena

    def run(mut self):
        for _ in range(BLOCKS):
            self.arena[].allocate(SIZE, 8).value()[] = 1


# The arena of a thread lies in its job, on a cache line of its own.
struct OnOwn(Movable, Runnable):
    var _pad0: StaticTuple[UInt8, CACHE_LINE]
    var arena: Arena
    var _pad1: StaticTuple[UInt8, CACHE_LINE]

    def __init__(out self, buffer: Arena.BytePtr):
        self._pad0 = StaticTuple[UInt8, CACHE_LINE]()
        self.arena = Arena(buffer, BLOCKS * SIZE)
        self._pad1 = StaticTuple[UInt8, CACHE_LINE]()

    def run(mut self):
        for _ in range(BLOCKS):
            self.arena.allocate(SIZE, 8).value()[] = 1


def main():
    var buffer = List[UInt8](unsafe_uninit_length=THREADS * BLOCKS * SIZE)
    var p = buffer.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for _ in range(3):
        var shared = SharedArena(p, THREADS * BLOCKS * SIZE)
        var s = Pointer(to=shared).unsafe_origin_cast[MutUntrackedOrigin]()
        var t0 = perf_counter_ns()
        var a = List[Thread[OnShared]]()
        for _ in range(THREADS):
            a.append(Thread(OnShared(s)))
        for i in range(THREADS):
            a[i].join()
        var t1 = perf_counter_ns()
        var b = List[Thread[OnOwn]]()
        for i in range(THREADS):
            b.append(Thread(OnOwn(p.unsafe_offset(i * BLOCKS * SIZE))))
        for i in range(THREADS):
            b[i].join()
        var t2 = perf_counter_ns()
        print(
            "shared arena:",
            (t1 - t0) // 1_000_000,
            "ms   one arena per thread:",
            (t2 - t1) // 1_000_000,
            "ms",
        )
        _ = shared.used()  # the arena lives until here
    _ = buffer^  # the buffer lives until here
