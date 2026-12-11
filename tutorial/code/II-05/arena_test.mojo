# 8 threads allocate from one arena until it is full: blocks of 1 to 24
# bytes, aligned to 1, 2, 4 or 8 bytes.  Every thread fills its blocks
# with its own mark; after join() a block with a wrong mark overlaps
# another one.  Once with SharedArena, once with Arena (for one thread).
from std.collections import Optional
from arena import Allocator, Arena
from shared_arena import SharedArena
from threads import Runnable, Thread

comptime THREADS = 8
comptime CAPACITY = 1 << 16
comptime BLOCKS = CAPACITY  # at most per thread


struct Worker[A: Allocator](Movable, Runnable):
    var arena: Pointer[Self.A, MutUntrackedOrigin]
    var mark: UInt8
    var address: List[Int]
    var size: List[Int]
    var misaligned: Int

    def __init__(
        out self, arena: Pointer[Self.A, MutUntrackedOrigin], tid: Int
    ):
        self.arena = arena
        self.mark = UInt8(tid + 1)
        # reserved here, so that the thread itself allocates nothing
        self.address = List[Int](capacity=BLOCKS)
        self.size = List[Int](capacity=BLOCKS)
        self.misaligned = 0

    def run(mut self):
        for r in range(BLOCKS):
            var size = 1 + (7 * r + Int(self.mark)) % 24
            var alignment = 1 << (r % 4)
            var b = self.arena[].allocate(size, alignment)
            if not b:
                return
            var p = b.value()
            if Int(p) % alignment != 0:
                self.misaligned += 1
            for k in range(size):
                p[unsafe_offset=k] = self.mark
            self.address.append(Int(p))
            self.size.append(size)


def check[A: Allocator](name: String, mut arena: A):
    var p = Pointer(to=arena).unsafe_origin_cast[MutUntrackedOrigin]()
    var threads = List[Thread[Worker[A]]]()
    for tid in range(THREADS):
        threads.append(Thread(Worker[A](p, tid)))
    var blocks = 0
    var wrong = 0
    var misaligned = 0
    for i in range(THREADS):
        threads[i].join()
        ref w = threads[i].job()
        misaligned += w.misaligned
        for j in range(len(w.address)):
            blocks += 1
            var q = Pointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=w.address[j]
            )
            for k in range(w.size[j]):
                if q[unsafe_offset=k] != w.mark:
                    wrong += 1
                    break
    print(
        name,
        " blocks:",
        blocks,
        " overlapping:",
        wrong,
        " misaligned:",
        misaligned,
    )


def main():
    var buffer = List[UInt8](unsafe_uninit_length=CAPACITY)
    var p = buffer.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var shared = SharedArena(p, CAPACITY)
    check("SharedArena", shared)
    var plain = Arena(p, CAPACITY)
    check("Arena      ", plain)
    _ = buffer^  # the buffer lives until here
