# 16 threads share a pool of 4 blocks.  Each thread takes a block 200000
# times, writes a mark into all its 8 words, reads them back twice and
# returns the block.  A block that two threads hold at the same time shows
# up as a wrong mark.
from block_pool import BlockPool, BytePtr
from threads import Runnable, Thread

comptime THREADS = 16
comptime ROUNDS = 200_000


struct Worker[TAG: Bool](Movable, Runnable):
    var pool: Pointer[BlockPool[Self.TAG], MutUntrackedOrigin]
    var tid: UInt64
    var errors: Int

    def __init__(
        out self,
        pool: Pointer[BlockPool[Self.TAG], MutUntrackedOrigin],
        tid: Int,
    ):
        self.pool = pool
        self.tid = UInt64(tid)
        self.errors = 0

    def run(mut self):
        for r in range(ROUNDS):
            var b = self.pool[].allocate()
            while not b:
                b = self.pool[].allocate()
            var w = b.value().unsafe_bitcast[UInt64]()
            var mark = self.tid << 32 | UInt64(r)
            for k in range(8):
                w[unsafe_offset=k] = mark
            for _ in range(2):
                for k in range(8):
                    if w[unsafe_offset=k] != mark:
                        self.errors += 1
            self.pool[].deallocate(b.value())


def check[TAG: Bool]():
    var pool = BlockPool[TAG](64, 4)
    var p = Pointer(to=pool).unsafe_origin_cast[MutUntrackedOrigin]()
    var threads = List[Thread[Worker[TAG]]]()
    for tid in range(THREADS):
        threads.append(Thread(Worker[TAG](p, tid)))
    var errors = 0
    for i in range(THREADS):
        threads[i].join()
        errors += threads[i].job().errors
    # exactly 4 blocks must be left; stop after 5 (the list may be a cycle)
    var left = 0
    while left < 5 and pool.allocate():
        left += 1
    print(
        "tag" if TAG else "no tag",
        " wrong marks:",
        errors,
        " blocks left:",
        left,
        "(of 4)",
    )


def main():
    check[True]()
    check[False]()
