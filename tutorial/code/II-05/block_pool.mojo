# A lock-free pool of blocks of one size, for any number of threads: the
# free blocks form a stack of block indices (a Treiber stack).
from std.atomic import Atomic, Ordering
from std.collections import Optional
from std.memory.alloc import alloc, dealloc, Alignment, Allocation, Layout


# The head packs the index of the first free block (low 32 bits) and a tag
# (high 32 bits) that every change of the head increments (next_tag).
# TAG = False keeps the tag at 0 and shows the ABA problem (a value
# changes from A to B and back to A, and an exchange does not notice).
struct BlockPool[TAG: Bool = True](not Movable):
    comptime NIL = UInt32(0xFFFFFFFF)  # no block
    comptime ALIGN = 16  # as memory from malloc
    comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]

    var stride: Int  # the block size rounded up to ALIGN
    var memory: Allocation[UInt8, alignment=Alignment.of_bytes[Self.ALIGN]()]
    # next[i]: the block after block i in the list of free blocks; in an
    # array of their own, accessed atomically (see the text)
    var next: List[UInt32]
    var head: Atomic[UInt64]

    def __init__(out self, block_size: Int, blocks: Int):
        self.stride = (block_size + Self.ALIGN - 1) // Self.ALIGN * Self.ALIGN
        self.memory = alloc(
            Layout[UInt8, alignment=Alignment.of_bytes[Self.ALIGN]()](
                count=self.stride * blocks
            )
        )
        self.next = List[UInt32](unsafe_uninit_length=blocks)
        for i in range(blocks):
            self.next[i] = UInt32(i + 1) if i + 1 < blocks else Self.NIL
        self.head = Atomic[UInt64](Self.pack(0 if blocks > 0 else Self.NIL, 0))

    def __deinit__(deinit self):
        dealloc(self.memory^)

    @staticmethod
    def pack(index: UInt32, tag: UInt32) -> UInt64:
        return UInt64(tag) << 32 | UInt64(index)

    @staticmethod
    def index(h: UInt64) -> UInt32:
        return UInt32(h & 0xFFFFFFFF)

    @staticmethod
    def next_tag(h: UInt64) -> UInt32:
        comptime if Self.TAG:
            return UInt32(h >> 32) + 1
        else:
            return 0

    def link(mut self, i: UInt32) -> Pointer[UInt32, MutUntrackedOrigin]:
        return (
            self.next.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(Int(i))
        )

    def block(self, i: UInt32) -> Self.BytePtr:
        return Self.BytePtr(
            unsafe_from_address=Int(self.memory.unsafe_ptr())
            + Int(i) * self.stride
        )

    # a free block, None if the pool is exhausted
    def allocate(mut self) -> Optional[Self.BytePtr]:
        # Acquire, also when the exchange fails and reloads h: the thread
        # that pushed block i set next[i] and released head, and it was the
        # last to write block i.
        var h = self.head.load[ordering=Ordering.ACQUIRE]()
        while True:
            var i = Self.index(h)
            if i == Self.NIL:
                return None
            var j = Atomic[UInt32].load[ordering=Ordering.RELAXED](self.link(i))
            if self.head.compare_exchange[
                success_ordering=Ordering.ACQUIRE,
                failure_ordering=Ordering.ACQUIRE,
                weak=True,
            ](h, Self.pack(j, Self.next_tag(h))):
                return self.block(i)

    # returns block p to the pool
    def deallocate(mut self, p: Self.BytePtr):
        var i = UInt32((Int(p) - Int(self.memory.unsafe_ptr())) // self.stride)
        var h = self.head.load[ordering=Ordering.RELAXED]()
        while True:
            Atomic[UInt32].store[ordering=Ordering.RELAXED](
                self.link(i), Self.index(h)
            )
            # release: publishes next[i] and the caller's writes to block i
            if self.head.compare_exchange[
                success_ordering=Ordering.RELEASE,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](h, Self.pack(i, Self.next_tag(h))):
                return
