# The arena for many threads: the offset is atomic, and a compare-exchange
# moves it forward.  reset() only while no thread allocates.
from std.atomic import Atomic, Ordering
from std.collections import Optional
from arena import Allocator


struct SharedArena(Allocator, not Movable):
    comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]

    var begin: Int  # the address of the buffer
    var capacity: Int
    var offset: Atomic[Int]  # the end of the last block: offset <= capacity
    var high: Int  # the largest offset of the cycles before

    def __init__(out self, buffer: Self.BytePtr, capacity: Int):
        self.begin = Int(buffer)
        self.capacity = capacity
        self.offset = Atomic[Int](0)
        self.high = 0

    # as Arena.allocate, from any thread at the same time
    def allocate(mut self, size: Int, alignment: Int) -> Optional[Self.BytePtr]:
        # Relaxed: the offset is not a message.  Every thread gets a range
        # of its own and writes only into it.
        var offset = self.offset.load[ordering=Ordering.RELAXED]()
        while True:
            var next = self.begin + offset
            var padding = -next & (alignment - 1)
            var left = self.capacity - offset
            if padding > left or size > left - padding:
                return None
            # if another thread was faster, offset now holds its end
            if self.offset.compare_exchange[
                success_ordering=Ordering.RELAXED,
                failure_ordering=Ordering.RELAXED,
                weak=True,
            ](offset, offset + padding + size):
                return Self.BytePtr(unsafe_from_address=next + padding)

    # only while no thread allocates, e.g. after join()
    def reset(mut self):
        self.high = self.high_water()
        self.offset.store[ordering=Ordering.RELAXED](0)

    def used(mut self) -> Int:
        return self.offset.load[ordering=Ordering.RELAXED]()

    def high_water(mut self) -> Int:
        return max(self.high, self.used())
