# A lock-free queue for one producer and one consumer (SPSC: single
# producer, single consumer): a ring with two free-running counters.
from std.atomic import Atomic, Ordering
from std.collections import Optional
from std.utils import StaticTuple

comptime CACHE_LINE = 128  # Apple M: 128 bytes, x86: 64


# Invariant: 0 <= tail - head <= capacity is the number of values, in the
# slots head & mask, ..., (tail - 1) & mask.  Only the producer writes tail
# and the free slots, only the consumer writes head.  PUBLISH is the
# ordering of the store of tail: RELEASE is right, RELAXED shows the bug.
struct Ring[PUBLISH: Ordering = Ordering.RELEASE](not Movable):
    var capacity: UInt64
    var mask: UInt64  # capacity - 1: the slot of counter c is c & mask
    var slots: List[UInt64]
    var _pad0: StaticTuple[UInt8, CACHE_LINE]
    var head: Atomic[UInt64]
    var tail_cache: UInt64  # the consumer's last copy of tail
    var _pad1: StaticTuple[UInt8, CACHE_LINE]
    var tail: Atomic[UInt64]
    var head_cache: UInt64  # the producer's last copy of head
    var _pad2: StaticTuple[UInt8, CACHE_LINE]

    def __init__(out self, capacity: Int):
        debug_assert[assert_mode="safe"](
            capacity >= 1 and capacity & (capacity - 1) == 0,
            "capacity must be a power of two",
        )
        self.capacity = UInt64(capacity)
        self.mask = UInt64(capacity - 1)
        self.slots = List[UInt64](unsafe_uninit_length=capacity)
        self._pad0 = StaticTuple[UInt8, CACHE_LINE]()
        self.head = Atomic[UInt64](0)
        self.tail_cache = 0
        self._pad1 = StaticTuple[UInt8, CACHE_LINE]()
        self.tail = Atomic[UInt64](0)
        self.head_cache = 0
        self._pad2 = StaticTuple[UInt8, CACHE_LINE]()

    # Producer only.  Appends v, or returns False if the ring is full.
    def try_push(mut self, v: UInt64) -> Bool:
        var t = self.tail.load[ordering=Ordering.RELAXED]()  # mine
        if t - self.head_cache == self.capacity:
            # looks full: only now read the consumer's counter (acquire:
            # the consumer has finished reading the slot it freed)
            self.head_cache = self.head.load[ordering=Ordering.ACQUIRE]()
            if t - self.head_cache == self.capacity:
                return False
        self.slots[Int(t & self.mask)] = v
        self.tail.store[ordering=Self.PUBLISH](t + 1)  # publishes the slot
        return True

    # Consumer only.  Removes and returns the oldest value, None if empty.
    def try_pop(mut self) -> Optional[UInt64]:
        var h = self.head.load[ordering=Ordering.RELAXED]()  # mine
        if h == self.tail_cache:
            # looks empty: only now read the producer's counter (acquire:
            # the slot was written before tail was released)
            self.tail_cache = self.tail.load[ordering=Ordering.ACQUIRE]()
            if h == self.tail_cache:
                return None
        var v = self.slots[Int(h & self.mask)]
        self.head.store[ordering=Ordering.RELEASE](h + 1)  # frees the slot
        return v
