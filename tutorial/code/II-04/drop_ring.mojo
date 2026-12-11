# A lock-free ring for one producer and one consumer whose push never
# fails: when the ring is full, it drops the oldest value and counts it.
from std.atomic import Atomic, Ordering
from std.collections import Optional
from std.memory import bitcast
from std.utils import StaticTuple

comptime CACHE_LINE = 128  # Apple M: 128 bytes, x86: 64


# Invariant: 0 <= tail - head <= capacity is the number of values, in the
# slots head & mask, ..., (tail - 1) & mask.  Only the producer writes tail
# and the slots; head only grows, by compare-exchange, from both sides.
struct DropRing(not Movable):
    var capacity: UInt64
    var mask: UInt64  # capacity - 1: the slot of counter c is c & mask
    # Atomic, because after a drop the producer writes the slot of the
    # dropped value, which the consumer may be reading at that moment; the
    # consumer then discards what it has read.
    var slots: List[UInt64]
    var _pad0: StaticTuple[UInt8, CACHE_LINE]
    var head: Atomic[UInt64]
    var tail_cache: UInt64  # the consumer's last copy of tail
    var _pad1: StaticTuple[UInt8, CACHE_LINE]
    var tail: Atomic[UInt64]
    var head_cache: UInt64  # the producer's last copy of head
    var drops: Atomic[UInt64]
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
        self.drops = Atomic[UInt64](0)
        self._pad2 = StaticTuple[UInt8, CACHE_LINE]()

    # the slot of counter c, accessed atomically
    def slot(mut self, c: UInt64) -> Pointer[UInt64, MutUntrackedOrigin]:
        return (
            self.slots.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_offset(Int(c & self.mask))
        )

    # Producer only.  Appends v; drops the oldest value if the ring is full.
    def push(mut self, v: UInt64):
        var t = self.tail.load[ordering=Ordering.RELAXED]()  # mine
        # head_cache stays a lower bound of head, because head only grows:
        # if the ring does not look full, it is not full
        if t - self.head_cache == self.capacity:
            # looks full: read head (acquire: the consumer has finished
            # reading the slot that its compare-exchange freed)
            self.head_cache = self.head.load[ordering=Ordering.ACQUIRE]()
            if t - self.head_cache == self.capacity:
                # full: drop the oldest value, unless the consumer takes it
                # first; then the exchange fails, h becomes the new head,
                # and there is room (acquire for the same reason)
                var h = self.head_cache
                if self.head.compare_exchange[
                    success_ordering=Ordering.ACQUIRE,
                    failure_ordering=Ordering.ACQUIRE,
                ](h, h + 1):
                    _ = self.drops.fetch_add[ordering=Ordering.RELAXED](1)
                    h = h + 1
                self.head_cache = h
        Atomic[UInt64].store[ordering=Ordering.RELAXED](self.slot(t), v)
        self.tail.store[ordering=Ordering.RELEASE](t + 1)  # publishes it

    # Consumer only.  Removes and returns the oldest value, None if empty.
    def try_pop(mut self) -> Optional[UInt64]:
        var h = self.head.load[ordering=Ordering.RELAXED]()
        while True:
            # Looks empty?  Not h == tail_cache: the producer moves head
            # forward, also past the consumer's copy of tail, so the test
            # compares with a sign.
            if bitcast[DType.int64](self.tail_cache - h) <= 0:
                # acquire: the slots below tail were written before tail
                self.tail_cache = self.tail.load[ordering=Ordering.ACQUIRE]()
                if bitcast[DType.int64](self.tail_cache - h) <= 0:
                    return None
            var v = Atomic[UInt64].load[ordering=Ordering.RELAXED](self.slot(h))
            # The value is ours only if head is still h after the read.
            # Release: the producer may then write the slot again.  If the
            # producer has dropped value h meanwhile, it may have written a
            # newer value into the slot: v is discarded, h is the new head,
            # and the loop tries again.
            if self.head.compare_exchange[
                success_ordering=Ordering.RELEASE,
                failure_ordering=Ordering.RELAXED,
            ](h, h + 1):
                return v

    # Any thread: the number of dropped values so far.
    def dropped(self) -> UInt64:
        return self.drops.load[ordering=Ordering.RELAXED]()
