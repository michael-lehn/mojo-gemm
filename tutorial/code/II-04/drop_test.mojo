# The producer pushes 1, ..., n and pauses now and then, so that the
# consumer finds the ring empty; the consumer pauses more often, so that
# the ring overflows.  Every value must arrive once, in order, or be
# dropped.
from std.time import sleep
from drop_ring import DropRing
from threads import Runnable, Thread

comptime RingPtr = Pointer[DropRing, MutUntrackedOrigin]


struct Producer(Movable, Runnable):
    var ring: RingPtr
    var n: Int

    def __init__(out self, ring: RingPtr, n: Int):
        self.ring = ring
        self.n = n

    def run(mut self):
        for v in range(1, self.n + 1):
            self.ring[].push(UInt64(v))
            if v % 1000 == 0:
                sleep(20e-6)


struct Consumer(Movable, Runnable):
    var ring: RingPtr
    var n: UInt64
    var pause: Int  # pause after every `pause` values
    var received: UInt64
    var last: UInt64
    var errors: Int

    def __init__(out self, ring: RingPtr, n: Int, pause: Int):
        self.ring = ring
        self.n = UInt64(n)
        self.pause = pause
        self.received = 0
        self.last = 0
        self.errors = 0

    def run(mut self):
        while self.last < self.n:
            var r = self.ring[].try_pop()
            if r:
                var v = r.value()
                if v <= self.last:  # the values must increase strictly
                    self.errors += 1
                self.last = v
                self.received += 1
                if Int(self.received) % self.pause == 0:
                    sleep(20e-6)


def check(capacity: Int, n: Int, pause: Int):
    var ring = DropRing(capacity)
    var p = Pointer(to=ring).unsafe_origin_cast[MutUntrackedOrigin]()
    var producer = Thread(Producer(p, n))
    var consumer = Thread(Consumer(p, n, pause))
    producer.join()
    consumer.join()
    var c = Pointer(to=consumer.job())
    var dropped = ring.dropped()
    var ok = (
        c[].errors == 0
        and c[].received + dropped == UInt64(n)
        and c[].last == UInt64(n)
        and dropped > 0
    )
    print(
        "capacity",
        capacity,
        " received",
        c[].received,
        " dropped",
        dropped,
        " errors",
        c[].errors,
        " ->",
        "ok" if ok else "WRONG",
    )


def main():
    check(64, 2_000_000, 300)
    check(1, 1_000_000, 3000)
    check(2, 1_000_000, 3000)
