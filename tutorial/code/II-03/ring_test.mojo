# A producer passes 1, ..., n through the ring, the consumer checks that
# they arrive in order.
from std.atomic import Ordering
from ring import Ring
from threads import Runnable, Thread


struct Producer[P: Ordering](Movable, Runnable):
    var ring: Pointer[Ring[Self.P], MutUntrackedOrigin]
    var n: UInt64

    def __init__(
        out self, ring: Pointer[Ring[Self.P], MutUntrackedOrigin], n: Int
    ):
        self.ring = ring
        self.n = UInt64(n)

    def run(mut self):
        var v = UInt64(1)
        while v <= self.n:
            if self.ring[].try_push(v):
                v += 1


struct Consumer[P: Ordering](Movable, Runnable):
    var ring: Pointer[Ring[Self.P], MutUntrackedOrigin]
    var n: UInt64
    var errors: Int

    def __init__(
        out self, ring: Pointer[Ring[Self.P], MutUntrackedOrigin], n: Int
    ):
        self.ring = ring
        self.n = UInt64(n)
        self.errors = 0

    def run(mut self):
        var expected = UInt64(1)
        while expected <= self.n:
            var r = self.ring[].try_pop()
            if r:
                if r.value() != expected:
                    self.errors += 1
                expected += 1


# the number of values that arrived wrong
def errors[P: Ordering](capacity: Int, n: Int) -> Int:
    var ring = Ring[P](capacity)
    var p = Pointer(to=ring).unsafe_origin_cast[MutUntrackedOrigin]()
    var producer = Thread(Producer[P](p, n))
    var consumer = Thread(Consumer[P](p, n))
    producer.join()
    consumer.join()
    _ = ring.capacity  # the ring lives until both threads are joined
    return consumer.job().errors


def main():
    for c in [1024, 1, 2]:
        var n = 10_000_000 if c == 1024 else 1_000_000
        print(
            "capacity",
            c,
            " values",
            n,
            " errors with release:",
            errors[Ordering.RELEASE](c, n),
            " with relaxed:",
            errors[Ordering.RELAXED](c, n),
        )
