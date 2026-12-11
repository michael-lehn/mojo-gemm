# Two threads increment one counter, 10 million times each.
from std.atomic import Atomic, Ordering
from threads import Runnable, Thread

comptime N = 10_000_000
comptime CounterPtr = Pointer[UInt64, MutUntrackedOrigin]


# load and store are atomic each, the increment is not
struct LoadStore(Movable, Runnable):
    var counter: CounterPtr

    def __init__(out self, counter: CounterPtr):
        self.counter = counter

    def run(mut self):
        for _ in range(N):
            var v = Atomic[UInt64].load[ordering=Ordering.RELAXED](self.counter)
            Atomic[UInt64].store[ordering=Ordering.RELAXED](self.counter, v + 1)


# one atomic read-modify-write operation
struct FetchAdd(Movable, Runnable):
    var counter: CounterPtr

    def __init__(out self, counter: CounterPtr):
        self.counter = counter

    def run(mut self):
        for _ in range(N):
            _ = Atomic[UInt64].fetch_add[ordering=Ordering.RELAXED](
                self.counter, 1
            )


def main():
    var c1 = UInt64(0)
    var p1 = Pointer(to=c1).unsafe_origin_cast[MutUntrackedOrigin]()
    var a = Thread(LoadStore(p1))
    var b = Thread(LoadStore(p1))
    a.join()
    b.join()
    print("load, +1, store:", c1, "of", 2 * N)

    var c2 = UInt64(0)
    var p2 = Pointer(to=c2).unsafe_origin_cast[MutUntrackedOrigin]()
    var c = Thread(FetchAdd(p2))
    var d = Thread(FetchAdd(p2))
    c.join()
    d.join()
    print("fetch_add:      ", c2, "of", 2 * N)
