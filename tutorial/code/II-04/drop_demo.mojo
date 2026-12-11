# The drop ring of capacity 4 on one thread.
from drop_ring import DropRing


def pop_all(mut q: DropRing):
    var r = q.try_pop()
    while r:
        print(" " + String(r.value()), end="")
        r = q.try_pop()
    print()


def main():
    var q = DropRing(4)
    for v in range(1, 4):
        q.push(UInt64(v))
    print("pop ->", q.try_pop().value())
    for v in range(4, 9):
        q.push(UInt64(v))
    print("dropped:", q.dropped())
    print("pop all:", end="")
    pop_all(q)
