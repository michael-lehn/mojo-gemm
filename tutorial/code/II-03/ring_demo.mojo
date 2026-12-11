# The ring of capacity 4 on one thread.
from ring import Ring


def main():
    var q = Ring(4)
    for v in range(1, 6):
        print("push", v, "->", q.try_push(UInt64(v)))
    for _ in range(5):
        var r = q.try_pop()
        print("pop ->", String(r.value()) if r else "empty")
