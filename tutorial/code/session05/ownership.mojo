# Who copies, who moves?  A Tracer with a move constructor.


struct Tracer(ImplicitlyCopyable, Movable):
    var name: String

    def __init__(out self, name: String):
        self.name = name
        print("  init  ", self.name)

    def __init__(out self, *, copy: Self):
        self.name = copy.name + "'"
        print("  copy  ", copy.name, "->", self.name)

    def __init__(out self, *, deinit move: Self):
        self.name = move.name
        print("  move  ", self.name)

    def __deinit__(deinit self):
        print("  deinit", self.name)


def consume(var t: Tracer):
    print("  consume", t.name)


def make() -> Tracer:
    var t = Tracer("t")
    return t


def main():
    print("consume(a^)")
    var a = Tracer("a")
    consume(a^)
    print("consume(b), b is used later")
    var b = Tracer("b")
    consume(b)
    print("  b is still", b.name)
    print("consume(c), last use of c")
    var c = Tracer("c")
    consume(c)
    print("var e = d^")
    var d = Tracer("d")
    var e = d^
    print('d = Tracer("d2")')
    d = Tracer("d2")
    print("  d is", d.name, "and e is", e.name)
    print("var f = make()")
    var f = make()
    print("  f is", f.name)
    print("end of main")
