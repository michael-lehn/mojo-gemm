# A struct that reports when it is created, copied and destroyed.


struct Tracer(Copyable):
    var name: String

    def __init__(out self, name: String):
        self.name = name
        print("  init  ", self.name)

    def __init__(out self, *, copy: Self):
        self.name = copy.name + "'"
        print("  copy  ", copy.name, "->", self.name)

    def __deinit__(deinit self):
        print("  deinit", self.name)


def show(t: Tracer):
    print("  show  ", t.name)


def main():
    print('var a = Tracer("a")')
    var a = Tracer("a")
    print('var b = Tracer("b")')
    var b = Tracer("b")
    print("show(a)")
    show(a)
    print("var c = b.copy()")
    var c = b.copy()
    print("show(c)")
    show(c)
    print("var d = b^")
    var d = b^
    print("show(d)")
    show(d)
    print("end of main")
