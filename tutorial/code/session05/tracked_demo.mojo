# With a tracked origin, x and y live as long as their views are used.

from tracked import view, axpy


def main():
    var x = List[Float64](length=4, fill=1.0)
    var y = List[Float64](length=4, fill=2.0)
    var v = view(y)
    axpy(2.0, view(x), v)
    print(v[0], v[3])
