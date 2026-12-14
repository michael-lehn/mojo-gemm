# Two views of the same vector, both converted to read-only views.

from tracked import view
from tracked_const import dot


def main():
    var x = List[Float64](length=8, fill=1.0)
    var v = view(x)
    print(dot(v.dim(4), v.block(4)))
