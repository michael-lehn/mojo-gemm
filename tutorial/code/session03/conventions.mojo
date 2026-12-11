# The three argument conventions: imm (default), mut and var.


# imm: an immutable reference to the caller's value (no copy)
def first(imm x: List[Float64]) -> Float64:
    return x[0]


# mut: a mutable reference, changes are visible to the caller
def set_first(mut x: List[Float64], value: Float64):
    x[0] = value


# var: the function owns its own value; it may change and return it
def with_minus_one(var x: List[Float64]) -> List[Float64]:
    x.append(-1.0)
    return x^


def main():
    var a: List[Float64] = [1.0, 2.0, 3.0]
    print("first(a) =", first(a))

    set_first(a, 42.0)
    print("a =", a)

    var b = with_minus_one(a.copy())  # pass a copy, a stays valid
    print("a =", a, " b =", b)

    var c = with_minus_one(a^)  # transfer a, a is no longer valid
    print("c =", c)

    for ref v in c:  # v is a mutable reference to the elements
        v *= 10
    print("c =", c)
