# Overloads in one module: the arguments decide.


def show(x: Int):
    print("an Int:", x)


def show(x: Float64):
    print("a Float64:", x)


def show(s: String):
    print("a String:", s)


def main():
    show(42)
    show(4.2)
    show("forty-two")
