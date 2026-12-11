# A constructor that forgets a field.


struct DenseVector:
    var length: Int
    var data: List[Float64]

    def __init__(out self, length: Int):
        self.length = length


def main():
    var x = DenseVector(5)
    print(x.length)
