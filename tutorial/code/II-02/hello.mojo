# Two threads, each with its own job.
from threads import Runnable, Thread


struct Hello(Movable, Runnable):
    var id: Int
    var address: Int  # where the job lives while it runs

    def __init__(out self, id: Int):
        self.id = id
        self.address = 0

    def run(mut self):
        self.address = Int(Pointer(to=self))
        print("hello from thread", self.id)


def main():
    var a = Thread(Hello(1))
    var b = Thread(Hello(2))
    a.join()
    b.join()
    var ja = a.job().address
    var jb = b.job().address
    print(
        "jobs where the threads ran them:",
        ja == Int(Pointer(to=a.job())),
        jb == Int(Pointer(to=b.job())),
    )
