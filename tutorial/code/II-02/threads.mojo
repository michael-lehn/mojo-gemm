# Threads for Part II: a thin layer over POSIX threads (pthreads), as in
# ulmBLAS, without exceptions.
from std.ffi import external_call
from std.memory import OwnedPointer
from std.os import abort


# The work of a thread, like a function object in C++.
trait Runnable:
    def run(mut self):
        ...


# The entry point for pthread_create: run() of the job at address arg.
def _start[T: Runnable](arg: Int) abi("C") -> Int:
    var job = Pointer[T, MutUntrackedOrigin](unsafe_from_address=arg)
    job[].run()
    return 0


# A thread that runs job.run().  The job lives on the heap, at an address
# that does not change while the thread runs; the Thread itself may move.
# join() waits for the end of the thread, at the latest the destructor
# does.
struct Thread[T: Runnable & Movable & Deinitable](Movable):
    var _job: OwnedPointer[Self.T]
    var _tid: Int  # pthread_t, 0 once joined

    def __init__(out self, var job: Self.T):
        self._job = OwnedPointer(job^)
        self._tid = 0
        var rc = external_call["pthread_create", Int32](
            Int(Pointer(to=self._tid)),
            0,
            _start[Self.T],
            Int(Pointer(to=self._job[])),
        )
        if rc != 0:
            abort("pthread_create failed")

    def join(mut self):
        if self._tid != 0:
            _ = external_call["pthread_join", Int32](self._tid, 0)
            self._tid = 0

    # the job, to read its results after join()
    def job(ref self) -> ref[self._job[]] Self.T:
        return self._job[]

    def __deinit__(deinit self):
        if self._tid != 0:
            _ = external_call["pthread_join", Int32](self._tid, 0)
