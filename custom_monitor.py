import time

from mpi4py import MPI
from petsc4py.PETSc import KSP
from petsc4py.typing import KSPMonitorFunction


class CustomMonitor(KSPMonitorFunction):
    def __init__(self):
        self.history = []
        self.start = None

    def __call__(self, ksp: KSP, iteration: int, rnorm: float):
        self.history.append(rnorm)
        if MPI.COMM_WORLD.rank == 0:
            if self.start is None:
                self.start = time.time()
                with open("log.txt", "a") as f:
                    f.write("-" * 20)
                    f.write("\n")
            if iteration % 100 == 0:
                print(time.time() - self.start, iteration, rnorm, end="\n")
                with open("log.txt", "a") as f:
                    f.write(f"[{time.time() - self.start}] Iteration {iteration}: {rnorm}\n")

