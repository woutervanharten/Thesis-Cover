import time

import numpy as np
import ufl
from basix.ufl import element
from dolfinx import fem
from dolfinx.fem import Function, locate_dofs_topological
from dolfinx.fem.bcs import dirichletbc
from dolfinx.fem.forms import form
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from mpi4py import MPI
from petsc4py import PETSc

from custom_monitor import CustomMonitor
from functions import save_sol
from mesh_generator import generate_mesh, Label


circle = False

def print_loc(string: str):
    if MPI.COMM_WORLD.rank == 0:
        print(string)
        with open("log.txt", "a") as f:
            f.write(string + "\n")


class ShiftedLaplacePC:
    def __init__(self, P):
        self.P = P
        self.ksp = None

    def setUp(self, pc):

        # Create inner KSP for approximate solves with P
        self.ksp = PETSc.KSP().create(self.P.getComm())
        self.ksp.setOperators(self.P)
        self.ksp.setType('preonly')  # We want only preconditioning application
        pc_inner = self.ksp.getPC()
        # pc_inner.setType("lu")
        pc_inner.setType('gamg')

        # Set AMG parameters via PETSc options
        opts = PETSc.Options()
        opts["mg_levels_ksp_max_it"] = 1
        opts["mg_levels_ksp_type"] = "richardson"
        opts["mg_levels_pc_type"] = "sor"

        self.ksp.setFromOptions()

        self.ksp.setUp()

    def apply(self, pc, x, y):
        # Apply one AMG iteration: approximately solve P y = x
        self.ksp.solve(x, y)


text = """Numerical Approaches to
Uncertainty Quantification
for PDEs on Parameterized Domains"""
# text="""test
#   test"""
# text="."
if MPI.COMM_WORLD.rank == 0:
    print(f"Start generating mesh")
# mesh, cell_tags, facet_tags = generate_mesh(text, circle=False, h=0.04)
mesh, cell_tags, facet_tags = generate_mesh(text, circle=False, h=2)

start_time = time.time()
if MPI.COMM_WORLD.rank == 0:
    print(f"total time = {time.time() - start_time} seconds")
if MPI.COMM_WORLD.rank == 0:
    print(f"finished generating mesh, setting up var. problem")

u_in_angle = np.pi / 5
# u_in_angle = 0
k_0 = 3
# k_0 = 1

degree = 1
el_V_continuous = element("Lagrange", mesh.topology.cell_name(), 1)
V = fem.functionspace(mesh, el_V_continuous)
el_Q_discont = element("DG", mesh.topology.cell_name(), 0)
Q = fem.functionspace(mesh,el_Q_discont)
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
n_out = Function(V)
n_in = Function(V)
n_out.interpolate(lambda x: x[0]*0+1)
n_in.interpolate(lambda x: x[0]*0+0.01)
zero_fn = Function(V)
zero_fn.interpolate(lambda x: x[0] * 0)
u_in = Function(V)
u_in.name = "u_in"

print_loc("Saving. meshtags....")
res = Function(Q)
res.x.array[:] = np.zeros_like(res.x) * np.nan
res.x.array[cell_tags.values == Label.IN_SCATTERER] = 1
res.name = "meshtags"
save_sol(res, "meshtags.xdmf", mesh_tags=cell_tags)
print_loc("done")

kx = k_0 * np.cos(u_in_angle)
ky = k_0 * np.sin(u_in_angle)
k = [kx, ky]
u_in.interpolate(lambda x: np.exp(1j * (x[0] * kx + x[1] * ky)))

ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags)

if circle:

    def scatter_source(x: np.ndarray, k_0: float) -> np.ndarray:
        """
        Robin boundary conditions on the outer boundary for sound-soft scattering
        :param k_0: the frequency
        :param x: dof locations
        :return:
        """
        r = np.linalg.norm(x, axis=0)
        r[r < 0.001] = 0.0001
        return 1j * ((x[0] * kx + x[1] * ky) / r - k_0) * np.exp(1j * (x[0] * kx + x[1] * ky))
else:

    def scatter_source(x: np.ndarray, k_0: float) -> np.ndarray:
        bounding_box = [-220, -140, 70, 26]
        distance_1 = np.abs(x[0] - bounding_box[0])
        distance_2 = np.abs(x[1] - bounding_box[1])
        distance_3 = np.abs(x[0] - bounding_box[2])
        distance_4 = np.abs(x[1] - bounding_box[3])
        distance_total = np.vstack((distance_1, distance_2, distance_3, distance_4))

        distance_min_index = np.argmin(distance_total, axis=0)
        n_1 = np.array([-1, 0])
        n_2 = np.array([0, -1])
        n_3 = np.array([1, 0])
        n_4 = np.array([0, 1])

        normal = np.zeros(shape=(distance_total.shape[1], 2))
        normal[distance_min_index == 0, :] = n_1
        normal[distance_min_index == 1, :] = n_2
        normal[distance_min_index == 2, :] = n_3
        normal[distance_min_index == 3, :] = n_4
        x = x[:2, :]  # Drop z axis
        normal_dot_k = normal @ k

        return 1j * (normal_dot_k - k_0) * np.exp(1j * (x[0] * kx + x[1] * ky))


boundary_fn = Function(V)
boundary_fn.interpolate(lambda x: scatter_source(x, k_0))

a = (ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
     - k_0 ** 2 * n_in * ufl.inner(u, v) * dx(Label.IN_SCATTERER)
     - k_0 ** 2 * n_out * ufl.inner(u, v) * dx(Label.OUT_SCATTER)
     - 1j * k_0 * ufl.inner(u, v) * ds(Label.OUTER_BOUNDARY))

a_shifted = (ufl.inner(ufl.grad(u), ufl.grad(v)) * dx  # Complex shifted Laplace preconditioner [?]
             + k_0**2 * 1j * n_in * ufl.inner(u, v) * dx(Label.IN_SCATTERER)
             + k_0**2 * 1j * n_out * ufl.inner(u, v) * dx(Label.OUT_SCATTER)
             + 1j * k_0 * ufl.inner(u, v) * ds(Label.OUTER_BOUNDARY)
             )


L = ufl.inner(boundary_fn, v) * ds(Label.OUTER_BOUNDARY)

zero_fn = Function(V)
zero_fn.interpolate(lambda x: 0 * x[0])
one_fn = Function(V)
one_fn.interpolate(lambda x: 0 * x[0] + 1)
# At = ufl.inner(u, v) * dx
# bt = ufl.inner(zero_fn, v) * dx + ufl.inner(one_fn, v) * ds

facets = facet_tags.find(Label.INNER_BOUNDARY)
dofs = locate_dofs_topological(V, 1, facets)
bcs = [dirichletbc(zero_fn, dofs)]
# bcs = []

A = assemble_matrix(form(a), bcs=bcs)
A.assemble()
b = assemble_vector(form(L))

P = assemble_matrix(form(a_shifted), bcs=bcs)
P.assemble()

#
if MPI.COMM_WORLD.rank == 0:
    print("Setting up solver")
solver = PETSc.KSP().create(MPI.COMM_WORLD)

# Set operators
# solver.setOperators(A, P)
solver.setOperators(A)  # A is the real operator, P is the preconditioner matrix

solver.setType(PETSc.KSP.Type.FGMRES)
# solver.setTolerances(rtol=1e-5, max_it=5_000)
solver.setTolerances(rtol=1e-6, max_it=1)
solver.setGMRESRestart(50)

preconditioner = solver.getPC()
# preconditioner.setType(PETSc.PC.Type.PYTHON)
# preconditioner.setType(PETSc.PC.Type.GAMG)
# preconditioner.setType(PETSc.PC.Type.LU)
# preconditioner.setType(PETSc.PC.Type.ILU)
# preconditioner.setType(PETSc.PC.Type.NONE)  # Use no for preconditioner solves
preconditioner.setType(PETSc.PC.Type.JACOBI)  # Use diagonal PC;

# my_pc = ShiftedLaplacePC(P)
# preconditioner.setPythonContext(my_pc)

solver.setMonitor(CustomMonitor())

# Set initial solution
# x0 = A.getVecs()[0]
uh = Function(V)
# solver.cancelMonitor()
if MPI.COMM_WORLD.rank == 0:
    print("Solving...")
for i in range(20):
    solver.solve(b, uh.x.petsc_vec)
    solver.setInitialGuessNonzero(True)
    print("Iteration %d" % i)
    save_sol(uh, f"total_wave_{i}.xdmf", mesh_tags=cell_tags)

# Get value from owning process and update the ghosts
uh.x.scatter_forward()
uh.name = "total_wave"

# uh = Function(V)
# uh.x.array[:] = x0.array

# if MPI.COMM_WORLD.rank == 0:
# uh = problem.solve()
print_loc("Saving.")
save_sol(uh, "total_wave.xdmf", mesh_tags=cell_tags)
print_loc("Saving..")
save_sol(u_in, "incoming_wave.xdmf", mesh_tags=cell_tags)
print_loc("Saving...")
# u_scat = Function(V)
# u_scat.x.array[:] = uh.x.array - u_in.x.array
# save_sol(u_scat, "scattered_wave.xdmf", mesh_tags=cell_tags, V=V)
# print_loc("Saving....")
# save_sol(boundary_fn, "boundary_fn.xdmf", mesh_tags=cell_tags)
print_loc("Saving.....")
res = Function(Q)
res.x.array[:] = np.zeros_like(res.x) * np.nan
res.x.array[cell_tags.values == Label.IN_SCATTERER] = 1
res.name = "meshtags"
save_sol(res, "meshtags.xdmf", mesh_tags=cell_tags)
print_loc("done")

# a = ufl.inner(u, v) * dx
# L = ufl.inner(n_out, v) * dx(Label.OUT_SCATTER) + ufl.inner(n_in, v) * dx(Label.IN_SCATTERER)
# problem = LinearProblem(a, L, bcs=bcs)
# uh = problem.solve()
# save(uh, "cn65/ntest.xdmf")

# cat log.txt | grep 'ion [0-9]00:'
