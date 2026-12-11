#
# MATH5453M FEM Exercise 3 Part II, steps 3-4: theta-method CG-FEM for the buoyancy-fingering system
#
#   g_t = ( e g / sqrt(e+g) )_zz                                        (1a)
#   e_t = ( e e_z / sqrt(e+g) )_z - e g / sqrt(e+g) + eps (1-e) sqrt(e+g)   (1b)
#
# Weak forms (2a),(2b); theta-scheme (4a),(4b). theta = 1: backward Euler, theta = 1/2: Crank-Nicolson.
# Unknowns g^{n+1}, e^{n+1} are solved for together (coupled, nonlinear) -> Newton on the mixed space.
# Same structure as Poissons_eq_v2.py: mesh -> function space -> functions -> weak form -> solve -> output.
# Theta=1
# t=  95000.0  Newton its/step=1.95  g in [0.01143,0.12279]  e in [0.02324,0.43773]  wall=772s
# t=  97500.0  Newton its/step=1.95  g in [0.01143,0.12279]  e in [0.02324,0.43774]  wall=797s
# t= 100000.0  Newton its/step=1.96  g in [0.01143,0.12279]  e in [0.02324,0.43775]  wall=820s
# done: 40000 steps, wall time 820.4s saved figures and buoyancy_theta1_nz4000_dt2.5.npz
# theta=0.5
# t=  92500.0  Newton its/step=1.95  g in [0.01139,0.12277]  e in [0.02324,0.44076]  wall=686s
# t=  95000.0  Newton its/step=1.95  g in [0.01139,0.12277]  e in [0.02324,0.44076]  wall=704s
# t=  97500.0  Newton its/step=1.95  g in [0.01139,0.12277]  e in [0.02324,0.44077]  wall=722s
# t= 100000.0  Newton its/step=1.95  g in [0.01139,0.12277]  e in [0.02324,0.44077]  wall=741s
# done: 40000 steps, wall time 741.0s saved figures and buoyancy_theta0.5_nz4000_dt2.5.npz

from firedrake import *
import numpy as np
import time as timer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================================================================ 1. Parameters, eq. (1c)-(1f)
H = 2000.0
Tend = 100000.0
r = 50.0
eps = 1.0/r
m = 10
a = 0.001
g0 = 0.0218
gp = a*g0                                    # g'
ep = gp                                      # e' = g'
e0 = 0.5*(1 - g0*(1 + r) + np.sqrt((1 - g0*(1 + r))**2 + 4*g0))   # (1f)

nz = 4000                                    # number of elements, h = H/nz (try 1000, 2000, 4000)
degree = 1                                   # CG degree (p-refinement, step 5)
theta = 0.5                                  # 1: backward Euler, 0.5: Crank-Nicolson (step 4)
dt_wanted = 2.5                              # time step; adjusted below so that an output time is hit exactly
n_out = 400                                  # number of stored output times
qdeg = 4                                     # quadrature degree for the nonlinear terms

# ================================================================ 2. Time grid (fixed dt)
dt_out = Tend/n_out
n_per_out = int(np.ceil(dt_out/dt_wanted))
dt = dt_out/n_per_out
print(f'H={H}, nz={nz}, h={H/nz}, CG{degree}, theta={theta}, dt={dt}, steps={n_out*n_per_out}')

# ================================================================ 3. Mesh and function spaces
mesh = IntervalMesh(nz, H)                   # boundary ids: 1 -> z=0, 2 -> z=H
V = FunctionSpace(mesh, 'CG', degree)        # space for g and for e
W = V*V                                      # mixed space (g, e): both unknowns solved together
z, = SpatialCoordinate(mesh)

# ================================================================ 4. Functions
u_old = Function(W, name='u_old')            # (g^n, e^n)
u_new = Function(W, name='u_new')            # (g^{n+1}, e^{n+1})  = the unknowns
w, v = TestFunctions(W)                      # w = w_g, v = v_e  (test functions of (2a),(2b))

g_o, e_o = split(u_old)                      # g^n, e^n      (UFL symbols)
g_n, e_n = split(u_new)                      # g^{n+1}, e^{n+1}

# ---- initial condition (1c); g = g0 at both ends is imposed by the Dirichlet BC (1d)
k = 2*pi*m/H
u_old.sub(0).interpolate(g0 - k*gp*cos(k*z))
u_old.sub(1).interpolate(e0 - k*ep*cos(k*z))

bcs = [DirichletBC(W.sub(0), Constant(g0), 1),     # g(0,t) = g0 ; test function w = 0 there
       DirichletBC(W.sub(0), Constant(g0), 2)]     # g(H,t) = g0 ; test function w = 0 there
# e_z = 0 at z=0,H is the natural (homogeneous Neumann) condition: nothing to impose.
for bc in bcs:
    bc.apply(u_old)                          # make initial data consistent with (1d)
u_new.assign(u_old)

# ================================================================ 5. Weak forms
dxq = dx(degree=qdeg)
dtc = Constant(dt)
th = Constant(theta)

# helper expressions at old (n) and new (n+1) time
S_o = sqrt(e_o + g_o)                        # sqrt(e^n + g^n)
S_n = sqrt(e_n + g_n)                        # sqrt(e^{n+1} + g^{n+1})
Fg_o = e_o*g_o/S_o                           # flux of the g-equation at n    : e^n g^n / sqrt(e^n+g^n)
Fg_n = e_n*g_n/S_n                           # flux of the g-equation at n+1
De_o = e_o/S_o                               # e-diffusivity at n   (flux e e_z / sqrt(e+g) = De * e_z)
De_n = e_n/S_n

# (4a):  w (g^{n+1}-g^n)/dt + (1-theta) w_z (Fg^n)_z + theta w_z (Fg^{n+1})_z = 0
F_g = (w*(g_n - g_o)/dtc
       + (1 - th)*inner(grad(w), grad(Fg_o))
       + th*inner(grad(w), grad(Fg_n)))*dxq

# (4b):  v (e^{n+1}-e^n)/dt
#        + (1-theta) [ v_z e^n e^n_z/S^n + v e^n g^n/S^n + eps v (e^n-1) S^n ]
#        +    theta  [ v_z e^{n+1} e^{n+1}_z/S^{n+1} + v e^{n+1} g^{n+1}/S^{n+1} + eps v (e^{n+1}-1) S^{n+1} ] = 0
F_e = (v*(e_n - e_o)/dtc
       + (1 - th)*(inner(grad(v), De_o*grad(e_o)) + v*e_o*g_o/S_o + eps*v*(e_o - 1)*S_o)
       + th*(inner(grad(v), De_n*grad(e_n)) + v*e_n*g_n/S_n + eps*v*(e_n - 1)*S_n))*dxq

F = F_g + F_e                                # F(u_new; u_old, test functions) = 0

# ================================================================ 6. Solver (step 4: explore solver methods)
solver_params = {
    'snes_type': 'newtonls',
    'snes_rtol': 1e-9,
    'snes_atol': 1e-12,
    'snes_max_it': 20,
    'ksp_type': 'preonly',                   # direct solve: 1D tridiagonal-like system, cost ~ O(N)
    'pc_type': 'lu',                         # serial LU
}
# Alternatives to try (iterative):
# solver_params.update({'ksp_type': 'gmres', 'pc_type': 'ilu', 'ksp_rtol': 1e-10})
# solver_params.update({'ksp_type': 'gmres', 'pc_type': 'bjacobi', 'sub_pc_type': 'ilu'})

problem = NonlinearVariationalProblem(F, u_new, bcs=bcs)
solver = NonlinearVariationalSolver(problem, solver_parameters=solver_params)

# ================================================================ 7. Output arrays
g_new_fn, e_new_fn = u_new.subfunctions
xs = Function(V).interpolate(z).dat.data_ro.copy()
order = np.argsort(xs)
xs = xs[order]
out_times = np.linspace(0.0, Tend, n_out + 1)
G = np.empty((n_out + 1, len(xs)))
E = np.empty_like(G)
G[0] = g_new_fn.dat.data_ro[order]
E[0] = e_new_fn.dat.data_ro[order]

# ================================================================ 8. Time loop
t = 0.0
newton_its = 0
t0 = timer.time()
for i in range(1, n_out + 1):
    for j in range(n_per_out):
        u_new.assign(u_old)                  # initial guess for Newton: previous time level
        solver.solve()                       # solve (4a),(4b) for (g^{n+1}, e^{n+1})
        newton_its += solver.snes.getIterationNumber()
        u_old.assign(u_new)                  # n+1 becomes the new n
        t += dt
    G[i] = g_new_fn.dat.data_ro[order]
    E[i] = e_new_fn.dat.data_ro[order]
    if not (np.isfinite(G[i]).all() and np.isfinite(E[i]).all()):
        raise RuntimeError(f'Blow-up at t={t:.1f}')
    if i % 10 == 0:
        print(f't={t:9.1f}  Newton its/step={newton_its/(i*n_per_out):.2f}  '
              f'g in [{G[i].min():.5f},{G[i].max():.5f}]  e in [{E[i].min():.5f},{E[i].max():.5f}]  '
              f'wall={timer.time()-t0:.0f}s', flush=True)

print(f'done: {n_out*n_per_out} steps, wall time {timer.time()-t0:.1f}s')
tag = f'theta{theta}_nz{nz}_dt{dt}'
np.savez(f'buoyancy_{tag}.npz', z=xs, t=out_times, g=G, e=E)

# ================================================================ 9. Figures
sel = np.linspace(0, n_out, 6, dtype=int)
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for i in sel:
    ax[0].plot(xs, G[i], label=f't={out_times[i]:.0f}')
    ax[1].plot(xs, E[i], label=f't={out_times[i]:.0f}')
ax[0].set_ylabel('g(z,t)'); ax[1].set_ylabel('e(z,t)'); ax[1].set_xlabel('z')
ax[0].legend(ncol=3); fig.tight_layout(); fig.savefig(f'buoyancy_{tag}_profiles.png', dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for A, F_, nm in zip(ax, (G, E), ('g', 'e')):
    im = A.pcolormesh(xs[::4], out_times, F_[:, ::4], shading='auto')
    A.set_xlabel('z'); A.set_title(nm); fig.colorbar(im, ax=A)
ax[0].set_ylabel('t'); fig.tight_layout(); fig.savefig(f'buoyancy_{tag}_spacetime.png', dpi=150)
print('saved figures and', f'buoyancy_{tag}.npz')
