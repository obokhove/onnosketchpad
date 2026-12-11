#
# MATH5453M FEM Exercise 3 Part II, extension: RadauIIA(s) Runge-Kutta time stepping with Irksome (s=2: order 3, L-stable)
#
#   g_t = ( e g / sqrt(e+g) )_zz                                            (1a)
#   e_t = ( e e_z / sqrt(e+g) )_z - e g / sqrt(e+g) + eps (1-e) sqrt(e+g)   (1b)
#
# Weak forms (2a),(2b), written with the time derivative Dt(.) left to Irksome, which builds the s-stage fully implicit
# RK system (all stages and both unknowns coupled; Newton on the stage unknowns). RadauIIA(1) = backward Euler.
#
# Two optional parts, set by the switches in section 0:
#   run_main        : one long run, figures as in the Pruzina paper
#   run_convergence : h-refinement study on the mesh hierarchies given in `hierarchies`, Aitken rate s of eq. (5)
#
from firedrake import *
try:
    from irksome import Dt, MeshConstant, TimeStepper, RadauIIA      # recent Irksome
except ImportError:
    from Irksome import Dt, MeshConstant, TimeStepper, RadauIIA      # older name
import numpy as np
import time as timer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================================================================ 0. Switches and parameters
run_main = True
run_convergence = False                      # set True for the h-refinement study (takes long: several fine-mesh runs)

# ---- physical parameters, eq. (1c)-(1f)
H = 2000.0
r = 50.0
eps = 1.0/r
m = 10
a = 0.001
g0 = 0.0218
gp = a*g0                                    # g'
ep = gp                                      # e' = g'
e0 = 0.5*(1 - g0*(1 + r) + np.sqrt((1 - g0*(1 + r))**2 + 4*g0))   # (1f)

# ---- numerical parameters for the main run
nz_main = 4000                               # number of elements, h = H/nz
degree = 1                                   # CG degree
stages = 2                                   # RadauIIA(stages): order 2*stages-1 (2 -> order 3)
Tend = 100000.0
dt_wanted = 5.0                              # adjusted below so that an output time is hit exactly
n_out = 400                                  # number of stored output times
qdeg = 4                                     # quadrature degree for the nonlinear terms

# ---- convergence study (optional). Needs degree = 1 (nested meshes, vertex values compared on the coarse mesh)
hierarchies = [(1000, 2000, 4000),           # (coarse, medium, fine) numbers of elements; each fine = 2 x medium = 4 x coarse
               (2000, 4000, 8000)]
T_conv = 20000.0                             # compare at this time: before the finger-coarsening events (pointwise comparison
                                             # at T = 1e5 is not meaningful: which fingers merge is sensitive to small differences)
dt_conv_rule = 'fixed'                       # 'fixed': same dt on all meshes (isolates the spatial error; dt_conv should be small)
                                             # 'h'    : dt ~ h   (dt_conv on the coarsest mesh)
                                             # 'h2'   : dt ~ h^2 (dt_conv on the coarsest mesh)
                                             # with CG1 the spatial error is O(h^2), so dt = O(h^(2/3)) already suffices for order 3
dt_conv = 2.0

solver_params = {
    'snes_type': 'newtonls',
    'snes_rtol': 1e-9,
    'snes_atol': 1e-12,
    'snes_max_it': 20,
    'ksp_type': 'preonly',                   # direct solve: 1D system, cost ~ O(N)
    'pc_type': 'lu',                         # serial LU
}
# Alternatives to try (iterative):
# solver_params.update({'ksp_type': 'gmres', 'pc_type': 'ilu', 'ksp_rtol': 1e-10})
# solver_params.update({'ksp_type': 'gmres', 'pc_type': 'bjacobi', 'sub_pc_type': 'ilu'})


# ================================================================ 1. The solver: one run of the theta-scheme
def run_radau(nz, stages, dt_wanted, Tfinal, n_out, degree=1, verbose=True):
    """Solve (2a),(2b) with RadauIIA(stages) up to Tfinal on nz elements; returns z (sorted), output times, G[i,:], E[i,:], info."""

    # ---- time grid (fixed dt, an output time is hit exactly)
    dt_out = Tfinal/n_out
    n_per_out = int(np.ceil(dt_out/dt_wanted - 1e-12))
    dt_val = dt_out/n_per_out
    if verbose:
        print(f'H={H}, nz={nz}, h={H/nz}, CG{degree}, RadauIIA({stages}), dt={dt_val}, steps={n_out*n_per_out}', flush=True)

    # ---- mesh and function spaces
    mesh = IntervalMesh(nz, H)               # boundary ids: 1 -> z=0, 2 -> z=H
    V = FunctionSpace(mesh, 'CG', degree)    # space for g and for e
    W = V*V                                  # mixed space (g, e)
    z, = SpatialCoordinate(mesh)

    # ---- functions and Irksome time constants
    MC = MeshConstant(mesh)
    dt = MC.Constant(dt_val)                 # time step
    t = MC.Constant(0.0)                     # current time (we update it ourselves after each step)

    u = Function(W, name='u')                # (g, e) at the current time level; advanced in place by the stepper
    w, v = TestFunctions(W)                  # w = w_g, v = v_e  (test functions of (2a),(2b))
    g, e = split(u)                          # g, e (UFL symbols)

    # ---- initial condition (1c); g = g0 at both ends is imposed by the Dirichlet BC (1d)
    k = 2*pi*m/H
    u.sub(0).interpolate(g0 - k*gp*cos(k*z))
    u.sub(1).interpolate(e0 - k*ep*cos(k*z))

    bcs = [DirichletBC(W.sub(0), Constant(g0), 1),     # g(0,t) = g0 ; test function w = 0 there
           DirichletBC(W.sub(0), Constant(g0), 2)]     # g(H,t) = g0 ; test function w = 0 there
    # e_z = 0 at z=0,H is the natural (homogeneous Neumann) condition: nothing to impose.
    for bc in bcs:
        bc.apply(u)                          # make initial data consistent with (1d)

    # ---- weak form: (2a),(2b) with Dt(g), Dt(e) for the time derivatives
    dxq = dx(degree=qdeg)
    S = sqrt(e + g)                          # sqrt(e+g)
    Fg = e*g/S                               # flux of the g-equation : e g / sqrt(e+g)
    De = e/S                                 # e-diffusivity          : flux e e_z / sqrt(e+g) = De * e_z

    # (2a):  w g_t + w_z (e g / sqrt(e+g))_z = 0
    F_g = (w*Dt(g) + inner(grad(w), grad(Fg)))*dxq
    # (2b):  v e_t + v_z e e_z/sqrt(e+g) + v e g/sqrt(e+g) + eps v (e-1) sqrt(e+g) = 0
    F_e = (v*Dt(e) + inner(grad(v), De*grad(e)) + v*e*g/S + eps*v*(e - 1)*S)*dxq
    F = F_g + F_e

    # ---- time stepper: the Butcher tableau is RadauIIA(stages); stage system solved by Newton + direct LU
    butcher = RadauIIA(stages)
    stepper = TimeStepper(F, butcher, t, dt, u, bcs=bcs, solver_parameters=solver_params)

    # ---- output arrays
    g_fn, e_fn = u.subfunctions
    xs = Function(V).interpolate(z).dat.data_ro.copy()
    order = np.argsort(xs)
    xs = xs[order]
    out_times = np.linspace(0.0, Tfinal, n_out + 1)
    G = np.empty((n_out + 1, len(xs)))
    E = np.empty_like(G)
    G[0] = g_fn.dat.data_ro[order]
    E[0] = e_fn.dat.data_ro[order]

    # ---- time loop
    t0 = timer.time()
    for i in range(1, n_out + 1):
        for j in range(n_per_out):
            stepper.advance()                # u <- u at t+dt
            t.assign(float(t) + float(dt))
        G[i] = g_fn.dat.data_ro[order]
        E[i] = e_fn.dat.data_ro[order]
        if not (np.isfinite(G[i]).all() and np.isfinite(E[i]).all()):
            raise RuntimeError(f'Blow-up at t={float(t):.1f}')
        if verbose and i % 10 == 0:
            print(f't={float(t):9.1f}  g in [{G[i].min():.5f},{G[i].max():.5f}]  e in [{E[i].min():.5f},{E[i].max():.5f}]  '
                  f'wall={timer.time()-t0:.0f}s', flush=True)
    wall = timer.time() - t0
    info = {'dt': dt_val, 'steps': n_out*n_per_out, 'wall': wall}
    if verbose:
        print(f'done: {info["steps"]} steps, wall time {wall:.1f}s', flush=True)
    return xs, out_times, G, E, info


# ================================================================ 2. Aitken convergence rate, eq. (5)
def norms(d, z):
    """L2 (trapezoid rule) and Linf norm of the nodal difference d on the grid z."""
    l2 = np.sqrt(np.sum(0.5*(d[1:]**2 + d[:-1]**2)*np.diff(z)))
    return l2, np.abs(d).max()

def aitken(phi_c, phi_m, phi_f):
    """phi_c, phi_m, phi_f: CG1 vertex values sorted by z on nested meshes with nz, 2nz, 4nz elements.
    All differences are taken on the coarse-mesh vertices. Returns the norms ||phi_m-phi_c||, ||phi_f-phi_m||
    and s = log2( ||phi_m-phi_c|| / ||phi_f-phi_m|| ), the observed order (positive = convergence)."""
    zc = np.linspace(0.0, H, len(phi_c))
    pm = phi_m[::2]
    pf = phi_f[::4]
    a = norms(pm - phi_c, zc)
    b = norms(pf - pm, zc)
    s = [np.log2(x/y) for x, y in zip(a, b)]
    return a, b, s


# ================================================================ 3. Main run (optional)
if run_main:
    xs, out_times, G, E, info = run_radau(nz_main, stages, dt_wanted, Tend, n_out, degree)
    tag = f'radau{stages}_nz{nz_main}_dt{info["dt"]}'
    np.savez(f'buoyancy_{tag}.npz', z=xs, t=out_times, g=G, e=E)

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


# ================================================================ 4. Convergence study (optional)
if run_convergence:
    assert degree == 1, 'the nested-vertex comparison below is for CG1'
    for hier in hierarchies:
        nz_c = hier[0]
        sols, walls, dts = [], [], []
        for nz in hier:
            if dt_conv_rule == 'fixed':
                dtk = dt_conv
            elif dt_conv_rule == 'h':
                dtk = dt_conv*nz_c/nz
            else:                            # 'h2'
                dtk = dt_conv*(nz_c/nz)**2
            xs_k, _, G_k, E_k, info = run_radau(nz, stages, dtk, T_conv, 20, degree, verbose=False)
            sols.append((G_k[-1], E_k[-1]))
            walls.append(info['wall']); dts.append(info['dt'])
            print(f'  nz={nz}: dt={info["dt"]:.4g}, steps={info["steps"]}, wall={info["wall"]:.0f}s', flush=True)

        print(f'\nAitken rates, RadauIIA({stages}), CG{degree}, T={T_conv}, hierarchy {hier}, dt rule "{dt_conv_rule}"')
        print('  field norm   ||m-c||      ||f-m||      s=log2(||m-c||/||f-m||)')
        res = {}
        for idx, name in enumerate(('g', 'e')):
            a_, b_, s_ = aitken(sols[0][idx], sols[1][idx], sols[2][idx])
            for jj, nrm in enumerate(('L2', 'Linf')):
                print(f'  {name:5s} {nrm:5s} {a_[jj]:11.4e}  {b_[jj]:11.4e}   {s_[jj]:6.2f}')
                res[f'{name}_{nrm}'] = s_[jj]
        print('  run times [s]:', [round(w_) for w_ in walls], '\n', flush=True)
        np.savez(f'conv_radau{stages}_{hier[0]}_{hier[1]}_{hier[2]}.npz', hier=hier, dts=dts, walls=walls,
                 g_c=sols[0][0], g_m=sols[1][0], g_f=sols[2][0], e_c=sols[0][1], e_m=sols[1][1], e_f=sols[2][1], **res)
