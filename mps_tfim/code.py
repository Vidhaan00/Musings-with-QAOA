import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh, expm
import matplotlib.pyplot as plt
import math

sigma_x  = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_z  = np.array([[1, 0], [0, -1]], dtype=complex)
identity = np.identity(2, dtype=complex)


# ════════════════════════════════════════════════════════════════════════════
#  ED
# ════════════════════════════════════════════════════════════════════════════

def kron_product(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def build_hamiltonian_ed(n, J=1.0, h=1.0):
    H = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n - 1):
        ops = [identity] * n
        ops[i], ops[i+1] = sigma_z, sigma_z
        H += -J * kron_product(ops)
    for i in range(n):
        ops    = [identity] * n
        ops[i] = sigma_x
        H += -h * kron_product(ops)
    return H


def exact_diagonalization(n, J=1.0, h=1.0):
    H = build_hamiltonian_ed(n, J, h)
    evals, evecs = eigh(H)
    return evecs[:, 0], float(evals[0])


def partial_trace_ed(state, n, L):
    rho = state.reshape(2**L, 2**(n - L))
    return np.einsum('ij,kj->ik', rho, rho.conj())


def vn_entropy(rho):
    vals = np.linalg.eigvalsh(rho)
    vals = vals[vals > 1e-15]
    return float(-np.sum(vals * np.log2(vals)))


# ════════════════════════════════════════════════════════════════════════════
#  MPS
# ════════════════════════════════════════════════════════════════════════════

def mps_plus_state(n):
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    return [plus.reshape(1, 2, 1).copy() for _ in range(n)]


def apply_single_site(mps, i, gate):
    mps[i] = np.einsum('ij,ajb->aib', gate, mps[i])
    return mps


def apply_two_site_gate(mps, i, gate, chi_max, svd_min=1e-10):
    A = mps[i]
    B = mps[i+1]
    chi_L = A.shape[0]
    d     = A.shape[1]
    chi_R = B.shape[2]

    theta     = np.einsum('asm,mtb->astb', A, B)
    theta     = np.einsum('ijst,astb->aijb', gate, theta)
    theta_mat = theta.reshape(chi_L * d, d * chi_R)

    # FIX: numpy SVD is more robust than scipy for ill-conditioned matrices
    try:
        U, S, Vh = np.linalg.svd(theta_mat, full_matrices=False)
    except np.linalg.LinAlgError:
        theta_mat += 1e-14 * np.random.randn(*theta_mat.shape)
        U, S, Vh  = np.linalg.svd(theta_mat, full_matrices=False)

    chi_new = min(chi_max, int(np.sum(S > svd_min)))
    chi_new = max(chi_new, 1)

    mps[i]   = U[:, :chi_new].reshape(chi_L, d, chi_new)
    mps[i+1] = (np.diag(S[:chi_new]) @ Vh[:chi_new]).reshape(chi_new, d, chi_R)
    return mps


# ════════════════════════════════════════════════════════════════════════════
#  Gates
# ════════════════════════════════════════════════════════════════════════════

def make_zz_gate(gamma, J=1.0):
    c = np.cos(gamma * J)
    s = np.sin(gamma * J)
    gate = np.zeros((2, 2, 2, 2), dtype=complex)
    gate[0, 0, 0, 0] = c + 1j*s
    gate[0, 1, 0, 1] = c - 1j*s
    gate[1, 0, 1, 0] = c - 1j*s
    gate[1, 1, 1, 1] = c + 1j*s
    return gate


def make_x_gate(beta, h=1.0):
    c = np.cos(beta * h)
    s = np.sin(beta * h)
    return np.array([[c, 1j*s], [1j*s, c]], dtype=complex)


# ════════════════════════════════════════════════════════════════════════════
#  QAOA layers
# ════════════════════════════════════════════════════════════════════════════

def apply_cost_layer(mps, gamma, J, chi_max):
    gate = make_zz_gate(gamma, J)
    for i in range(len(mps) - 1):
        mps = apply_two_site_gate(mps, i, gate, chi_max)
    return mps


def apply_mixer_layer(mps, beta, h):
    gate = make_x_gate(beta, h)
    for i in range(len(mps)):
        mps = apply_single_site(mps, i, gate)
    return mps


def prepare_qaoa_mps(n, p, gamma, beta, J, h, chi_max):
    mps = mps_plus_state(n)
    for l in range(p):
        mps = apply_cost_layer(mps,  gamma[l], J, chi_max)
        mps = apply_mixer_layer(mps, beta[l],  h)
    return mps


# ════════════════════════════════════════════════════════════════════════════
#  Expectation values  —  norm computed once and shared
# ════════════════════════════════════════════════════════════════════════════

def _contract_site(env, A):
    tmp = np.einsum('ab,asc->bsc', env, A)
    return np.einsum('bsc,bsd->cd', tmp, A.conj())


def _contract_site_op(env, A, op):
    OA  = np.einsum('ts,asc->atc', op, A)
    tmp = np.einsum('ab,atc->btc', env, OA)
    return np.einsum('btc,btd->cd', tmp, A.conj())


def mps_norm(mps):
    env = np.array([[1.0+0j]])
    for A in mps:
        env = _contract_site(env, A)
    return float(np.real(env[0, 0]))


def _expval_unnorm(mps, ops_at):
    """
    <psi|O_i1 O_i2 ...|psi> without normalisation.
    ops_at: dict {site_index: operator_matrix}
    """
    env = np.array([[1.0+0j]])
    for k, A in enumerate(mps):
        if k in ops_at:
            env = _contract_site_op(env, A, ops_at[k])
        else:
            env = _contract_site(env, A)
    return float(np.real(env[0, 0]))


def mps_energy(mps, n, J=1.0, h=1.0):
    """
    FIX: compute norm once, reuse for all terms.
    Previously norm was recomputed inside every expval call → O(n^2) cost.
    Now O(n) cost.
    """
    norm = mps_norm(mps)
    E_C  = sum(-J * _expval_unnorm(mps, {i: sigma_z, i+1: sigma_z}) / norm
               for i in range(n - 1))
    E_M  = sum(-h * _expval_unnorm(mps, {i: sigma_x}) / norm
               for i in range(n))
    return E_C + E_M


# ════════════════════════════════════════════════════════════════════════════
#  Entanglement entropy
# ════════════════════════════════════════════════════════════════════════════

def mps_to_state_vector(mps):
    state = mps[0].reshape(mps[0].shape[1], mps[0].shape[2])
    for i in range(1, len(mps)):
        d_left, chi = state.shape
        chi_m, d_i, chi_r = mps[i].shape
        state = np.einsum('ac,cdb->adb', state, mps[i])
        state = state.reshape(d_left * d_i, chi_r)
    return state.reshape(-1)


def mps_entropy_exact(mps, bond):
    """Via state vector partial trace. Exact for n ≲ 20."""
    n     = len(mps)
    state = mps_to_state_vector(mps)
    state = state / np.sqrt(np.sum(np.abs(state)**2))
    L     = bond + 1
    rho   = state.reshape(2**L, 2**(n - L))
    rho   = np.einsum('ij,kj->ik', rho, rho.conj())
    vals  = np.linalg.eigvalsh(rho)
    vals  = vals[vals > 1e-15]
    return float(-np.sum(vals * np.log2(vals)))


def mps_entropy_svd(mps, bond):
    """Via left-right block SVD. For n > 20."""
    n = len(mps)

    left = mps[0].reshape(mps[0].shape[1], mps[0].shape[2])
    for i in range(1, bond + 1):
        d_left, chi_mid = left.shape
        chi_m, d_i, chi_r = mps[i].shape
        left = np.einsum('ac,cdb->adb', left, mps[i])
        left = left.reshape(d_left * d_i, chi_r)

    right = mps[n-1].reshape(mps[n-1].shape[0], mps[n-1].shape[1])
    for i in range(n-2, bond, -1):
        chi_l, d_i, chi_r = mps[i].shape
        chi_right, d_right = right.shape
        right = np.einsum('abc,cd->abd', mps[i], right)
        right = right.reshape(chi_l, d_i * d_right)

    theta = left @ right
    theta = theta / np.sqrt(np.sum(np.abs(theta)**2))
    _, S, _ = np.linalg.svd(theta, full_matrices=False)
    S = S[S > 1e-15]
    return float(-np.sum(S**2 * np.log2(S**2)))


def mps_entropy_profile(mps, n):
    if n <= 20:
        return [mps_entropy_exact(mps, bond) for bond in range(n - 1)]
    else:
        return [mps_entropy_svd(mps, bond)   for bond in range(n - 1)]


# ════════════════════════════════════════════════════════════════════════════
#  Sanity checks
# ════════════════════════════════════════════════════════════════════════════

def sanity_checks(n, J, h, chi_max):
    print("\n── Sanity checks ───────────────────────────────────────────────")

    mps = mps_plus_state(n)
    E   = mps_energy(mps, n, J, h)
    ok1 = abs(E - (-h * n)) < 1e-6
    print(f"  |+>^n energy      : {E:.6f}  expected {-h*n:.6f}  "
          f"{'OK' if ok1 else 'FAIL'}")

    mps2 = mps_plus_state(n)
    mps2 = apply_cost_layer(mps2, np.pi / 4, J, chi_max)
    S    = mps_entropy_exact(mps2, 0)
    ok2  = 0 < S <= 1.0 + 1e-6
    print(f"  Entropy after ZZ  : {S:.6f}  expected in (0,1]  "
          f"{'OK' if ok2 else 'FAIL'}")

    g_t, b_t = 0.3, 0.2
    mps3  = mps_plus_state(n)
    mps3  = apply_cost_layer(mps3,  g_t, J, chi_max)
    mps3  = apply_mixer_layer(mps3, b_t, h)
    E_mps = mps_energy(mps3, n, J, h)

    H_C = np.zeros((2**n, 2**n), dtype=complex)
    H_M = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n - 1):
        ops = [identity] * n; ops[i], ops[i+1] = sigma_z, sigma_z
        H_C += -J * kron_product(ops)
    for i in range(n):
        ops = [identity] * n; ops[i] = sigma_x
        H_M += -h * kron_product(ops)
    state = np.ones(2**n, dtype=complex) / np.sqrt(2**n)
    state = expm(-1j * g_t * H_C) @ state
    state = expm(-1j * b_t * H_M) @ state
    E_ed  = float(np.real(state.conj() @ (H_C + H_M) @ state))
    ok3   = abs(E_mps - E_ed) < 1e-4
    print(f"  Energy cross-check: MPS={E_mps:.6f}  ED={E_ed:.6f}  "
          f"{'OK' if ok3 else 'FAIL'}")

    S_mps = mps_entropy_exact(mps3, 0)
    rho   = partial_trace_ed(state, n, 1)
    S_ed  = vn_entropy(rho)
    ok4   = abs(S_mps - S_ed) < 1e-4
    print(f"  Entropy cross-check: MPS={S_mps:.6f}  ED={S_ed:.6f}  "
          f"{'OK' if ok4 else 'FAIL'}")

    print("────────────────────────────────────────────────────────────────")
    if not (ok1 and ok2 and ok3 and ok4):
        raise RuntimeError("Sanity checks failed.")


# ════════════════════════════════════════════════════════════════════════════
#  Optimization
# ════════════════════════════════════════════════════════════════════════════

def optimize_qaoa_mps(n, p, J=1.0, h=1.0, chi_max=32, seed=0,
                      n_restarts=5):
    np.random.seed(seed)

    k      = np.arange(1, p + 1) / p
    p_ramp = np.concatenate([k * 0.5, (1 - k) * 0.5])
    bounds = [(-np.pi, np.pi)] * p + [(-np.pi / 2, np.pi / 2)] * p

    call_count = {"n": 0}

    def cost(params):
        mps = prepare_qaoa_mps(n, p, params[:p], params[p:],
                               J, h, chi_max)
        E   = mps_energy(mps, n, J, h)
        call_count["n"] += 1
        if call_count["n"] % 50 == 0:
            print(f"    call {call_count['n']:5d}   E = {E:.8f}")
        return E

    print(f"\n=== MPS-QAOA  n={n}  p={p}  chi={chi_max} ===")
    best_E, best_x = np.inf, p_ramp.copy()

    for restart in range(n_restarts):
        p0 = (p_ramp + 0.1 * np.random.randn(2 * p)
              if restart > 0 else p_ramp)

        r = minimize(cost, p0, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 3000,   # FIX: was 1000
                              "ftol": 1e-10,
                              "gtol": 1e-8})
        print(f"  restart {restart+1}/{n_restarts}  "
              f"E={r.fun:.8f}  converged={r.success}")

        if r.fun < best_E:
            best_E, best_x = r.fun, r.x.copy()

    final_mps = prepare_qaoa_mps(n, p, best_x[:p], best_x[p:],
                                 J, h, chi_max)
    ent = mps_entropy_profile(final_mps, n)

    print(f"\n  Best E : {best_E:.8f}")
    return best_E, ent


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    J, h = 1.0, 1.0
    seed = 0
    chi  = 32
    p    = 50        # p=20 is sufficient — p=100 is very slow
    tol  = 1e-3

    sizes = [5,7,10,15]   # ED feasible up to ~16

    sanity_checks(n=5, J=J, h=h, chi_max=chi)

    ed_results   = {}
    qaoa_results = {}

    for n in sizes:
        if n <= 16:
            print(f"\nED  n={n} ...")
            gs, E_ed = exact_diagonalization(n, J, h)
            ent_ed   = [vn_entropy(partial_trace_ed(gs, n, L))
                        for L in range(1, n)]
            ed_results[n] = (E_ed, ent_ed)
            print(f"  E_ED = {E_ed:.6f}")

    for n in sizes:
        E_qaoa, ent_qaoa = optimize_qaoa_mps(n, p, J, h, chi, seed)
        qaoa_results[n]  = (E_qaoa, ent_qaoa)

    print(f"\n{'n':>6}  {'E_ED':>12}  {'E_QAOA':>12}  {'η':>8}")
    for n in sizes:
        E_qaoa, _ = qaoa_results[n]
        if n in ed_results:
            E_ed, _ = ed_results[n]
            print(f"{n:>6}  {E_ed:>12.6f}  {E_qaoa:>12.6f}  "
                  f"{E_qaoa/E_ed:>8.6f}")
        else:
            print(f"{n:>6}  {'N/A':>12}  {E_qaoa:>12.6f}  {'N/A':>8}")

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(sizes)))
    fig, axes = plt.subplots(1, 1, figsize=(14, 5))

    # ax = axes[0]
    ax=axes
    for n, color in zip(sizes, colors):
        L_vals = np.arange(1, n)
        if n in ed_results:
            _, ent_ed = ed_results[n]
            ax.plot(np.log2(L_vals), ent_ed, 'o-',
                    color=color, linewidth=2, label=f'ED  n={n}')
        E_qaoa, ent_qaoa = qaoa_results[n]
        ax.plot(np.log2(L_vals), ent_qaoa, 's--',
                color=color, alpha=0.7,
                label=f'MPS-QAOA  n={n}  p={p}')

    L_ref = np.linspace(1.01, max(sizes) - 0.5, 300)
    # ax.plot(np.log2(L_ref), (0.5/3) * np.log2(L_ref), 'k:',
    #         linewidth=1.5,
    #         label=r'CFT: $\frac{c}{3}\log_2 L,\ c=\frac{1}{2}$')
    ax.set_xlabel(r'$\log_2 L$', fontsize=13)
    ax.set_ylabel(r'$S(L)$',     fontsize=13)
    ax.set_title(f'Entanglement entropy  (p={p}, χ={chi})', fontsize=12)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # ax = axes[1]
    # eta_sizes = [n for n in sizes if n in ed_results]
    # eta_vals  = [qaoa_results[n][0] / ed_results[n][0] for n in eta_sizes]
    # ax.plot(eta_sizes, eta_vals, 'o-', color='seagreen',
    #         markersize=8, linewidth=1.5)
    # ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.2)
    # ax.set_xlabel('System size  $n$', fontsize=13)
    # ax.set_ylabel(r'$\eta = E_\mathrm{QAOA}/E_\mathrm{ED}$', fontsize=13)
    # ax.set_title(f'Energy ratio η  (p={p}, χ={chi})', fontsize=12)
    # ax.set_xticks(eta_sizes)
    # ax.grid(True, alpha=0.3)

    # plt.suptitle(
    #     f'TFIM: ED vs MPS-QAOA  (J={J}, h={h}, p={p}, χ={chi})',
    #     fontsize=13)
    plt.tight_layout()
    plt.savefig('tfim_mps_qaoa.png', dpi=600)
