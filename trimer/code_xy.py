"""
Frustrated Trimer (XXZ on triangle) — QAOA vs ED
Warm-started from ground state of H_M (XY-ring mixer)
Sweep over J_z/J_x ratio, seeded runs, file saving
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm, eigh
import matplotlib.pyplot as plt
import math
import sys
import time

# ── Pauli matrices ───────────────────────────────────────────────────────────
sigma_x  = np.array([[0, 1],  [1, 0]],  dtype=complex)
sigma_y  = np.array([[0, -1j],[1j, 0]], dtype=complex)
sigma_z  = np.array([[1, 0],  [0, -1]], dtype=complex)
identity = np.identity(2, dtype=complex)

s_t = time.process_time()


# ════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ════════════════════════════════════════════════════════════════════════════

def kron_product(operators):
    result = operators[0]
    for op in operators[1:]:
        result = np.kron(result, op)
    return result

def rms(values):
    return math.sqrt(sum(x * x for x in values) / len(values))

def prob_states(state_vector, n_qubits):
    probs = np.abs(state_vector)**2
    for idx in np.argsort(probs)[::-1]:
        print(f"  {format(idx, f'0{n_qubits}b')} : {probs[idx]:.8f}")


# ════════════════════════════════════════════════════════════════════════════
#  HAMILTONIAN
# ════════════════════════════════════════════════════════════════════════════

def get_hamiltonians(n_qubits, J_x, J_y, J_z):
    dim = 2**n_qubits
    H_C = np.zeros((dim, dim), dtype=complex)
    H_M = np.zeros((dim, dim), dtype=complex)

    for i in range(n_qubits):
        j = (i + 1) % n_qubits

        ops_x = [identity] * n_qubits
        ops_y = [identity] * n_qubits
        ops_z = [identity] * n_qubits
        ops_x[i], ops_x[j] = sigma_x, sigma_x
        ops_y[i], ops_y[j] = sigma_y, sigma_y
        ops_z[i], ops_z[j] = sigma_z, sigma_z

        H_C += (J_x * kron_product(ops_x)
              + J_y * kron_product(ops_y)
              + J_z * kron_product(ops_z))

        # XY-ring mixer
        H_M += kron_product(ops_x) + kron_product(ops_y)

    return H_C, H_M


# ════════════════════════════════════════════════════════════════════════════
#  INITIAL STATE — ground state of H_M
#
#  Previous choice: one-magnon superposition (|001>+|010>+|100>)/√3
#  This is only the H_M ground state *within* the one-magnon sector.
#
#  New choice: true ground state of H_M across the full Hilbert space.
#  This means:
#    - At small J_z/J_x (XY limit): we start very close to the true
#      ground state, so even p=1 should give η ≈ 1
#    - At large J_z/J_x (Ising limit): H_C layers rotate us toward
#      the ZZ ground state from a better-entangled starting point
#    - η is now always positive and ≤ 1 everywhere
# ════════════════════════════════════════════════════════════════════════════

def mixer_ground_state(H_M):
    """
    Returns the ground state of H_M by exact diagonalization.
    This is the warm-start initial state for QAOA.
    Also prints the overlap with the one-magnon sector for diagnostics.
    """
    evals, evecs = np.linalg.eigh(H_M)
    gs = evecs[:, 0]

    # Diagnostic: how much weight is in the one-magnon sector?
    n_qubits = int(np.log2(len(gs)))
    one_magnon_indices = [2**i for i in range(n_qubits)]
    weight = sum(abs(gs[idx])**2 for idx in one_magnon_indices)
    print(f"  H_M ground state energy : {evals[0]:.6f}")
    print(f"  Weight in one-magnon sector: {weight:.4f}")

    return gs, evals[0]


# ════════════════════════════════════════════════════════════════════════════
#  QAOA
# ════════════════════════════════════════════════════════════════════════════

def prepare_qaoa_state(n_qubits, p, gamma, beta, H_C, H_M, init_state):
    state = init_state.copy()
    for layer in range(p):
        state = expm(-1j * gamma[layer] * H_C) @ state
        state = expm(-1j * beta[layer]  * H_M) @ state
    return state


def get_cost_function(n_qubits, p, H_C, H_M, init_state):
    def cost(params):
        gamma_p, beta_p = params[:p], params[p:]
        state = prepare_qaoa_state(n_qubits, p, gamma_p, beta_p,
                                   H_C, H_M, init_state)
        return np.real(state.conj() @ H_C @ state)
    return cost


def optimize_qaoa(n_qubits, p, H_C, H_M, init_state, seed):
    np.random.seed(seed)

    gamma_init = 0.1 * np.random.randn(p)
    beta_init  = 0.1 * np.random.randn(p)
    params0    = np.concatenate([gamma_init, beta_init])
    bounds     = [(-np.pi, np.pi)] * p + [(-np.pi / 2, np.pi / 2)] * p

    cost_func = get_cost_function(n_qubits, p, H_C, H_M, init_state)

    counter = {"n": 0}
    def callback(xk):
        counter["n"] += 1
        if counter["n"] % 20 == 0:
            print(f"    iter {counter['n']:4d}   E = {cost_func(xk):.8f}")

    result = minimize(cost_func, params0, method="L-BFGS-B",
                      bounds=bounds, callback=callback,
                      options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-10})

    print(f"  Converged: {result.success}   E = {result.fun:.8f}")
    return result.x, result.fun


# ════════════════════════════════════════════════════════════════════════════
#  ENTANGLEMENT
# ════════════════════════════════════════════════════════════════════════════

def partial_trace(state_vector, n_qubits, L):
    state_matrix = state_vector.reshape(2**L, 2**(n_qubits - L))
    return np.einsum('ij,kj->ik', state_matrix, state_matrix.conj())

def von_neumann_entropy(rho):
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-15]
    return -np.sum(evals * np.log2(evals))


# ════════════════════════════════════════════════════════════════════════════
#  EXACT DIAGONALIZATION
# ════════════════════════════════════════════════════════════════════════════

def exact_diagonalization(n_qubits, J_x, J_y, J_z):
    H_C, _ = get_hamiltonians(n_qubits, J_x, J_y, J_z)
    evals, evecs = np.linalg.eigh(H_C)
    return evecs[:, 0], evals[0]


# ════════════════════════════════════════════════════════════════════════════
#  CHIRALITY OPERATOR
# ════════════════════════════════════════════════════════════════════════════

def chirality_operator():
    def op(a, b, c):
        return kron_product([a, b, c])
    return (  op(sigma_x, sigma_y, sigma_z)
            - op(sigma_x, sigma_z, sigma_y)
            + op(sigma_y, sigma_z, sigma_x)
            - op(sigma_y, sigma_x, sigma_z)
            + op(sigma_z, sigma_x, sigma_y)
            - op(sigma_z, sigma_y, sigma_x)) / 8.0

CHI_OP = chirality_operator()


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    seed_value = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    np.random.seed(seed_value)

    n_qubits = 3
    p        = 10
    tol      = 1e-3

    J_z_vals = [0.01, 0.05, 0.2, 1, 5, 10, 50, 100, 500]
    J_x_vals = [1.0] * len(J_z_vals)
    J_y_vals = [1.0] * len(J_z_vals)
    ratio    = [jz / jx for jz, jx in zip(J_z_vals, J_x_vals)]

    ed_energies_raw   = []
    qaoa_energies_raw = []
    eta_list          = []
    chirality_ed      = []
    chirality_qaoa    = []
    rms_entropy_list  = []
    mixer_gs_energies = []    # extra: track H_M ground state energy per point

    for J_x, J_y, J_z, r in zip(J_x_vals, J_y_vals, J_z_vals, ratio):

        print(f"\n{'='*55}")
        print(f"  J_x={J_x}  J_y={J_y}  J_z={J_z}  (J_z/J_x = {r:.4f})")
        print(f"{'='*55}")

        H_C, H_M = get_hamiltonians(n_qubits, J_x, J_y, J_z)

        # ── Warm-start: ground state of H_M ──────────────────────────────────
        # NOTE: H_M does not depend on J_z, only on J_x and J_y via the
        # XY-ring structure. So for fixed J_x=J_y=1 this is the same
        # across all sweep points — but computed fresh each time for
        # generality (handles cases where J_x, J_y also vary).
        init_state, hm_gs_ene = mixer_ground_state(H_M)
        mixer_gs_energies.append(hm_gs_ene)

        # ── ED ────────────────────────────────────────────────────────────────
        ed_gs, ed_ene = exact_diagonalization(n_qubits, J_x, J_y, J_z)
        ed_ents = [von_neumann_entropy(partial_trace(ed_gs, n_qubits, L))
                   for L in range(1, n_qubits)]
        chi_ed  = np.real(ed_gs.conj() @ CHI_OP @ ed_gs)

        # ── QAOA ──────────────────────────────────────────────────────────────
        opt_params, qaoa_ene = optimize_qaoa(
            n_qubits, p, H_C, H_M, init_state, seed_value)

        gamma_opt  = opt_params[:p]
        beta_opt   = opt_params[p:]
        qaoa_state = prepare_qaoa_state(
            n_qubits, p, gamma_opt, beta_opt, H_C, H_M, init_state)

        qaoa_ents = [von_neumann_entropy(partial_trace(qaoa_state, n_qubits, L))
                     for L in range(1, n_qubits)]
        chi_qaoa  = np.real(qaoa_state.conj() @ CHI_OP @ qaoa_state)

        eta     = qaoa_ene / ed_ene
        diff    = [abs(a - b) for a, b in zip(ed_ents, qaoa_ents)]
        rms_val = rms(diff)

        e_t = time.process_time()
        print(f"  ED   energy  : {ed_ene:.8f}")
        print(f"  QAOA energy  : {qaoa_ene:.8f}")
        print(f"  η            : {eta:.8f}")
        print(f"  χ (ED)       : {chi_ed:.6f}")
        print(f"  χ (QAOA)     : {chi_qaoa:.6f}")
        print(f"  RMS entropy  : {rms_val:.6f}")
        print(f"  cpu time     : {(e_t - s_t)/60:.2f} min")

        if rms_val < tol:
            print("  ==> Entropy converged")

        ed_energies_raw.append(ed_ene)
        qaoa_energies_raw.append(qaoa_ene)
        eta_list.append(eta)
        chirality_ed.append(chi_ed)
        chirality_qaoa.append(chi_qaoa)
        rms_entropy_list.append(rms_val)

    # ── Save ──────────────────────────────────────────────────────────────────
    filename = f"job_{seed_value}.npy"
    np.save(filename, {
        "ratio":            ratio,
        "J_z_vals":         J_z_vals,
        "J_x_vals":         J_x_vals,
        "J_y_vals":         J_y_vals,
        "ed_energy":        ed_energies_raw,
        "qaoa_energy":      qaoa_energies_raw,
        "eta":              eta_list,
        "chirality_ed":     chirality_ed,
        "chirality_qaoa":   chirality_qaoa,
        "rms_entropy":      rms_entropy_list,
        "mixer_gs_energy":  mixer_gs_energies,
        "p":                p,
        "n_qubits":         n_qubits,
        "seed":             seed_value,
        "init":             "mixer_ground_state",   # tag for the extractor
    })
    print(f"\nSaved to {filename}")
    print(f"\nTask {seed_value} completed.")
