import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm
import math
import matplotlib.pyplot as plt
import time

import sys
import os

sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
identity = np.identity(2, dtype=complex)

s_t=time.process_time()

def kron_product(operators):
    result = operators[0]
    for op in operators[1:]:
        result = np.kron(result, op)
    return result


# def get_hamiltonians(n_qubits):
#     H_C = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
#     H_M = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)

#     edges = [(0, 1), (0, 2), (1, 2), (1, 4), (2, 3), (3, 4), (1, 3)]

#     # BUG 1 FIX: MaxCut = max Σ wt*(1 - ZiZj)/2
#     # We build H_C = -Σ wt * ZiZj so that minimising <H_C> maximises the cut.
#     # The constant +Σ wt/2 offset is dropped (doesn't affect optimisation).
#     for (i, j) in edges:
#         w = wt(i, j)
#         if w == 0:
#             continue
#         ops = [identity] * n_qubits
#         ops[i] = sigma_z
#         ops[j] = sigma_z
#         H_C += w * kron_product(ops)   # <-- negated ZZ

#     for i in range(n_qubits):
#         ops = [identity] * n_qubits
#         ops[i] = sigma_x
#         H_M += kron_product(ops)



#def get_hamiltonians(n_qubits):
#    # Initialize matrices
#    dim = 2**n_qubits
#    H_C = np.zeros((dim, dim), dtype=complex)
#    H_M = np.zeros((dim, dim), dtype=complex)
#    identity_n = np.eye(dim, dtype=complex) # Full N-qubit identity
#
#    edges = [(0, 1), (0, 2), (1, 2), (1, 4), (2, 3), (3, 4), (1, 3)]
#
#    for (i, j) in edges:
#        w = wt(i, j)
#        if w == 0:
#            continue
#        
#        # Build the Zi * Zj operator
#        ops = [identity] * n_qubits
#        ops[i] = sigma_z
#        ops[j] = sigma_z
#        ZZ = kron_product(ops)
#        
#        # Standard MaxCut: Cut = Σ w_ij * (I - ZiZj) / 2
#        # We use -= because the optimizer minimizes the energy
#        # Lower energy = Higher Cut value
#        H_C -= (w / 2.0) * (identity_n - ZZ)
#
#    # Mixer Hamiltonian (stays the same)
#    for i in range(n_qubits):
#        ops = [identity] * n_qubits
#        ops[i] = sigma_x
#        H_M += kron_product(ops)
#
#    return H_C, H_M
#

def get_hamiltonians(n_qubits):

    dim = 2**n_qubits
    H_C = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    H_M = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    identity_n = np.eye(dim, dtype=complex) 

    # Ring edges: 0-1, 1-2, 2-3, ..., (n-1)-0
    edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]

    for (i, j) in edges:

        ops = [identity] * n_qubits
        ops[i] = sigma_z
        ops[j] = sigma_z
        ZZ = kron_product(ops)
        
        
        H_C -= (1 / 2.0) * (identity_n - ZZ)
      
    for i in range(n_qubits):
        ops = [identity] * n_qubits
        ops[i] = sigma_x
        H_M += kron_product(ops)

    return H_C, H_M


def prepare_qaoa_state(n_qubits, p, gamma, beta, H_C, H_M):
    state = np.ones(2**n_qubits, dtype=complex) / np.sqrt(2**n_qubits)
    for layer in range(p):
        state = expm(-1j * gamma[layer] * H_C) @ state
        state = expm(-1j * beta[layer] * H_M) @ state
    return state


def get_cost_function(n_qubits, p, H_C, H_M):
    def cost_function(params):
        gamma_params = params[:p]
        beta_params  = params[p:]
        state = prepare_qaoa_state(n_qubits, p, gamma_params, beta_params, H_C, H_M)
        return np.real(state.conj() @ H_C @ state)
    return cost_function


def partial_trace(state_vector, n_qubits, subsystem_size):
    dim_sub = 2**subsystem_size
    dim_env = 2**(n_qubits - subsystem_size)
    state_matrix = state_vector.reshape(dim_sub, dim_env)
    rho_A = np.einsum('ij,kj->ik', state_matrix, state_matrix.conj())
    return rho_A


def get_ent_entropy(rho):
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = eigenvalues[eigenvalues > 1e-15]
    return -np.sum(eigenvalues * np.log2(eigenvalues))


def exact_diagonalization(n_qubits):
    H_C, _ = get_hamiltonians(n_qubits)
    eigenvalues, eigenvectors = np.linalg.eigh(H_C)
    gs_ene = eigenvalues[0]
    gs_vec = eigenvectors[:, 0]
    return gs_vec, gs_ene


def prob_states(state_vector, n_qubits):
    probs = np.abs(state_vector)**2
    for idx in np.argsort(probs)[::-1]:
        p = probs[idx]
        print(f"  {format(idx, f'0{n_qubits}b')} : {p:.6f}")


def rms(values):
    return math.sqrt(sum(x*x for x in values) / len(values))


def blockwise_optimize_qaoa(n_qubits, p_max, block_size, H_C, H_M,
                             layer_energy, ftol=1e-8, gtol=1e-10):
    params = None

    for p in range(block_size, p_max + 1, block_size):
        print(f"\n=== Optimising p = {p} ===")
        cost_func = get_cost_function(n_qubits, p, H_C, H_M)

        # BUG 3 FIX: keep gamma and beta halves separate when warm-starting
        if params is None:
            gamma_init = 0.1 * np.random.randn(p)
            beta_init  = 0.1 * np.random.randn(p)
        else:
            prev_p     = len(params) // 2
            gamma_init = np.concatenate([params[:prev_p],
                                         0.1 * np.random.randn(block_size)])
            beta_init  = np.concatenate([params[prev_p:],
                                         0.1 * np.random.randn(block_size)])

        params = np.concatenate([gamma_init, beta_init])

        # BUG 5 FIX: allow negative angles — full QAOA landscape
        bounds = [(-np.pi, np.pi)] * p + [(-np.pi / 2, np.pi / 2)] * p

        counter = {"n": 0}
        def callback(xk):
            counter["n"] += 1
            if counter["n"] % 10 == 0:
                print(f"  iter {counter['n']:4d}   E = {cost_func(xk):.6f}")

        result = minimize(cost_func, params, method="L-BFGS-B",
                          bounds=bounds, callback=callback,
                          options={"maxiter": 2000, "ftol": ftol, "gtol": gtol})

        print(f"  Converged: {result.success}   E(p={p}) = {result.fun:.6f}")
        layer_energy.append(result.fun)
        params = result.x

    return params, result.fun


if __name__ == "__main__":


    if len(sys.argv) > 1:
        seed_value = int((sys.argv)[1])
    else:
        seed_value = 0

    np.random.seed(seed_value)


    num_layers=35
    st_eta=[]
    st_qaoa_en=[]
    st_ed_en=[]
    layers=np.linspace(1,num_layers,num_layers)
    # print(layers)
    for p_num in layers:
        p_max=int(p_num)
        print(f"\n\n{'='*40}Run for p = {p_max}{'='*40}\n\n")

        n_qubits   = 5
        block_size = p_max
        tol        = 1e-3
        layer_energy = []
    
        H_C, H_M = get_hamiltonians(n_qubits)
    
        opt_params, gs_ene_qaoa = blockwise_optimize_qaoa(
            n_qubits=n_qubits, p_max=p_max, block_size=block_size,
            H_C=H_C, H_M=H_M, layer_energy=layer_energy)
    
        gamma_opt = opt_params[:p_max]
        beta_opt  = opt_params[p_max:]
        qaoa_state = prepare_qaoa_state(n_qubits, p_max, gamma_opt, beta_opt, H_C, H_M)
    
        print("\nTop bitstring probabilities:")
        prob_states(qaoa_state, n_qubits)
    
        subsystem_sizes = range(1, n_qubits)
        qaoa_entropies = [get_ent_entropy(partial_trace(qaoa_state, n_qubits, L))
                          for L in subsystem_sizes]
    
        ed_gs_state, ed_gs_ene = exact_diagonalization(n_qubits)
        ed_entropies = [get_ent_entropy(partial_trace(ed_gs_state, n_qubits, L))
                        for L in subsystem_sizes]
        e_t=time.process_time()
        print(f"cpu_time: {(e_t-s_t)/60} min.")

        # Both energies are now negative: -<MaxCut value>
        print(f"\nED  ground state energy : {-ed_gs_ene:.6f}")
        print(f"QAOA ground state energy: {-gs_ene_qaoa:.6f}")

        print(f"η = ⟨H_C⟩_QAOA / E_ED = {gs_ene_qaoa / ed_gs_ene:.6f}")

        st_eta.append(gs_ene_qaoa / ed_gs_ene)
        st_qaoa_en.append(-gs_ene_qaoa)
        st_ed_en.append(-ed_gs_ene)
    
        diff    = [abs(a - b) for a, b in zip(ed_entropies, qaoa_entropies)]
        rms_val = rms(diff)
        print(f"\nED entropies  : {[f'{x:.4f}' for x in ed_entropies]}")
        print(f"QAOA entropies: {[f'{x:.4f}' for x in qaoa_entropies]}")
        print(f"RMS entropy diff: {rms_val:.6f}")
    
        if rms_val < tol:
            print(f"\n==> Converged at p={p_max} for n={n_qubits}")

        filename = f"job_{seed_value}.npy"
        np.save(filename, {
            "eta": st_eta,
            "qaoa_energy": st_qaoa_en,
            "ed_energy": st_ed_en,
            "layers": layers
    })
    print(f"Task {seed_value} completed. Data saved to {filename}")
    # print(len(st_eta),len(st_qaoa_en),len(st_ed_en))

    # #print(f"layer energies:{layer_energy}")
    # n_l=np.linspace(1,p,p)
    # #print(f"layers:{n_l}")
#    plt.plot(layers,st_eta,"s-",color='r')
#    plt.xlabel("Number of layers")
#    plt.ylabel("η")
#    plt.axhline(y=1,color="black",linestyle="--")
#    plt.grid(1)
#    plt.show()
#    plt.savefig("maxcut_ene_convergence.png")
#


