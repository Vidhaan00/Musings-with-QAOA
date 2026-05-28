import numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm
import math
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time
import sys

sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
identity = np.identity(2, dtype=complex)

s_t = time.process_time()


def wt(i1, i2):
    weights = {
        (0, 1): 2, (0, 2): 1, (1, 2): 4,
        (1, 4): 0, (2, 3): 5, (3, 4): 1, (1, 3): 1,
    }
    return weights[(i1, i2)]


def kron_product(operators):
    result = operators[0]
    for op in operators[1:]:
        result = np.kron(result, op)
    return result


def get_hamiltonians(n_qubits):
    dim = 2**n_qubits
    H_C = np.zeros((dim, dim), dtype=complex)
    H_M = np.zeros((dim, dim), dtype=complex)
    identity_n = np.eye(dim, dtype=complex)
    edges = [(0, 1), (0, 2), (1, 2), (1, 4), (2, 3), (3, 4), (1, 3)]

    for (i, j) in edges:
        w = wt(i, j)
        if w == 0:
            continue
        ops = [identity] * n_qubits
        ops[i] = sigma_z
        ops[j] = sigma_z
        ZZ = kron_product(ops)
        H_C -= (w / 2.0) * (identity_n - ZZ)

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
    return eigenvectors[:, 0], eigenvalues[0]


def rms(values):
    return math.sqrt(sum(x*x for x in values) / len(values))


def blockwise_optimize_qaoa(n_qubits, p_max, block_size, H_C, H_M,
                             layer_energy, seed, ftol=1e-8, gtol=1e-10):
    np.random.seed(seed)
    params = None

    for p in range(block_size, p_max + 1, block_size):
        cost_func = get_cost_function(n_qubits, p, H_C, H_M)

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
        bounds = [(-np.pi, np.pi)] * p + [(-np.pi / 2, np.pi / 2)] * p

        result = minimize(cost_func, params, method="L-BFGS-B",
                          bounds=bounds,
                          options={"maxiter": 2000, "ftol": ftol, "gtol": gtol})

        print(f"  [p_max={p_max}, b={block_size}] p={p:3d}  "
              f"E={result.fun:.6f}  converged={result.success}")
        layer_energy.append(result.fun)
        params = result.x

    return params, result.fun


# ── helper: get valid block sizes (divisors) for a given p_max ──────────────
def get_blocks(p_max):
    return [b for b in range(1, p_max + 1) if p_max % b == 0]


if __name__ == "__main__":

    seed_value = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    n_qubits   = 5
    tol        = 1e-3

    # ── Define the p_max values you want to sweep over ──────────────────────
    # Keep this list short to start — each (p_max, block) run is expensive
    p_max_list = [4, 6,8, 10,12,16,20,26,30,36]   # <-- edit as needed

    H_C, H_M = get_hamiltonians(n_qubits)
    ed_gs_state, ed_gs_ene = exact_diagonalization(n_qubits)
    ed_entropies = [get_ent_entropy(partial_trace(ed_gs_state, n_qubits, L))
                    for L in range(1, n_qubits)]

    # ── Storage: results[p_max] = {"blocks": [...], "eta": [...], ...} ───────
    results = {}

    for p_max in p_max_list:
        blocks = get_blocks(p_max)
        print(f"\n{'#'*60}")
        print(f"  p_max = {p_max}   block sizes = {blocks}")
        print(f"{'#'*60}")

        eta_list     = []
        qaoa_en_list = []
        rms_ent_list = []
        block_plot=[]
        block_time=[]
        for block_size in blocks:
            print(f"\n  --- block_size = {block_size} ---")
            block_plot.append(block_size)
            b_t=time.process_time()
            layer_energy = []

            opt_params, gs_ene_qaoa = blockwise_optimize_qaoa(
                n_qubits=n_qubits, p_max=p_max, block_size=block_size,
                H_C=H_C, H_M=H_M, layer_energy=layer_energy,
                seed=seed_value)

            gamma_opt  = opt_params[:p_max]
            beta_opt   = opt_params[p_max:]
            qaoa_state = prepare_qaoa_state(
                n_qubits, p_max, gamma_opt, beta_opt, H_C, H_M)

            qaoa_entropies = [get_ent_entropy(partial_trace(qaoa_state, n_qubits, L))
                              for L in range(1, n_qubits)]

            eta     = gs_ene_qaoa / ed_gs_ene
            diff    = [abs(a - b) for a, b in zip(ed_entropies, qaoa_entropies)]
            rms_val = rms(diff)

            eta_list.append(eta)
            qaoa_en_list.append(-gs_ene_qaoa)
            rms_ent_list.append(rms_val)

            e_t = time.process_time()
            print(f"  η={eta:.6f}   RMS_ent={rms_val:.6f}   "
                  f"cpu={( e_t - b_t)/60:.2f} min")
            block_time.append(( e_t - b_t))
        results[p_max] = {
            "blocks":      blocks,
            "eta":         eta_list,
            "qaoa_energy": qaoa_en_list,
            "rms_entropy": rms_ent_list,
            "block_time":  block_time,
        }

    # ── Save all results ─────────────────────────────────────────────────────
    filename = f"job_{seed_value}.npy"
    np.save(filename, {
        "results":    results,
        "p_max_list": p_max_list,
        "ed_energy":  -ed_gs_ene,
        "seed":       seed_value,
    })
    print(f"\nData saved to {filename}")

    # ════════════════════════════════════════════════════════════════════════
    #  PLOTS
    # ════════════════════════════════════════════════════════════════════════

    # colors = cm.viridis(np.linspace(0.15, 0.85, len(p_max_list)))

    # ── Plot 1: η vs block_size/p_max  (normalised x-axis) ──────────────────
    # Normalising by p_max puts all curves on the same [0,1] x-axis so you
    # can directly compare the effect of granularity independent of depth.
    # fig1, ax1 = plt.subplots(figsize=(8, 5))
    # for (p_max, color) in zip(p_max_list, colors):
    #     r      = results[p_max]
    #     x_norm = [b / p_max for b in r["blocks"]]   # 0 = finest, 1 = cold-start
    #     ax1.plot(x_norm, r["eta"], "s-", color=color,
    #              markersize=6, label=f"p={p_max}")
    # ax1.axhline(y=1.0, color="black", linestyle="--", linewidth=1.2, label="ED limit")
    # ax1.set_xlabel("Relative block size  b / p_max\n(0 = layer-by-layer,  1 = cold start)",
    #                fontsize=12)
    # ax1.set_ylabel("η = E_QAOA / E_ED", fontsize=12)
    # ax1.set_title("Blockwise warm-start: energy ratio vs granularity", fontsize=13)
    # ax1.legend(fontsize=10)
    # ax1.grid(True, alpha=0.4)
    # plt.tight_layout()
    # plt.savefig(f"plot1_eta_vs_granularity_{seed_value}.png", dpi=150)

    # ── Plot 2: η vs absolute block size (one curve per p_max) ──────────────
    # fig2, ax2 = plt.subplots(figsize=(8, 5))
    # for (p_max, color) in zip(p_max_list, colors):
    #     r = results[p_max]
    #     ax2.plot(r["blocks"], r["eta"], "o-", color=color,
    #              markersize=6, label=f"p={p_max}")
    # ax2.axhline(y=1.0, color="black", linestyle="--", linewidth=1.2)
    # ax2.set_xlabel("Block size  ", fontsize=12)
    # ax2.set_ylabel("η = E_QAOA / E_ED", fontsize=12)
    # # ax2.set_title("Blockwise warm-start: energy ratio vs block size", fontsize=13)
    # ax2.legend(fontsize=10)
    # ax2.grid(True, alpha=0.4)
    # plt.tight_layout()
    # plt.savefig(f"plot2_eta_vs_blocksize_{seed_value}.png", dpi=150)

    # ── Plot 3: Heatmap — rows = p_max, columns = b/p_max buckets ───────────
    # Each row is interpolated onto a common normalised grid [0..1]
    # so the colour directly shows where warm-starting helps.
    # grid_x    = np.linspace(0, 1, 100)
    # eta_grid  = []
    # for p_max in p_max_list:
    #     r      = results[p_max]
    #     x_norm = np.array([b / p_max for b in r["blocks"]])
    #     eta_interp = np.interp(grid_x, x_norm, r["eta"])
    #     eta_grid.append(eta_interp)
    # eta_grid = np.array(eta_grid)

    # fig3, ax3 = plt.subplots(figsize=(9, 4))
    # im = ax3.imshow(eta_grid, aspect="auto", origin="lower",
    #                 extent=[0, 1, 0, len(p_max_list)],
    #                 cmap="RdYlGn", vmin=eta_grid.min(), vmax=1.0)
    # plt.colorbar(im, ax=ax3, label="η")
    # ax3.set_yticks(np.arange(len(p_max_list)) + 0.5)
    # ax3.set_yticklabels([f"p={p}" for p in p_max_list])
    # ax3.set_xlabel("Relative block size  b / p_max\n(left = fine warm-start,  right = cold start)",
    #                fontsize=11)
    # ax3.set_title("η heatmap: warm-start granularity vs circuit depth", fontsize=13)
    # plt.tight_layout()
    # plt.savefig(f"plot3_heatmap_{seed_value}.png", dpi=150)

    # print("All plots saved.")
