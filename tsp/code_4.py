import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from itertools import permutations

# =============================
# PROBLEM (N = 4)
# =============================

N = 4
n_qubits = N * N

dist = np.array([
    [0, 2, 9, 10],
    [2, 0, 6,  4],
    [9, 6, 0,  8],
    [10,4, 8,  0]
], dtype=float)

def q(i,p): return i*N + p


# =============================
# MPS CORE
# =============================

def mps_norm(mps):
    env = np.array([[1.0+0j]])
    for A in mps:
        tmp = np.einsum('ab,asc->bsc', env, A)
        env = np.einsum('bsc,bsd->cd', tmp, A.conj())
    return np.real(env[0,0])


def renormalise(mps):
    n = mps_norm(mps)
    if n > 1e-12:
        mps[0] /= np.sqrt(n)
    return mps


def apply_two_site(mps, i, gate, chi_max):
    A, B = mps[i], mps[i+1]

    theta = np.einsum('asm,mtb->astb', A, B)
    theta = np.einsum('ijst,astb->aijb', gate, theta)

    mat = theta.reshape(A.shape[0]*2, 2*B.shape[2])
    mat = np.nan_to_num(mat)
    mat /= (np.linalg.norm(mat) + 1e-12)

    try:
        U, S, Vh = np.linalg.svd(mat, full_matrices=False)
    except:
        mat += 1e-10*np.random.randn(*mat.shape)
        U, S, Vh = np.linalg.svd(mat, full_matrices=False)

    S = np.maximum(S, 1e-12)
    chi_new = min(chi_max, len(S))

    mps[i] = U[:, :chi_new].reshape(A.shape[0], 2, chi_new)
    mps[i+1] = (np.diag(S[:chi_new]) @ Vh[:chi_new]).reshape(chi_new, 2, B.shape[2])

    return mps


def apply_swap(mps, i, chi_max):
    swap = np.zeros((2,2,2,2), dtype=complex)
    swap[0,0,0,0]=1; swap[1,1,1,1]=1
    swap[0,1,1,0]=1; swap[1,0,0,1]=1
    return apply_two_site(mps, i, swap, chi_max)


def apply_nonlocal(mps, i, j, gate, chi_max):
    if i > j: i, j = j, i

    for k in range(j, i+1, -1):
        mps = apply_swap(mps, k-1, chi_max)

    mps = apply_two_site(mps, i, gate, chi_max)

    for k in range(i+1, j):
        mps = apply_swap(mps, k, chi_max)

    return mps


# =============================
# INITIAL STATE
# =============================

def initial_mps():
    bits = [0]*n_qubits
    for i in range(N):
        bits[q(i,i)] = 1

    mps = []
    for b in bits:
        t = np.zeros((1,2,1), dtype=complex)
        t[0,b,0] = 1
        mps.append(t)

    return mps


# =============================
# GATES
# =============================

def zz_gate(gamma, coeff):
    a = gamma * coeff
    g = np.zeros((2,2,2,2), dtype=complex)

    g[0,0,0,0]=np.exp(1j*a)
    g[1,1,1,1]=np.exp(1j*a)
    g[0,1,0,1]=np.exp(-1j*a)
    g[1,0,1,0]=np.exp(-1j*a)
    return g


def xy_gate(beta):
    c = np.cos(2*beta)
    s = np.sin(2*beta)

    g = np.zeros((2,2,2,2), dtype=complex)
    g[0,0,0,0]=1; g[1,1,1,1]=1
    g[0,1,0,1]=c; g[1,0,1,0]=c
    g[1,0,0,1]=-1j*s; g[0,1,1,0]=-1j*s
    return g


# =============================
# COST
# =============================

def apply_cost(mps, gamma, chi_max):

    for p in range(N):
        for i in range(N):
            for j in range(i+1,N):
                mps = apply_nonlocal(
                    mps,
                    q(i,p), q(j,(p+1)%N),
                    zz_gate(gamma, dist[i,j]),
                    chi_max
                )

    return renormalise(mps)


# =============================
# CONSTRAINT-PRESERVING MIXER
# =============================

def apply_swap_mixer(mps, beta, chi_max):

    gate = xy_gate(beta)

    for i in range(N):
        for j in range(i+1, N):
            for p in range(N):
                for pp in range(p+1, N):  # FIXED BUG

                    mps = apply_nonlocal(mps, q(i,p), q(j,p), gate, chi_max)
                    mps = apply_nonlocal(mps, q(i,pp), q(j,pp), gate, chi_max)

    return renormalise(mps)


# =============================
# ENERGY
# =============================

def expval_zz(mps, i, j):
    Z = np.array([[1,0],[0,-1]])
    env = np.array([[1.0+0j]])

    for k,A in enumerate(mps):
        if k == i or k == j:
            OA = np.einsum('ts,asc->atc', Z, A)
            tmp = np.einsum('ab,atc->btc', env, OA)
            env = np.einsum('btc,btd->cd', tmp, A.conj())
        else:
            tmp = np.einsum('ab,asc->bsc', env, A)
            env = np.einsum('bsc,bsd->cd', tmp, A.conj())

    return np.real(env[0,0]) / mps_norm(mps)


def energy(mps):
    E = 0
    for p in range(N):
        for i in range(N):
            for j in range(N):
                if i != j:
                    E += dist[i,j]*expval_zz(mps, q(i,p), q(j,(p+1)%N))
    return E


# =============================
# EXACT PROBABILITIES
# =============================

def mps_to_statevector(mps):
    state = mps[0].reshape(mps[0].shape[1], mps[0].shape[2])

    for i in range(1, len(mps)):
        state = np.einsum('ac,cdb->adb', state, mps[i])
        state = state.reshape(state.shape[0]*state.shape[1], state.shape[2])

    return state.reshape(-1)


# =============================
# TOUR UTILS
# =============================

def bitstring_to_tour(bs):
    mat = np.array(list(bs), dtype=int).reshape(N, N)

    tour = []
    for p in range(N):
        c = np.where(mat[:,p]==1)[0]
        if len(c) != 1:
            return None
        tour.append(int(c[0]))

    return tour if len(set(tour)) == N else None


def tour_length(t):
    return sum(dist[t[i], t[(i+1)%N]] for i in range(N))


# =============================
# PLOTS
# =============================

def plot_hist(prob):

    items = sorted(prob.items(), key=lambda x:-x[1])[:20]

    labels, heights, colors = [], [], []

    for bs,p in items:
        t = bitstring_to_tour(bs)
        heights.append(p)

        if t:
            labels.append(f"{t}\nL={tour_length(t)}")
            colors.append('blue')
        else:
            labels.append("invalid")
            colors.append('red')

    plt.figure(figsize=(14,5))
    plt.bar(range(len(labels)), heights, color=colors)
    plt.xticks(range(len(labels)), labels, fontsize=6)
    plt.tight_layout()
    plt.saefig("tsp_hist.png")


def plot_tour(prob):

    best=None; bestp=0
    for bs,p in prob.items():
        t=bitstring_to_tour(bs)
        if t and p>bestp:
            best=t; bestp=p

    if best is None:
        print("No valid tour")
        return

    ang = np.linspace(0,2*np.pi,N,endpoint=False)
    coords = np.c_[np.cos(ang), np.sin(ang)]

    plt.figure(figsize=(6,6))

    for i in range(N):
        j=(i+1)%N
        plt.arrow(coords[best[i],0], coords[best[i],1],
                  coords[best[j],0]-coords[best[i],0],
                  coords[best[j],1]-coords[best[i],1],
                  head_width=0.05)

    for i in range(N):
        plt.scatter(*coords[i])
        plt.text(coords[i,0], coords[i,1]+0.1, f"C{i}")

    plt.axis('off')
    plt.savefig("tsp_path_4.png")


# =============================
# QAOA
# =============================

def prepare(p,g,b,chi):
    mps = initial_mps()
    for i in range(p):
        mps = apply_cost(mps, g[i], chi)
        mps = apply_swap_mixer(mps, b[i], chi)
    return mps


def optimize(p=2, chi=64):

    def cost(x):
        g = x[:p]
        b = x[p:]
        return energy(prepare(p,g,b,chi))

    x0 = 0.1*np.random.randn(2*p)
    return minimize(cost, x0, method='L-BFGS-B')


# =============================
# MAIN
# =============================

if __name__=="__main__":

    # classical optimum
    tours = list(permutations(range(N)))
    best = min(tours, key=lambda t: tour_length(t))
    print("Classical optimum:", best, "L=", tour_length(best))

    p = 2
    chi = 64

    res = optimize(p, chi)
    print("Final E:", res.fun)

    g = res.x[:p]
    b = res.x[p:]

    mps = prepare(p, g, b, chi)

    # exact probabilities
    state = mps_to_statevector(mps)
    state /= np.linalg.norm(state)

    probs = np.abs(state)**2

    prob = {
        format(i, f'0{n_qubits}b'): float(probs[i])
        for i in range(len(probs))
    }

    plot_hist(prob)
    plot_tour(prob)
