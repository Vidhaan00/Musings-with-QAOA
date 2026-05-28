import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# =============================
# PROBLEM
# =============================

N = 5
n_qubits = N * N

dist = np.array([
    [0, 2, 9, 10, 5],
    [2, 0, 6,  4, 3],
    [9, 6, 0,  8, 7],
    [10,4, 8,  0, 6],
    [5, 3, 7,  6, 0]
], dtype=float)

def q(i,p): return i*N + p


# =============================
# MPS CORE (STABLE)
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
    chiL, d, chiM = A.shape
    _, _, chiR = B.shape

    theta = np.einsum('asm,mtb->astb', A, B)
    theta = np.einsum('ijst,astb->aijb', gate, theta)

    mat = theta.reshape(chiL*d, d*chiR)
    mat = np.nan_to_num(mat)
    mat /= (np.linalg.norm(mat) + 1e-12)

    try:
        U, S, Vh = np.linalg.svd(mat, full_matrices=False)
    except:
        mat += 1e-10*np.random.randn(*mat.shape)
        U, S, Vh = np.linalg.svd(mat, full_matrices=False)

    S = np.maximum(S, 1e-12)
    chi_new = min(chi_max, len(S))

    mps[i] = U[:, :chi_new].reshape(chiL, d, chi_new)
    mps[i+1] = (np.diag(S[:chi_new]) @ Vh[:chi_new]).reshape(chi_new, d, chiR)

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
# INITIAL STATE (VALID TOUR)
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

def apply_cost(mps, gamma, chi_max, A=10, B=1):

    for p in range(N):
        for i in range(N):
            for j in range(i+1,N):
                mps = apply_nonlocal(
                    mps,
                    q(i,p), q(j,(p+1)%N),
                    zz_gate(gamma, B*dist[i,j]),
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
                for pp in range(p+1, N):   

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


def energy(mps, B=1):

    E = 0
    for p in range(N):
        for i in range(N):
            for j in range(N):
                if i != j:
                    E += B*dist[i,j]*expval_zz(mps, q(i,p), q(j,(p+1)%N))

    return E


# =============================
# TRUE MPS SAMPLING
# =============================

def sample_mps(mps, n_samples=1000):

    n = len(mps)
    counts = {}

    for _ in range(n_samples):

        bits = []
        env = np.array([[1.0+0j]])

        for i in range(n):

            A = mps[i]
            probs = []

            for b in [0,1]:

                Ab = A[:,b,:]
                tmp = env @ Ab

                env_r = np.array([[1.0+0j]])
                for j in range(i+1, n):
                    Aj = mps[j]
                    tmp2 = np.einsum('ab,asc->bsc', env_r, Aj)
                    env_r = np.einsum('bsc,bsd->cd', tmp2, Aj.conj())

                val = np.real((tmp @ env_r @ tmp.conj().T)[0,0])
                probs.append(max(val,0))

            s = sum(probs)
            probs = [p/s if s>1e-12 else 0.5 for p in probs]

            b = np.random.choice([0,1], p=probs)
            bits.append(b)

            env = env @ A[:,b,:]
            env /= (np.linalg.norm(env)+1e-12)

        bs = ''.join(map(str,bits))
        counts[bs] = counts.get(bs,0)+1

    total = sum(counts.values())
    return {k:v/total for k,v in counts.items()}


# =============================
# TOUR UTILS
# =============================

def bitstring_to_tour(bs):
    mat = np.array(list(bs),dtype=int).reshape(N,N)
    tour=[]
    for p in range(N):
        c = np.where(mat[:,p]==1)[0]
        if len(c)!=1: return None
        tour.append(int(c[0]))
    return tour if len(set(tour))==N else None


def tour_length(t):
    return sum(dist[t[i],t[(i+1)%N]] for i in range(N))


# =============================
# PLOTS
# =============================

def plot_hist(prob):
    items = sorted(prob.items(), key=lambda x:-x[1])[:20]

    labels=[]; heights=[]; colors=[]

    for bs,p in items:
        t = bitstring_to_tour(bs)
        heights.append(p)
        if t:
            labels.append(f"{t}")
            colors.append('blue')
        else:
            labels.append("invalid")
            colors.append('red')

    plt.figure(figsize=(14,5))
    plt.bar(range(len(labels)), heights, color=colors)
    plt.xticks(range(len(labels)), labels, fontsize=6)
    plt.tight_layout()
    plt.savefig("tsp_hist.png")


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
    plt.savefig("tsp_tour.png")

# =============================
# QAOA
# =============================

def prepare(p,g,b,chi):
    mps=initial_mps()
    for i in range(p):
        mps=apply_cost(mps,g[i],chi)
        mps=apply_swap_mixer(mps,b[i],chi)
    return mps


def optimize(p=2, chi=64):

    def cost(x):
        g=x[:p]; b=x[p:]
        mps=prepare(p,g,b,chi)
        return energy(mps)

    x0=0.1*np.random.randn(2*p)
    res=minimize(cost,x0,method='L-BFGS-B')
    return res


# =============================
# MAIN
# =============================

if __name__=="__main__":

    p=2
    chi=64

    res=optimize(p,chi)

    print("Final E:", res.fun)

    g=res.x[:p]
    b=res.x[p:]

    mps=prepare(p,g,b,chi)

    prob=sample_mps(mps, 2000)

    plot_hist(prob)
    plot_tour(prob)
