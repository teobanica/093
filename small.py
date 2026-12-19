"""Independent checks for Sections 2-3 and 8.
(a) the scalar diagonal blocks P_aa = d/(N D_0) in a genuine example where F_6 splits
    (Pauli model over A_5 at N=4; no S_N inside, only B(5)=TL(5) is used);
(b) at N=5: the M-isotypic plane, E_V = fixed line of (12), the two eigenlines of (13);
(c) the chain of inequalities in Lemma 8.2 on a grid, with 200 digits."""
import itertools, math
import numpy as np
from cuts import jw, qn

# ---------------- (a) ---------------------------------------------------------
from pauli import closure, rot, fixed_tensors
from cuts import extra_vectors
phi = (1 + math.sqrt(5)) / 2
cyc = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
G = closure([cyc, np.diag([1., -1., -1.]), rot([0, 1, phi], 2 * math.pi / 5)])
N = 4
E, dB, dT = extra_vectors(fixed_tensors(G, 6), N, 6)
t = E[0].reshape((N,) * 6)
T = t.transpose(0, 1, 2, 5, 4, 3).reshape(N ** 3, N ** 3)       # T_{ijk,pnl} = t(ijklnp)
f6 = jw(N, 6, 0, 0, 6)
print('(a) T in the f6 corner:', np.abs(f6 @ T @ f6 - T).max())
w, v = np.linalg.eig(T)
w = w[np.abs(w) > 1e-9]
keys = sorted(set(np.round(w, 6)), key=lambda c: (c.real, c.imag))
vals = [w[np.abs(w - c) < 1e-5].mean() for c in keys]
mult = [int((np.abs(w - c) < 1e-5).sum()) for c in keys]
print('    nonzero eigenvalues of T and multiplicities:', np.round(vals, 8), mult)
lam1, lam2 = vals[0], vals[1]
P = (T - lam2 * f6) / (lam1 - lam2)                               # spectral projection
d = round(np.trace(P).real)
print('    P projection:', np.abs(P @ P - P).max(), ' rank d =', d, ' dim F6 =', round(np.trace(f6)))
m = N - 1
D0 = m * (m - 2)
f5 = jw(N, 6, 0, 0, 5)                                            # projection onto K = (+)_a K_a
P6 = P.reshape((N,) * 6)
K6 = f5.reshape((N,) * 6)
err = 0
for a in range(N):
    Paa = P6[:, :, a, :, :, a].reshape(N * N, N * N)
    Ka = K6[:, :, a, :, :, a].reshape(N * N, N * N)
    assert round(np.trace(Ka).real) == D0
    err = max(err, np.abs(Paa - d / (N * D0) * Ka).max())
print('    max |P_aa - d/(N D0) 1_{K_a}| =', err)

# ---------------- (b) ---------------------------------------------------------
N = 5
m = N - 1
dim = N ** 3
idx = np.arange(dim)
i3, j3, k3 = idx // 25, idx // 5 % 5, idx % 5
f6 = jw(N, 6, 0, 0, 6)
f5 = jw(N, 6, 0, 0, 5)
# S_5 action and the central projection of M=(2,2,1), character by cycle type
chiM = {(1, 1, 1, 1, 1): 5, (1, 1, 1, 2): -1, (1, 2, 2): 1, (1, 1, 3): -1, (1, 4): 1, (2, 3): -1, (5,): 0}


def ctype(p):
    seen, out = set(), []
    for s in range(len(p)):
        if s not in seen:
            c, tt = 0, s
            while tt not in seen:
                seen.add(tt)
                tt = p[tt]
                c += 1
            out.append(c)
    return tuple(sorted(out))


PiM = np.zeros((dim, dim))
for pm in itertools.permutations(range(N)):
    p = np.array(pm)
    Jx = (p[i3] * 5 + p[j3]) * 5 + p[k3]
    Pm = np.zeros((dim, dim))
    Pm[Jx, idx] = 1
    PiM += chiM[ctype(pm)] * Pm
PiM *= 5 / 120
print('(b) M-isotypic: projection', np.abs(PiM @ PiM - PiM).max(), ' rank', round(np.trace(PiM)),
      ' inside F6:', np.abs(f6 @ PiM - PiM).max())
rep = np.zeros(dim)
rep[(i3 == j3) | (j3 == k3) | (i3 == k3)] = 1
print('    vanishes on repeated indices:', np.abs(PiM * rep[:, None]).max())


def pos(perm):
    w = [i3, j3, k3]
    Jx = (w[perm[0]] * 5 + w[perm[1]]) * 5 + w[perm[2]]
    Pm = np.zeros((dim, dim))
    Pm[Jx, idx] = 1
    return Pm


s12, s13 = pos((1, 0, 2)), pos((2, 1, 0))
# E_V: for each a, symmetric matrices in K_a with zero row and column at a
EV = np.zeros((dim, dim))
K6 = f5.reshape((N,) * 6)
for a in range(N):
    Ka = K6[:, :, a, :, :, a].reshape(25, 25)
    rows = np.zeros((25, 25))
    for i in range(N):
        for j in range(N):
            if i != a and j != a:
                rows[i * 5 + j, i * 5 + j] = 1
    sym = np.zeros((25, 25))
    for i in range(N):
        for j in range(N):
            sym[i * 5 + j, i * 5 + j] += .5
            sym[i * 5 + j, j * 5 + i] += .5
    # V'_a = K_a  cap  {row a = col a = 0}  cap  symmetric
    A = np.vstack([np.eye(25) - Ka, np.eye(25) - rows, np.eye(25) - sym])
    _, S, Vt = np.linalg.svd(A)
    B = Vt[S < 1e-9].T
    assert B.shape[1] == m * (m - 3) // 2
    sel = np.where(k3 == a)[0]
    EV[np.ix_(sel, sel)] = B @ B.T
print('    E_V = (1+(12))/2 on the M-part:', np.abs(EV @ PiM - (np.eye(dim) + s12) / 2 @ PiM).max())
for sgn in (1, -1):
    Pl = (np.eye(dim) + sgn * s13) / 2 @ PiM
    print('    (13)=%+d eigenline: rank %d, Tr(. E_V)/dim M = %.6f' % (sgn, round(np.trace(Pl)), np.trace(Pl @ EV) / 5))
H, D0, dd = m * m - m - 1, m * (m - 2), 11
print('    required by Prop 2.3: d dim V\'/(D0 dim M) =', dd * (m * (m - 3) // 2) / D0 / 5)

# ---------------- (c) ---------------------------------------------------------
from mpmath import mp, mpf, sqrt
mp.dps = 200


def qm(t, j):
    a, b = mpf(0), mpf(1)
    for _ in range(j):
        a, b = b, t * b - a
    return a


ok = True
for N in list(range(5, 200)) + [10 ** 3, 10 ** 5]:
    dl = sqrt(mpf(N))
    q = (dl + sqrt(mpf(N) - 4)) / 2
    for k in range(3, 40):
        c = [1 / q, q / 2, qm(dl, k + 1) / (2 * qm(dl, k)), dl - qm(dl, k - 1) / qm(dl, k) - 1 / dl, dl - 2 / dl, q]
        ok &= c[0] < c[1] < c[2] <= c[3] <= c[4] < c[5]
print('(c) Lemma 8.2 chain q^-1 < q/2 < [k+1]/2[k] <= ... < q, 5 <= N < 200 and 3 <= k < 40:', ok)
