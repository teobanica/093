"""Noncommutative tests at N=4: Pauli models over A_4 (k=3), S_4 (k=4), A_5 (k=6).
The fixed tensors are obtained from the group average and then checked against
the definition (U^{(x)r} xi = xi 1) directly."""
import itertools, math, sys
import numpy as np
from cuts import run, tl_vectors, extra_vectors

P = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def rot(axis, th):
    n = np.array(axis, float)
    n /= np.linalg.norm(n)
    Kx = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def lift(g):
    th = math.acos(max(-1, min(1, (np.trace(g) - 1) / 2)))
    if th < 1e-9:
        return np.eye(2, dtype=complex)
    if abs(th - math.pi) < 1e-9:
        w, v = np.linalg.eigh((g + g.T) / 2)
        n = v[:, -1]
    else:
        n = np.array([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]]) / (2 * math.sin(th))
    return math.cos(th / 2) * P[0] - 1j * math.sin(th / 2) * sum(n[t] * P[t + 1] for t in range(3))


def closure(gens):
    G = [np.eye(3)]
    grew = True
    while grew:
        grew = False
        for a in list(G):
            for g in gens:
                c = a @ g
                if not any(np.allclose(c, h, atol=1e-8) for h in G):
                    G.append(c)
                    grew = True
    return G


def magic(g):
    Q = lift(g)
    for jx in range(3):       # check the adjoint action
        lhs = Q @ P[jx + 1] @ Q.conj().T
        assert np.allclose(lhs, sum(g[ix, jx] * P[ix + 1] for ix in range(3)))
    u = np.zeros((4, 4, 4, 4), dtype=complex)
    for x in range(4):
        for yy in range(4):
            w = (P[x] @ Q @ P[yy]).reshape(4)
            u[x, yy] = np.outer(w, w.conj()) / np.vdot(w, w)
    assert np.allclose(u.sum(0), np.eye(4)) and np.allclose(u.sum(1), np.eye(4))
    return u


def fixed_tensors(G, r):
    """Fixed vectors of the family U(g), g in G, in the magic basis."""
    rho = [np.block([[np.ones((1, 1)), np.zeros((1, 3))], [np.zeros((3, 1)), g]]) for g in G]
    avg = np.zeros((4 ** r, 4 ** r))
    for a in rho:
        t = a
        for _ in range(r - 1):
            t = np.kron(t, a)
        avg += t / len(G)
    w, v = np.linalg.eigh((avg + avg.T) / 2)
    zeta = v[:, w > 0.5].T                      # rows: fixed vectors of rho^{(x)r}
    # phases c_I with P_I = c_I P_{s(I)}
    c = np.zeros(4 ** r, dtype=complex)
    for n, I in enumerate(itertools.product(range(4), repeat=r)):
        M = np.eye(2, dtype=complex)
        s = 0
        for t in I:
            M = M @ P[t]
            s ^= t
        c[n] = np.trace(M @ P[s].conj().T) / 2
        if s != 0:
            assert np.allclose(zeta[:, n], 0, atol=1e-8)
    xiV = zeta * c
    # Fourier matrix F_{xi} = chi_i(x)/2 with P_i P_x P_i = chi_i(x) P_x
    F = np.array([[np.trace(P[i] @ P[x] @ P[i] @ P[x]).real / 2 for i in range(4)] for x in range(4)]) / 2
    out = xiV.reshape((-1,) + (4,) * r)
    for ax in range(1, r + 1):
        out = np.moveaxis(np.tensordot(out, F, axes=([ax], [1])), -1, ax)
    return out.reshape(-1, 4 ** r)


def check_fixed(u, xi, r):
    arr = np.multiply.outer(xi.reshape((4,) * r), np.eye(4))      # (J..., a, a')
    for ax in range(r - 1, -1, -1):
        arr = np.moveaxis(arr, ax, 0)
        arr = np.einsum('ijab,j...bc->i...ac', u, arr)
        arr = np.moveaxis(arr, 0, ax)
    return np.abs(arr - np.multiply.outer(xi.reshape((4,) * r), np.eye(4))).max()


def check_move():
    """Test the odd change of interval in Section 6, without assuming a
    first difference at k=7 or 9. Compare all coefficients of the lists."""
    from cuts import lists
    phi = (1 + math.sqrt(5)) / 2
    u = magic(rot([0, 1, phi], 2 * math.pi / 5))
    chi = sum(u[i, i] for i in range(4))
    x, V = np.linalg.eigh(chi)
    Z = lists(u, V[:, -1], x[-1], 6)
    assert np.max(np.abs(u[0, 0] @ u[1, 1] - u[1, 1] @ u[0, 0])) > 1e-5

    def pairing(a, b):
        # Rows indexed by v, columns by w in cyclic order.
        right = Z[b].transpose(list(range(b - 1, -1, -1)) + [b])
        return (right.reshape(4 ** b, -1) @ Z[a].reshape(4 ** a, -1).conj().T
                ).reshape((4,) * (a + b))

    for p in (3, 4):
        before = pairing(p - 1, p + 2)   # i, v_0, j, w
        after = pairing(p + 1, p)        # v_0, j, w, i
        error = np.max(np.abs(before - np.moveaxis(after, -1, 0)))
        assert np.max(np.abs(before)) > 1e-5 and error < 1e-9
        print('k=%d: moved two letters, %d coefficients, max error %.3g'
              % (2 * p + 1, before.size, error))


if __name__ == '__main__':
    check_move()
    phi = (1 + math.sqrt(5)) / 2
    cyc = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    half = np.diag([1., -1., -1.])
    quarter = rot([0, 0, 1], math.pi / 2)
    five = rot([0, 1, phi], 2 * math.pi / 5)
    cases = [('A_4', closure([cyc, half]), 3), ('S_4', closure([cyc, quarter]), 4),
             ('A_5', closure([cyc, half, five]), 6)]
    which = sys.argv[1:] or ['A_4', 'S_4', 'A_5']
    for name, G, k in cases:
        if name not in which:
            continue
        N = 4
        fx = fixed_tensors(G, k)
        E, dB, dT = extra_vectors(fx, N, k)
        print('%s: |G|=%d  dim B(%d)=%d  dim TL=%d  dim E=%d' % (name, len(G), k, dB, dT, len(E)))
        for r in range(1, k):
            assert fixed_tensors(G, r).shape[0] == [1, 1, 2, 5, 14, 42, 132][r], 'earlier difference'
        xi = E[0]
        done = set()
        for g in G:
            u = magic(g)
            assert check_fixed(u, xi, k) < 1e-9
            chi = sum(u[t, t] for t in range(4))
            w, v = np.linalg.eigh(chi)
            for n in range(4):
                x = round(float(w[n]), 6)
                if 1e-6 < x < 4 - 1e-6 and x not in done:
                    done.add(x)
                    # generic eigenvector in the eigenspace
                    sel = np.abs(w - w[n]) < 1e-8
                    rng = np.random.default_rng(7)
                    zeta = v[:, sel] @ (rng.normal(size=sel.sum()) + 1j * rng.normal(size=sel.sum()))
                    zeta /= np.linalg.norm(zeta)
                    run('%s, tr g=%.3f' % (name, np.trace(g)), N, k, xi.reshape((N,) * k), u, zeta, w[n])
