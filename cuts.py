"""Run python3 cuts.py. Independent numerical tests of Sections 4-6 (Props 4.1, 5.1, 6.1, Lemma 5.2)
on honest examples: a quantum group G with first difference k, and a point x of
the spectrum of chi realized by a magic matrix u with a vector zeta.
Everything is rebuilt from the definitions in the paper."""
import itertools, math
import numpy as np

np.set_printoptions(linewidth=200, precision=6, suppress=True)


def qn(t, j):
    a, b = 0.0, 1.0
    for _ in range(j):
        a, b = b, t * b - a
    return a


# ---------- path spaces of the star graph --------------------------------
def letters(r, alpha):
    return [t for t in range(r + 1) if (t + alpha) % 2 == 1]


def apply_e(v, N, r, alpha, j):
    """Jones projection (unnormalized, e^2 = delta e) at the middle vertex v_j."""
    pos = letters(r, alpha)
    delta = math.sqrt(N)
    if (j + alpha) % 2 == 1:          # v_j is a leaf: sum it out and reinsert
        m = pos.index(j)
        return np.broadcast_to(v.sum(axis=m, keepdims=True) / delta, v.shape).copy()
    m = pos.index(j - 1)              # v_j centre: identify the two neighbours
    shape = [1] * v.ndim
    shape[m] = shape[m + 1] = N
    return delta * v * np.eye(N).reshape(shape)


def e_mat(N, r, alpha, j):
    n = len(letters(r, alpha))
    dim = N ** n
    v = np.eye(dim).reshape((N,) * n + (dim,))
    return apply_e(v, N, r, alpha, j).reshape(dim, dim)


def jw(N, r, alpha, s0, ln):
    """Jones-Wenzl projection on strands s0+1..s0+ln of a path of length r."""
    n = len(letters(r, alpha))
    dim = N ** n
    delta = math.sqrt(N)
    f = np.eye(dim)
    for m in range(1, ln):
        E = e_mat(N, r, alpha, s0 + m)
        f = f - (qn(delta, m) / qn(delta, m + 1)) * f @ E @ f
    return f


def cap_middle(N, n):
    """c_n on the positive space of n letters (2n strands): N^(n-1) x N^n."""
    delta = math.sqrt(N)
    dim = N ** n
    v = np.eye(dim).reshape((N,) * n + (dim,))
    if n % 2 == 1:                    # sums out letter (n+1)/2
        m = (n - 1) // 2
        w = v.sum(axis=m) / math.sqrt(delta)
    else:                             # identifies letters n/2, n/2+1
        m = n // 2 - 1
        w = np.diagonal(v, axis1=m, axis2=m + 1)      # diag axis goes last
        w = np.moveaxis(w, -1, m) * math.sqrt(delta)
    return w.reshape(N ** (n - 1), dim)


# ---------- magic matrices -------------------------------------------------
def lists(u, zeta, x, nmax):
    """Z_n^+ for n = 0..nmax, shape (N,)*n + (m,)."""
    N = u.shape[0]
    delta = math.sqrt(N)
    Z = [zeta, np.array([u[a, a] @ zeta for a in range(N)]) * math.sqrt(delta / x)]
    for n in range(2, nmax + 1):
        Z.append(np.einsum('abxy,...y->a...bx', u, Z[n - 2]))
    return Z


def moments_matrix(u, zeta, n):
    """M[w,w'] = < u_{w1 w1'} ... u_{wn wn'} zeta , zeta >."""
    N = u.shape[0]
    arr = zeta
    for _ in range(n):
        arr = np.einsum('ijab,...b->ij...a', u, arr)
    M = arr @ zeta.conj()
    # axes are (i1,j1,i2,j2,...); bring to (i1..in, j1..jn)
    M = M.transpose(list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2)))
    return M.reshape(N ** n, N ** n)


# ---------- the test ---------------------------------------------------------
def run(name, N, k, xi, u, zeta, x, verbose=True):
    """xi: unit vector of E(k) as an array (N,)*k in cyclic order."""
    delta, y = math.sqrt(N), math.sqrt(x)
    br = lambda j: qn(delta, j)
    p = k // 2
    b = k + 1 - p
    al, be = p % 2, b % 2
    s = al + be
    i = (k + 1 - s) // 2
    j = (k - 1 - s) // 2
    n_out, n_in = i + s, j + s
    out = {}
    # X: words (a,J,b) -> (a,I,b), X_ab(I,J) = delta^{s/2} xi(a,I,b,Jrev)
    X = np.zeros((N,) * n_out + (N,) * n_in, dtype=complex)
    for w in itertools.product(range(N), repeat=k):
        a = w[:al]
        I = w[al:al + i]
        d = w[al + i:al + i + be]
        Jr = w[al + i + be:]
        X[a + I + d + a + Jr[::-1] + d] = delta ** (s / 2) * xi[w]
    X = X.reshape(N ** n_out, N ** n_in)
    f_in = jw(N, k - 1, al, 0, k - 1)
    f_out = jw(N, k + 1, al, 0, k + 1)
    tr = lambda T: np.trace(T) / delta ** s
    out['tr f_{k-1} - [k]'] = abs(tr(f_in) - br(k))
    out['tr f_{k+1} - [k+2]'] = abs(tr(f_out) - br(k + 2))
    out['X*X - f/[k]'] = np.abs(X.conj().T @ X - f_in / br(k)).max()
    D = X @ X.conj().T - f_out / br(k + 2)
    C = 1 / br(k) - 1 / br(k + 2)
    out['|D|^2 - C'] = abs(tr(D @ D.conj().T) - C)
    # Phi
    M = moments_matrix(u, zeta, n_out)
    Phi = (D.T * M).sum() / y ** s            # sum_{w,w'} D[w',w] M[w,w']
    Phi_pred = qn(y, k) / br(k) - qn(y, k + 2) / br(k + 2)
    out['Phi - Prop4.1'] = abs(Phi - Phi_pred)
    out['Phi'] = Phi_pred
    # Phi(1)=y^r, Phi(f)=[r+1]_y
    out['Phi(1)-y^(k+1)'] = abs(np.trace(M) / y ** s - y ** (k + 1))
    out['Phi(f)-[k+2]_y'] = abs((f_out.T * M).sum() / y ** s - qn(y, k + 2))
    # cyclic tensor of D, axes (a, I, d, Jrev)
    Dt = D.reshape((N,) * (2 * n_out))
    Mt = M.reshape(Dt.shape)
    kernel = np.empty((N,) * (k + 1), dtype=complex)
    t = np.zeros((N,) * (k + 1), dtype=complex)
    for w in itertools.product(range(N), repeat=k + 1):
        a = w[:al]
        I = w[al:al + i]
        d = w[al + i:al + i + be]
        Jr = w[al + i + be:]
        t[w] = Dt[a + I + d + a + Jr[::-1] + d] / delta ** (s / 2)
        # Coefficient of t[w] in the trace definition, independently of D.
        kernel[w] = (math.sqrt(delta) / y) ** s * Mt[a + Jr[::-1] + d + a + I + d]
    nA = (p - al) // 2
    # cyclic order (a,A,B,d,B'rev,A'rev) -> (A'rev,a,A | B,d,B'rev)
    perm = list(range(k + 1 - nA, k + 1)) + list(range(0, k + 1 - nA))
    # T[v, reverse(w)] = t[w,v]. The axes of "perm" are in cyclic order.
    def planar(array):
        axes = perm[p:] + perm[:p][::-1]
        return array.transpose(axes).reshape(N ** b, N ** p)

    Tm = planar(t)
    Z = lists(u, zeta, x, b)
    Zp, Zb = Z[p], Z[b]

    def hat(L, n):
        return L.transpose(list(range(n - 1, -1, -1)) + [n]).reshape(N ** n, -1)

    # Linear in the first variable. In cyclic coordinates the left word is
    # already reversed by the input convention, leaving just the right reversal.
    Gm = hat(Zb, b) @ hat(Zp, p).conj().T
    out['trace kernel max error'] = np.max(np.abs(Gm - planar(kernel)))
    out['Section 6 pairing'] = (Tm * Gm).sum()
    assert out['trace kernel max error'] < 1e-9
    assert abs(out['Section 6 pairing'] - Phi) < 1e-9
    assert out['Phi - Prop4.1'] < 1e-9

    # Negative control: omitting the reversal on the output vector.
    wrong = Zb.reshape(N ** b, -1) @ hat(Zp, p).conj().T
    out['without output reversal'] = (Tm * wrong).sum()
    if name.startswith('S_5 at') and x == 2:
        assert abs(Phi - out['without output reversal']) > 0.05

    # --- block structure, in planar input and output order --------------------
    fp, fb = jw(N, 2 * p, 0, 0, 2 * p), jw(N, 2 * b, 0, 0, 2 * b)

    def lower(n):
        ff = jw(N, 2 * n, 0, 0, n) @ jw(N, 2 * n, 0, n, n)
        c = cap_middle(N, n)
        J = ff @ c.T @ (jw(N, 2 * n - 2, 0, 0, 2 * n - 2) if n > 1 else np.eye(1))
        a_n = (qn(delta, n + 1) - qn(delta, n - 1)) / qn(delta, n)
        return J @ J.T / a_n, a_n, J

    Qp, ap, Jp = lower(p)
    Qb, ab, Jb = lower(b)
    out['Q^2-Q'] = max(np.abs(Qp @ Qp - Qp).max(), np.abs(Qb @ Qb - Qb).max())
    out['T not in (f+Q) (f+Q)'] = np.abs((fb + Qb) @ Tm @ (fp + Qp) - Tm).max()
    out['lower-lower'] = np.abs(Qb @ Tm @ Qp).max()
    Tplus, Tminus = Tm @ fp, Tm @ Qp
    tp2, tm2 = (np.abs(Tplus) ** 2).sum(), (np.abs(Tminus) ** 2).sum()
    out['t+^2+t-^2-C'] = abs(tp2 + tm2 - C)
    op = lambda A: np.linalg.norm(A, 2) ** 2
    # A missing lower block occurs at k=3. Check directly, without 0/0.
    out['lower block norm error'] = abs(op(Tminus) * br(2 * p - 1) - tm2)
    top_bound = (delta if k % 2 == 0 else 1) * tp2
    out['upper block norm excess'] = max(0, op(Tplus) * br(k) - top_bound)
    assert out['lower block norm error'] < 1e-9
    assert out['upper block norm excess'] < 1e-9
    out['T-^* T+'] = np.abs(Tminus.conj().T @ Tplus).max()
    # lists
    h = [1.0]
    for n in range(1, b + 1):
        L = qn(delta, n + 1) - qn(delta, n - 1)
        h.append(h[-1] * br(2 * n) / br(2 * n - 1) * (1 - x / L ** 2))
    Rn = lambda n: x * h[n - 1] * qn(delta, n) / (qn(delta, n + 1) - qn(delta, n - 1))
    nrm = lambda P, Zl, n: np.linalg.norm(P @ Zl.reshape(N ** n, -1)) ** 2
    out['h_p err'] = abs(nrm(fp, Zp, p) - h[p])
    out['h_b err'] = abs(nrm(fb, Zb, b) - h[b])
    out['R_p err'] = abs(nrm(Qp, Zp, p) - Rn(p))
    out['R_b err'] = abs(nrm(Qb, Zb, b) - Rn(b))
    # Contributions of the two input blocks in the corrected pairing.
    cp, cm = abs((Tplus * Gm).sum()), abs((Tminus * Gm).sum())
    if k % 2:
        upper = math.sqrt(tp2 * h[p] * (h[p + 2] + Rn(p + 2)) / br(k))
        lower = math.sqrt(tm2) * y / math.sqrt(ap) * math.sqrt(h[p + 1] * h[p] / br(k))
    else:
        upper = math.sqrt(op(Tplus) * h[p] * (h[b] + Rn(b)))
        lower = math.sqrt(op(Tminus) * Rn(p) * h[b])
    out['|Phi+|'] = cp
    out['upper bound for |Phi+|'] = upper
    out['|Phi-|'] = cm
    out['upper bound for |Phi-|'] = lower
    assert cp <= upper + 1e-9 and cm <= lower + 1e-9
    beta = abs(Phi) ** 2 / C
    if k % 2:
        bound = h[p] / br(k) * (h[p + 2] + Rn(p + 2) + x / ap * h[p + 1])
    else:
        bound = max(Rn(p) / br(k - 1), delta * h[p] / br(k)) * h[p + 1] + delta * h[p] / br(k) * Rn(p + 1)
    out['beta_k'] = beta
    out['bound Prop 6.1'] = bound
    assert beta <= bound + 1e-9
    for key in ('tr f_{k-1} - [k]', 'tr f_{k+1} - [k+2]', 'X*X - f/[k]',
                '|D|^2 - C', 'Phi(1)-y^(k+1)', 'Phi(f)-[k+2]_y', 'Q^2-Q',
                'T not in (f+Q) (f+Q)', 'lower-lower', 'T-^* T+',
                'h_p err', 'h_b err', 'R_p err', 'R_b err'):
        assert out[key] < 1e-9, (name, key, out[key])
    if verbose:
        print('==', name, ' N=%d k=%d x=%.4f  p=%d b=%d alpha=%d beta=%d' % (N, k, x, p, b, al, be))
        for key, val in out.items():
            print('   %-34s %s' % (key, np.round(val, 10)))
    return out


# ---------- examples ---------------------------------------------------------
def nc_partitions(k):
    def parts(s):
        if not s:
            yield []
            return
        first, rest = s[0], s[1:]
        for r in range(len(rest) + 1):
            for comb in itertools.combinations(rest, r):
                block = (first,) + comb
                others = [t for t in rest if t not in comb]
                for q in parts(others):
                    yield [block] + q

    def crossing(P):
        for A, B in itertools.combinations(P, 2):
            for a1, a2 in itertools.combinations(A, 2):
                for b1 in B:
                    for b2 in B:
                        if a1 < b1 < a2 < b2 or b1 < a1 < b2 < a2:
                            return True
        return False
    return [P for P in parts(list(range(k))) if not crossing(P)]


def tl_vectors(N, k):
    vs = []
    for P in nc_partitions(k):
        v = np.ones((N,) * k)
        for B in P:
            for a, c in zip(B, B[1:]):
                shape = [1] * k
                shape[a] = shape[c] = N
                v = v * np.eye(N).reshape(shape)
        vs.append(v.reshape(-1))
    return np.array(vs)


def extra_vectors(fixed, N, k):
    """Orthonormal basis of fixed (rows) minus TL(k)."""
    q, _ = np.linalg.qr(fixed.T)
    q = q[:, :np.linalg.matrix_rank(fixed, tol=1e-8)]
    tl = tl_vectors(N, k)
    assert np.abs(q @ (q.conj().T @ tl.T) - tl.T).max() < 1e-8, 'TL not inside fixed space'
    co = q.conj().T @ tl.T
    U, S, _ = np.linalg.svd(co, full_matrices=True)
    r = (S > 1e-8).sum()
    E = (q @ U[:, r:]).T
    return E, q.shape[1], r


def classical_fixed(gens, N, k):
    words = list(itertools.product(range(N), repeat=k))
    idx = {w: n for n, w in enumerate(words)}
    par = list(range(len(words)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for g in gens:
        for w in words:
            a, c = find(idx[w]), find(idx[tuple(g[t] for t in w)])
            if a != c:
                par[a] = c
    orb = {}
    for n in range(len(words)):
        orb.setdefault(find(n), []).append(n)
    F = np.zeros((len(orb), len(words)))
    for m, o in enumerate(orb.values()):
        F[m, o] = 1
    return F


def perm_magic(sig):
    N = len(sig)
    u = np.zeros((N, N, 1, 1))
    for jx in range(N):
        u[sig[jx], jx, 0, 0] = 1
    return u


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    # (a) S_5, k=4
    N, k = 5, 4
    gens = [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]
    E, dB, dT = extra_vectors(classical_fixed(gens, N, k), N, k)
    print('S_5: dim B(4)=%d, dim TL=%d' % (dB, dT))
    for sig in [(1, 0, 2, 3, 4), (1, 2, 0, 3, 4), (1, 2, 3, 0, 4)]:
        x = sum(sig[t] == t for t in range(N))
        run('S_5 at sigma=%s' % (sig,), N, k, E[0].reshape((N,) * k), perm_magic(sig), np.ones(1), x)
    # (b) AGL(1,5), k=3
    N, k = 5, 3
    gens = [tuple((t + 1) % 5 for t in range(5)), tuple((2 * t) % 5 for t in range(5))]
    E, dB, dT = extra_vectors(classical_fixed(gens, N, k), N, k)
    print('AGL(1,5): dim B(3)=%d, dim TL=%d' % (dB, dT))
    v = E.T @ rng.normal(size=len(E))
    v /= np.linalg.norm(v)
    run('AGL(1,5) at t->2t', N, k, v.reshape((N,) * k), perm_magic(gens[1]), np.ones(1), 1)
    # (c) GL(3,2) on 7 points, k=3
    N, k = 7, 3
    pts = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    def act(Mx):
        return tuple(pts.index(tuple(int(sum(Mx[r][c] * pt[c] for c in range(3)) % 2) for r in range(3))) for pt in pts)
    g1 = act([[1, 1, 0], [0, 1, 0], [0, 0, 1]])       # involution, 3 fixed points
    g2 = act([[0, 0, 1], [1, 0, 0], [0, 1, 0]])       # order 3, 1 fixed point
    g3 = act([[0, 0, 1], [1, 0, 1], [0, 1, 0]])       # order 7
    E, dB, dT = extra_vectors(classical_fixed([g1, g2, g3], N, k), N, k)
    print('GL(3,2): dim B(3)=%d, dim TL=%d' % (dB, dT))
    for g in (g1, g2):
        x = sum(g[t] == t for t in range(N))
        run('GL(3,2) at %s' % (g,), N, k, E[0].reshape((N,) * k), perm_magic(g), np.ones(1), x)
