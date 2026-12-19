"""Independent recomputation of Section 7 (Theorem 7.1), high precision."""
from mpmath import mp, mpf, sqrt
mp.dps = 60


def qn(t, j):
    a, b = mpf(0), mpf(1)
    for _ in range(j):
        a, b = b, t * b - a
    return a


class Data:
    def __init__(s, N, x):
        s.N, s.x = mpf(N), mpf(x)
        s.d, s.y = sqrt(s.N), sqrt(s.x)
        s.q = (s.d + sqrt(s.N - 4)) / 2
        s.Q = s.q ** 2
        s.z = s.N - s.x
        s.h = [mpf(1)]
        for n in range(1, 60):
            L = s.q ** n + s.q ** (-n)
            s.h.append(s.h[-1] * qn(s.d, 2 * n) / qn(s.d, 2 * n - 1) * (1 - s.x / L ** 2))

    def br(s, j): return qn(s.d, j)
    def a(s, n): return (s.q ** n + s.q ** (-n)) / s.br(n)
    def R(s, n): return s.x * s.h[n - 1] / s.a(n)

    def A(s, k):            # beta_k / z^2 from Prop 4.1
        Phi = qn(s.y, k) / s.br(k) - qn(s.y, k + 2) / s.br(k + 2)
        C = 1 / s.br(k) - 1 / s.br(k + 2)
        return Phi ** 2 / C / s.z ** 2

    def A_sum(s, k):
        tot = sum(s.br(j) * qn(s.y, j) for j in range(k, 0, -2))
        return tot ** 2 / (s.br(k) * s.br(k + 2) * (s.q ** (k + 1) + s.q ** (-k - 1)))

    def exact61(s, k):      # right side of Prop 6.1, divided by z^2
        p = k // 2
        if k % 2:
            v = s.h[p] / s.br(k) * (s.h[p + 2] + s.R(p + 2) + s.x / s.a(p) * s.h[p + 1])
        else:
            v = max(s.R(p) / s.br(k - 1), s.d * s.h[p] / s.br(k)) * s.h[p + 1] + s.d * s.h[p] / s.br(k) * s.R(p + 1)
        return v / s.z ** 2

    def g(s): return s.h[3] / (s.z * s.q ** 3)

    def g_paper(s):
        N, x, Q, q = s.N, s.x, s.Q, s.q
        return ((N - 2) ** 2 - x) / ((N - 1) * (N - 2) * Q) * s.br(6) / (q * s.br(5)) * (1 - x / (N * (N - 3) ** 2))

    def simple(s, k):       # the k-independent bound of the paper
        c = s.br(7) / s.q ** 6
        Q, q, x, g = s.Q, s.q, s.x, s.g()
        return g * g / c * (Q + 2 * x * Q / (Q - 1) if k % 2 else x * q * (2 * Q + 1) / (Q - 1))


print('--- table of Section 7')
for N, x in [(5, mpf(9) / 2), (6, mpf(9) / 2), (7, 5)]:
    D = Data(N, x)
    assert abs(D.A(7) - D.A_sum(7)) < mpf(10) ** -40 and abs(D.g() - D.g_paper()) < mpf(10) ** -40
    print('N=%d x=%s  A7=%.6f odd=%.6f | A8=%.6f even=%.6f | g=%.6f | exact Prop 6.1: %.6f %.6f'
          % (N, x, D.A(7), D.simple(7), D.A(8), D.simple(8), D.g(), D.exact61(7), D.exact61(8)))

print('--- full range of x and k, N = 5..7 (grid), then N >= 8')
worst = {}


def scan(N, xs, kmax=41):
    for x in xs:
        D = Data(N, x)
        gprev = None
        for k in range(7, kmax):
            Ak, sb, ex = D.A(k), D.simple(k), D.exact61(k)
            assert abs(Ak - D.A_sum(k)) < mpf(10) ** -30 * max(1, Ak)
            assert ex <= sb * (1 + mpf(10) ** -30), ('substitution fails', N, x, k)
            assert Ak > sb, ('comparison fails', N, x, k, Ak, sb)
            assert D.A(k + 2) > Ak, ('monotonicity in k fails', N, x, k)
            key = (N, k % 2)
            r = Ak / sb
            if key not in worst or r < worst[key][0]:
                worst[key] = (r, float(x), k)


M = 200
for N, lo in [(5, mpf(9) / 2), (6, mpf(9) / 2), (7, mpf(5))]:
    scan(N, [lo + (N - lo) * mpf(t) / M for t in range(M)])
for N in list(range(8, 200)) + [250, 500, 1000, 5000, 10 ** 4, 10 ** 6]:
    lo = mpf(N - 2)
    scan(N, [lo + 2 * mpf(t) / 20 for t in range(20)], kmax=25)
for key in sorted(worst):
    if key[0] in (5, 6, 7, 8, 9, 199, 10 ** 6):
        print('N=%d parity %d: smallest A_k/bound = %.4f at x=%.4f, k=%d' % (key[0], key[1], *worst[key]))
print('smallest ratio over all N>=8 scanned:', min((float(v[0]), k) for k, v in worst.items() if k[0] >= 8))

print('--- monotonicity in x: g decreasing, A_k/x increasing')
for N, lo in [(5, 4.5), (6, 4.5), (7, 5), (8, 6), (30, 28)]:
    prev = None
    for t in range(101):
        x = mpf(lo) + (N - mpf(lo)) * t / 101
        D = Data(N, x)
        cur = (D.g(), [D.A(k) / x for k in range(7, 20)])
        if prev:
            assert cur[0] < prev[0] and all(c > p for c, p in zip(cur[1], prev[1]))
        prev = cur
print('ok')

print('--- claims for N >= 8 at x = N-2')
for N in [8, 9, 10, 20, 100, 10 ** 4]:
    D = Data(N, N - 2)
    R = ((D.x - 2) + sqrt((D.x - 2) ** 2 - 4)) / 2
    print('N=%d  g*N=%.4f  odd*N=%.4f (<3.42)  even*sqrtN=%.4f (<2.63)  R/Q=%.4f  A7=%.4f (>.69)  A8=%.4f (>1)  Q=%.3f'
          % (N, D.g() * N, D.simple(7) * N, D.simple(8) * sqrt(mpf(N)), R / D.Q, D.A(7), D.A(8), D.Q))
