"""Independent checks for Exotic quantum permutations killed with bow and arrow.

Run python3 check.py. Section 7 bounds use rigorous interval arithmetic
(mpmath). The noncommuting magic-unitary tests are numerical (NumPy).
These are supplementary tests. The proof does not require the script.
"""
from mpmath import iv
import numpy as np


def quantum(t, j):
    a, b = 0, 1
    for _ in range(j):
        a, b = b, t*b-a
    return a


def compare(n, x, bounds):
    delta, y = iv.sqrt(n), iv.sqrt(x)
    q = (delta + iv.sqrt(n-4))/2
    Q = q*q
    c = quantum(delta, 7)/q**6
    h = iv.mpf(1)
    for s in range(1, 4):
        h *= quantum(delta, 2*s)/quantum(delta, 2*s-1)
        h *= 1-x/(q**s+q**(-s))**2
    g = h/((n-x)*q**3)
    for k in (7, 8):
        D = quantum(delta, k)
        E = quantum(delta, k+2)
        direct = ((quantum(y, k)/D-quantum(y, k+2)/E)/(n-x))**2/(1/D-1/E)
        total = sum(quantum(delta, j)*quantum(y, j) for j in range(k, 0, -2))
        A = total**2/(D*E*(q**(k+1)+q**(-k-1)))
        assert 0 in A-direct
        upper = g*g/c*(Q+2*x*Q/(Q-1) if k == 7 else x*q*(2*Q+1)/(Q-1))
        lo, hi = bounds[k-7]
        assert A > iv.mpf(lo)/1000 > iv.mpf(hi)/1000 > upper
        print("N=%d k=%d  A=%.9f  upper=%.9f" % (n, k, float(A.mid), float(upper.mid)))


def projected_test(u, degree):
    # Build the ordered positive list using just the entries of u.
    n, _, d, _ = u.shape
    delta = np.sqrt(n)
    chi = sum(u[i, i] for i in range(n))
    w, V = np.linalg.eigh(chi)
    x, zeta = w[-1], V[:, -1]
    assert 4 < x < n
    D = [quantum(delta, j) for j in range(2*degree+2)]
    q = (delta+np.sqrt(n-4))/2

    def e(v, j):
        # e_j is cap followed by insertion, indexed from 1.
        t = (j-1)//2
        if j % 2:
            return np.broadcast_to(v.sum(t, keepdims=True)/delta, v.shape)
        shape = [1]*v.ndim
        shape[t:t+2] = [n, n]
        return delta*v*np.eye(n).reshape(shape)

    def jw(v, end):
        # Project onto the common cap kernel on strands 1,...,end.
        if end <= 1:
            return v
        a = jw(v, end-1)
        return a-(D[end-1]/D[end])*jw(e(a, end-1), end-1)

    lists = [zeta, np.array([u[i, i]@zeta for i in range(n)])*np.sqrt(delta/x)]
    for s in range(2, degree+1):
        a = np.einsum('ijab,...b->i...ja', u, lists[s-2])
        lists.append(a)
    h = 1
    err = 0
    for s in range(1, degree+1):
        p = jw(lists[s], 2*s)
        h *= (D[2*s]/D[2*s-1])*(1-x/(q**s+q**(-s))**2)
        actual = np.vdot(p, p).real
        err = max(err, abs(actual-h)/h)
        assert np.isclose(actual, h, atol=1e-10, rtol=1e-10)
    print("N=%d x=%.5f  degrees 1 through %d  max relative error %.2g" % (n, x, degree, err))


def main():
    iv.dps = 35
    compare(5, iv.mpf(9)/2, [(3034, 133), (3836, 217)])
    compare(6, iv.mpf(9)/2, [(457, 235), (481, 395)])
    compare(7, iv.mpf(5), [(392, 244), (470, 428)])

    # A transposition, and two noncommuting two-by-two blocks at x=9/2.
    projected_test(np.eye(7)[[1, 0, 2, 3, 4, 5, 6], :, None, None], 5)
    u = np.zeros((6, 6, 2, 2))
    for i, t in [(0, 1.), (2, .25)]:
        v = np.array([t, np.sqrt(1-t*t)])
        p = np.outer(v, v)
        u[i, i] = u[i+1, i+1] = p
        u[i, i+1] = u[i+1, i] = np.eye(2)-p
    u[4, 4] = u[5, 5] = np.eye(2)
    projected_test(u, 5)


if __name__ == "__main__":
    main()
