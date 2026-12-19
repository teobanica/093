"""Independent small-degree and rank checks. Python 3 and NumPy only."""
from fractions import Fraction
from itertools import permutations, product
from math import factorial
import numpy as np


def ranks(n):
    """Enumerate possible ranks after removing U, using integer arithmetic."""
    m = n-1
    H = m*m-m-1
    v = (m+1)*(m-2)//2 if n >= 5 else 0
    w = m*(m-1)//2
    ell = max(0, (m+1)*m*(m-4)//6)
    s = (m+1)*(m-1)*(m-3)//3
    r = m*(m-1)*(m-2)//6
    assert m+v+w+ell+2*s+r == n**3-5*n**2+6*n-1
    possible = set()
    for b, c, i, j, k in product(range(2), range(2), range(2), range(3), range(2)):
        if (b and not v) or (i and not ell) or (j and not s):
            continue
        d = b*v+c*w+i*ell+j*s+k*r
        if d and 2*d*(m-1) == H*(m*(m-3)*b+(m-1)*(m-2)*c):
            possible.add((d, b, c, i, j, k))
    assert possible == ({(11, 0, 1, 0, 1, 0)} if n == 5 else set())


def basis(n, forbidden):
    """Orthogonal projection on zero-sum arrays with given forbidden cells."""
    cells = [(i, j) for i in range(n) for j in range(n)
             if i != j and not forbidden(i, j)]
    A = np.zeros((2*n, len(cells)))
    for p, (i, j) in enumerate(cells):
        A[i, p] = A[n+j, p] = 1
    B = np.eye(len(cells))-np.linalg.pinv(A)@A
    out = np.zeros((n*n, n*n))
    inds = [i*n+j for i, j in cells]
    out[np.ix_(inds, inds)] = B
    return out


def matrices(n):
    """Build f6 and E_U independently from the row and column conditions."""
    m = n-1
    H, D = m*m-m-1, m*(m-2)
    K = np.zeros((n**3, n**3))
    EU = K.copy()
    for a in range(n):
        X = basis(n, lambda i, j: j == a)
        Y = basis(n, lambda i, j: i == a or j == a)
        K[a::n, a::n] = X
        EU[a::n, a::n] = X-Y
    S = K.reshape(n*n, n, n**3).sum(1)
    f = K-(H/(n*D))*(S.T@S)
    assert np.allclose(f@f, f)
    for a in range(n):
        assert np.allclose(f[a::n, a::n], (1-H/(n*D))*K[a::n, a::n])
    # Compute traces against central projections using fixed points of
    # permutations and transpositions in their disjoint cycle decompositions.
    T = f@EU
    dim = np.array([m, (m+1)*(m-2)//2, m*(m-1)//2])
    sums, mult = np.zeros(3), np.zeros(3)
    I = np.arange(n**3)
    for pi in permutations(range(n)):
        p = np.array(pi)
        x = (p == np.arange(n)).sum()
        y = ((p[p] == np.arange(n)).sum()-x)//2
        chars = np.array([x-1, x*(x-3)//2+y, (x-1)*(x-2)//2-y])
        J = (p[I//n**2]*n+p[I//n % n])*n+p[I % n]
        sums += chars*T[I, J].sum()
        mult += chars*f[I, J].sum()
    assert np.allclose(mult/factorial(n), [1, int(n != 4), 1])
    actual = dim*sums/factorial(n)
    expected = [m, H*m*(m-3)/(2*D), H*(m-1)*(m-2)/(2*D)]
    assert np.allclose(actual, expected)
    print("N=%d, overlaps U,V,W:" % n, actual)


def small():
    def dot(u, v):
        return sum(a*b for a, b in zip(u, v))
    def overlap(u, v):
        return Fraction(dot(u, v)**2, dot(u, u)*dot(v, v))
    lines = [overlap((1, 1, -2), v) for v in [(1, -2, 1), (1, 0, -1)]]
    assert lines == [Fraction(1, 4), Fraction(3, 4)]
    assert Fraction(11*2, 8*5) not in lines
    moments = [1, 1, 2, 5, 14, 42, 132]
    ps = [[1], [-1, 1], [1, -3, 1], [-1, 6, -5, 1]]
    for i, p in enumerate(ps):
        for j, q in enumerate(ps):
            assert sum(a*b*moments[k+l] for k, a in enumerate(p)
                       for l, b in enumerate(q)) == int(i == j)
    W = [13, -40, 24, -4]
    assert [sum(a*b for a, b in zip([1,-4,4,-4], col)) for col in
            zip(*(v+[0]*(4-len(v)) for v in ps))] == W
    assert (W[0], sum(W)) == (13, -7)
    assert sum(a*b*moments[i+j] for i,a in enumerate(W)
               for j,b in enumerate(W)) == 49
    print("S3 overlaps, character Gram matrix and endpoint polynomial passed")


def fork():
    """Exact bounds at the first fork and its children, Section 8."""
    x = Fraction(9, 2)
    def F(s):
        assert s < x
        return x/(x-s)
    ahead = Fraction(3, 2)
    assert F(ahead) == ahead
    back = F(F(0))
    assert back == Fraction(9, 7)
    budget = x-back
    assert budget == Fraction(45, 14)
    assert ahead+2 > budget and 4 > budget
    assert F(1+ahead)+1 == Fraction(13, 4) > budget
    assert ahead+F(2) == Fraction(33, 10) > budget
    assert 2*F(F(1+ahead)) == 4 > budget
    # Verify the quadratic is negative at both endpoints of the
    # dimension interval in Lemma 8.2, for sample N,k. Use rational
    # u=t/delta and v_k=[k-1]/(delta*[k]), with v_1=0.
    for n in range(5, 51):
        v = Fraction(0)
        for k in range(2, 33):
            v = 1/(n*(1-v))
            if k >= 3:
                lo, hi = (1-v)/2, 1-v-Fraction(1,n)
                assert lo <= hi
                for u in (lo, hi):
                    assert n*u*u-n*u+1 < 0
    print("First-fork bounds passed")


if __name__ == "__main__":
    for n in range(4, 1001):
        ranks(n)
    print("Rank enumeration passed for N=4,...,1000")
    for n in (4, 5, 6, 7):
        matrices(n)
    small()
    fork()
