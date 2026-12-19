"""Numerical checks of the four-point example. Python 3 and NumPy only."""
from itertools import product
from math import comb
import numpy as np


def rotations():
    """Each oriented edge determines the image of a fixed oriented edge."""
    phi = (1 + np.sqrt(5)) / 2
    v = np.array([np.roll([0, s, t*phi], j)
                  for j in range(3) for s, t in product((-1, 1), repeat=2)])
    a, b = np.where(np.isclose(np.linalg.norm(v[:, None] - v, axis=2), 2))
    frames = np.stack((v[a], v[b], np.cross(v[a], v[b])), axis=2)
    g = frames @ np.linalg.inv(frames[0])
    assert len(g) == len(np.unique(g.round(10), axis=0)) == 60
    assert np.allclose(g @ g.transpose(0, 2, 1), np.eye(3))
    assert np.allclose(np.linalg.det(g), 1)
    dist = np.linalg.norm((g @ v.T).transpose(0, 2, 1)[:, :, None] - v, axis=3)
    assert np.allclose(dist.min(axis=2), 0)
    return g


def magic(g, pauli):
    """Conjugate 1 + (g_ij P_i tensor P_j^T) by the normalized Walsh matrix."""
    h = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    basis = np.array([[np.kron(a, b.T) for b in pauli] for a in pauli])
    u = (np.eye(4) + np.einsum("ai,gij,bj,ijxy->gabxy", h, g, h, basis)) / 4
    assert np.allclose(u, u.conj().swapaxes(-2, -1))
    assert np.allclose(u @ u, u)
    assert np.all(np.linalg.matrix_rank(u, tol=1e-10) == 1)
    assert all(np.allclose(u.sum(axis=j), np.eye(4)) for j in (1, 2))
    chi = np.trace(u, axis1=1, axis2=2)
    return [np.trace(np.linalg.matrix_power(chi, r), axis1=1, axis2=2).mean()/4
            for r in range(1, 7)]


def ranks(g, pauli):
    """Average tensor powers in the Walsh basis, grouped by nontrivial slots."""
    # The normalized matrix trace of each Pauli word weights its row.
    # The opposite factor gives its complex conjugate on the columns.
    words = np.eye(2)[None]
    ranks3 = [1]
    result = []
    for r in range(1, 7):
        words = (words[:, None] @ pauli).reshape(-1, 2, 2)
        d = np.trace(words, axis1=1, axis2=2) / 2
        avg = np.zeros((3**r, 3**r))
        for a in g:
            t = a
            for _ in range(r-1):
                t = np.kron(t, a)
            avg += t / len(g)
        mask = np.abs(d) > 0.5
        assert np.allclose(avg[~mask], 0) and np.allclose(avg[:, ~mask], 0)
        p = avg[np.ix_(mask, mask)] * np.outer(d[mask], d[mask].conj())
        assert np.allclose(p, p.conj().T) and np.allclose(p @ p, p)
        ranks3.append(round(p.trace().real))
        result.append(sum(comb(r, j)*x for j, x in enumerate(ranks3)))
    return result


if __name__ == "__main__":
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    g = rotations()
    moments = magic(g, pauli)
    fixed = ranks(g, pauli)
    assert np.allclose(moments, fixed, rtol=0, atol=1e-10)
    assert fixed == [1, 2, 5, 14, 42, 133]
    print("60 rotations, 960 rank-one projections, moments and ranks:", fixed)
