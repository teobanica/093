Supplementary checks for Exotic quantum permutations killed with bow and arrow

Run from the code directory with Python 3.8 or later, mpmath and NumPy installed.

    python3 branching.py
    python3 check.py
    python3 icosahedron.py

The scripts are optional. No proof depends on these checks.

branching.py
  * Enumerates the integer rank equation of Proposition 2.3 for
    4 <= N <= 1000 and checks the only exception is N=5, d=11.
    The general proof is symbolic in the paper.
  * Independently constructs K, F_6 and the stabilizer projection E_U
    from their matrix constraints, using numerical linear algebra.
    For 4 <= N <= 7 it checks the scalar diagonal blocks and computes
    the U,V,W overlaps using central character projections of S_N.
  * Checks the S_3 angles of Theorem 3.2, the first-fork estimates
    of Proposition 8.3, the free character Gram matrix and the endpoint
    polynomial of Proposition 9.1 by exact arithmetic.
  * Tests the quadratic obstruction of Lemma 8.2 at both ends of
    its dimension interval for 5 <= N <= 50 and 3 <= k <= 32.

check.py
  * Verifies all six inequalities in the table of Section 7 by interval
    arithmetic and compares two expressions for the normalized difference.
  * Constructs the Jones-Wenzl projections directly on positive spin
    spaces in degrees 1 through 5. It compares their projected squared
    lengths with Proposition 5.1 at a transposition on 7 letters and for
    two noncommuting projections on 6 letters, where x = 9/2.
    This last test is numerical.

icosahedron.py
  * Builds all 60 rotations of the icosahedron and the Pauli model of
    Proposition 10.1 in the Fourier basis. Tests the 960 projections,
    the row and column sums and the first six character moments.
  * Independently computes the fixed space ranks from the rotation
    averages and the Pauli phases. Both computations are numerical.

Independent checks by Claude, included with the revised paper

    python3 cuts.py
    python3 pauli.py
    python3 small.py
    python3 comparison.py

Keep the four files together. The last three programs run independently
of each other. Both pauli.py and small.py import functions from cuts.py,
and small.py also imports pauli.py. The comparison can take several minutes.

cuts.py
  * Reconstructs the first extra tensors and the two cuts in Sections 4-6
    for S_5, AGL(1,5) and GL(3,2). These examples have k=3 or 4.
  * The pairing test has been updated for Section 6. With the words w,v
    in cyclic order, the column of T is reverse(w) and its row is v.
    The code checks every coefficient of the trace against the scalar
    product of Z_b(reverse(v)) with Z_p(w), then tests the sum and the
    block bounds. The tolerance for the kernel test is 1e-9.
  * For comparison it also prints the sum without the output reversal.
    At a 3-cycle in S_5 this gives 0.136552899 instead of 0.079056942.
    The difference is intentional and is checked by an assertion.

pauli.py
  * Runs the same calculations for noncommuting Pauli models over the
    tetrahedral, octahedral and icosahedral groups at k=3,4,6. It verifies
    invariance directly on the extra fixed vector in each case.
  * The added test of the two-letter move in the odd case uses a
    noncommuting Pauli matrix model. It compares all 16384 coefficients
    for k=7 and all 262144 for k=9. This part tests the list identity
    itself and needs no first difference at either degree.

small.py
  * Checks the diagonal blocks in an example with F_6 of dimension 4+3.
    At N=5 it computes the two overlaps 1/4 and 3/4 in Theorem 3.2.
    It also checks the inequalities of Lemma 8.2 at 200-digit precision.

comparison.py
  * Recomputes the table of Section 7 and samples the bounds in Sections
    6 and 7 with 60-digit arithmetic, including N up to 1000000. It tests
    monotonicity in k and x on finite grids.

The low-degree examples check the identities and estimates where the first
difference can actually occur. They are outside the k >= 7 contradiction
argument. The scripts do not provide a proof for arbitrary N or k.
