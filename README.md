# Exotic quantum permutations killed with bow and arrow

**Banica and GPT** (December 2026)

[Read the paper](093.pdf) (22 pages) or [download the LaTeX source](093.tex).

Can we fit a quantum group strictly between the classical permutation group $S_N$ and Wang's quantum permutation group $S_N^+$?

J.P. McCarthy proved that the answer is no. We give a simplified proof of the maximality conjecture using only tools available by October 1999. The first three pages tell [the story of the conjecture](093.pdf#page=1) and show how [McCarthy's proof](093.pdf#page=2) and [our proof](093.pdf#page=3) work.

## 132 or 133?

Take the fundamental character $\chi=u_{11}+\ldots+u_{NN}$. For a classical permutation it counts the fixed points. In the quantum case its Haar moments count dimensions of fixed vector spaces.

Here is what happens on four points.

| Group | First moment | Second | Third | Fourth | Fifth | Sixth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $S_4^+$ | 1 | 2 | 5 | 14 | 42 | 132 |
| [Icosahedral example](093.pdf#page=20) | 1 | 2 | 5 | 14 | 42 | 133 |

The second row comes from a proper quantum subgroup of $S_4^+$. So the first five moments can agree, and the sixth can miss by just one. What if the sixth is also 132?

[Theorem 9.3](093.pdf#page=19) says that the first six Catalan moments force $G=S_N^+$ for $N=4,5,6$, even without assuming that $G$ contains $S_N$.

## Where does the classical group come in?

Suppose $S_N\subsetneq G\subset S_N^+$. First we use $S_N$ to get the six moments in every dimension. The last case to rule out is a projection of rank 11 at $N=5$. Two reflections in a plane give the possible squared overlaps $1/4$ and $3/4$, while the trace computation gives $11/20$.

For $N\geq7$ we need just one more classical permutation. A transposition fixes $N-2$ points, so $N-2$ belongs to the universal spectrum of $\chi$. Together with the six moments this gives $G=S_N^+$.

| Where | Argument |
| --- | --- |
| [Sections 1-3](093.pdf#page=4) | Fixed tensors, the rank calculation and the [two reflections](093.pdf#page=9). |
| [Sections 4-6](093.pdf#page=9) | Cut the same tensor [in two different ways](093.pdf#page=13) and compare the resulting matrices. |
| [Section 7](093.pdf#page=15) | The comparison improves along each parity, leaving just degrees 7 and 8 to check. |
| [Sections 8-9](093.pdf#page=16) | The first fork in the principal graphs, the spectral endpoint and [maximality](093.pdf#page=19). |
| [Section 10](093.pdf#page=19) | The icosahedral example and consequences for quantum subgroups and Hopf images. |

## Checking the calculations

The proof is independent of the programs. The seven Python scripts use NumPy and mpmath. From the directory containing the scripts, run

~~~sh
python3 -m pip install numpy mpmath
python3 branching.py
python3 check.py
python3 icosahedron.py
python3 cuts.py
python3 pauli.py
python3 small.py
python3 comparison.py
~~~

To reproduce the second row of the table, run just `python3 icosahedron.py`. It constructs the 60 rotations and checks the moments against the fixed space dimensions. The accompanying `README.txt` describes all seven programs, including the independent checks by Claude.

