# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Four

**Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu**

Preprint · December 13, 2026 · Version 1.0.0 · [Repository](https://github.com/zxcipo753/carlsson-conjecture-mod-p-toral-rank-four) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$. The [manuscript](main.tex) proves three rank-four bounds.

- **Theorem A.** Let $S=k[t_1,t_2,t_3,t_4]$ with $|t_i|=2$ and $\operatorname{char} k\ne2$. A minimal nonnegatively graded finite free differential $S$-module with finite nonzero cohomology has rank at least $16$ if a binary $S$-linear chain map induces a product with a two-sided unit in degree zero. It suffices that the average of the two actions of a degree-zero cycle be invertible modulo $(t_1,t_2,t_3,t_4)$. Neither homotopy associativity nor homotopy commutativity is assumed. The Koszul module attains equality.
- **Theorem B.** For a continuous action of $T=(S^1)^4$ on a nonempty space $X$, finiteness of $b_k(ET\times_T X)$ implies $b_k(X)\ge16$ in characteristic different from two. The same inequality holds for the homotopy fiber of a map $E\to BT$ from a nonempty space with $b_k(E)<\infty$. For almost free actions on nonempty finite CW complexes the mod-$p$ inequality holds at **every prime**, including isotropy primes, by [the rational rank-four theorem](https://doi.org/10.5281/zenodo.25132063) and the universal coefficient theorem.
- **Theorem C.** For a free continuous action of $G=(\mathbb Z/p)^4$ on a nonempty finite CW complex $X$, one has $b_{\mathbb F_p}(X)\ge16$ for **every prime $p\ge17$**, without a restriction on dimension or on the action on cohomology. For any odd prime the bound also holds if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_p G$ and

$$
l=\sum_d\min\{a\ge0:J^a H^d(X;\mathbb F_p)=0\}.
$$

The unrestricted cases $p=3,5,7,11,13$ remain open here. Since $l\ge5$, the length test alone covers none of them. Section 18 gives a separate criterion for all odd primes. If the four coordinate classes in $H^1(X/G;\mathbb F_p)$ lift modulo $p^2$ and have nonzero product modulo $p$, transfer detects an exterior algebra on four generators upstairs.

For nonacyclic bounded finite free $\mathbb F_p G$-complexes, Sections 20 and 22 give $N\ge\max\{6,\min\{12,p+1\}\}$ for the total cohomology dimension, and $N\ge12$ when $l<p$. The rank-sixteen conclusion for general complexes without multiplication remains unresolved by these arguments.

## Guide to the proof

Part I uses a determinant pairing on punctured affine four-space. Reduction modulo high powers of the variables determines the adjoint on the unit. The resulting cyclicity and four equations force a Tor algebra of dimension $32$ under a putative rank deficit. Part II constructs the torus model on singular cochains and transfers the cup product to a minimal free module.

In Part III, Sections 9–13 give the shorter proof for $p\ge37$. Sections 14–17 reach $p\ge17$ by comparing the two inputs on a common resolution before transferring the remaining Hom differential. Part IV gives the additional bounds and examples. Section 20 explains why the rational theorem cannot prove the finite-group result. Section 21 exhibits the repeated Massey product that obstructs replacing group cochains by their cohomology algebra in general.

## Reproducing the finite calculations

The [companion script](verify_carlsson_modp_r4.py) uses Python 3.9 or later and the standard library. Run it from the repository root.

```sh
python3 -I -B -W error verify_carlsson_modp_r4.py
```

The default run compares the canonical JSON bytes from two calculation paths before hashing. Either path can be run separately with `--mode primary` or `--mode independent`. The expected output is

```text
PASS sha256=08784ce983aa41a5a91a7f44847c933338871afa472c8d01a671ab799fae5398 controls=57 lists=4468
```

- In Example 1.3 the first two pages have dimensions $384$ and $244$. The abutment has dimension $224$ at $3$ and $220$ at $5,7,11$.
- The finite tests include the two product examples, Čech supports, residue and power pairings, symplectic planes, monomial socles, shuffle signs, cyclic transfer, carry cocycles, lens spaces and the deformed diagonal.
- For all 4,468 balanced parity lists of length at most 14 with at least five runs, the maximal path lengths with zero, one and two allowed parity changes are $6,11,12$. The maximum weighted cost is $22$. The script includes 57 named negative controls.

The two paths share test instances, assertions and serialization. The general bundle arguments, the marked tensor comparison and the transfer of the unit are proved in the manuscript. The script checks finite instances of the formulas.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
