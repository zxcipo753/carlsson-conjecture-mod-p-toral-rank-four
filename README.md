# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Four

**Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485), corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))

Preprint · December 13, 2026 · Version 3.1.0 · [Repository](https://github.com/zxcipo753/carlsson-conjecture-mod-p-toral-rank-four) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$. The [paper](main.pdf) ([LaTeX source](main.tex)) proves **Carlsson's conjecture in rank four for every odd prime**. Together with [VandeBogert's characteristic-two theorem](https://arxiv.org/abs/2607.22844v3), this gives the following sharp bound for **every prime** $p$.

If $(\mathbb Z/p)^4$ acts freely and continuously on a nonempty finite CW complex $X$, then

$$
b_{\mathbb F_p}(X)\ge 16.
$$

Theorem C imposes no dimension bound and assumes neither triviality of the action on cohomology, formality, nor Poincaré duality. A product of four odd spheres with coordinatewise scalar rotations attains equality.

- **Theorem A.** Let $S=k[t_1,t_2,t_3,t_4]$ with $|t_i|=2$ and $\operatorname{char} k\ne2$. A minimal nonnegatively graded finite free differential $S$-module with finite nonzero cohomology has rank at least $16$ if a binary $S$-linear chain map induces a product with a two-sided unit in degree zero. It suffices that the average of the two actions of a degree-zero cycle be invertible modulo $(t_1,t_2,t_3,t_4)$. Neither homotopy associativity nor homotopy commutativity is assumed. The Koszul module attains equality.
- **Theorem B.** For a continuous action of $T=(S^1)^4$ on a nonempty space $X$, finiteness of $b_k(ET\times_T X)$ implies $b_k(X)\ge16$ in characteristic different from two. The same inequality holds for the homotopy fiber of a map $E\to BT$ from a nonempty space with $b_k(E)<\infty$. For almost free actions on nonempty finite CW complexes the mod-$p$ inequality holds at **every prime**, including isotropy primes, by [the rational rank-four theorem](https://doi.org/10.5281/zenodo.25132063) and the universal coefficient theorem.

## Guide to the proof

Parts I and II prove Theorems A and B. A determinant pairing on punctured affine four-space and an adjoint calculation over high powers of the variables give the algebraic estimate. A polynomial model for singular cochains applies it to the torus.

Parts III and IV study transfer from a resolution of the elementary abelian group. Proposition 12.1 gives a sufficient condition $3l-2<p$ for transferring a binary chain map, where $l$ is the sum of the Loewy lengths of the cohomology groups. Theorem C has no length hypothesis. For $G=(\mathbb Z/p)^4$ and nonacyclic bounded finite free $\mathbb F_pG$-complexes, Sections 20 and 22 give the separate estimates $N\ge\max\{6,\min\{12,p+1\}\}$ and $N\ge12$ when $l<p$, with $N$ the total cohomology dimension.

**Part V** varies a cyclic direction over affine four-space. The resulting odd matrix $\delta$ and even matrix $A$ satisfy $\delta A=A\delta$ and $\delta^2=-A^p$. The two periodic arrows have constant rank off the origin. For $p\ge7$ the transferred product obeys the Leibniz identity through total resolution index four. This suffices for the pairing and the products generating Tor.

**Part VI** treats transgressions, the short cyclic strings and the small primes. A putative counterexample at three or five would have $m=N/2$ labels in each parity. The five candidates are excluded as follows.

| Candidates $(p,N)$ | Exclusion |
| --- | --- |
| $(5,12),(5,14),(3,10)$ | Section 36 rules out double curvature at $m=p+2$ and one-bit exactness at every candidate. In each case the columns give too few generators for an image bundle on punctured affine four-space. |
| $(3,12)$ | Section 37 proves a stronger generator bound and applies it to both arrows. The first five positions already exclude $m=6$. |
| $(3,14)$ | The first seven labels must read $IJJIJII$ or $IJJJIII$. The reversed transpose places $J_4,J_5$ at positions eight and nine. The resulting ten polynomial sections include a coordinate vector, so at least eleven would be required. |

The stronger bound applies to a list of $g$ homogeneous sections of a rank-$m$ bit image that expresses every original column over the polynomial ring. If the arrow has $y$ zero rows, then $g\ge m+y+2$, with equality forcing equality of the polynomial spans. Including a coordinate vector raises the bound to $g\ge m+y+3$ by minimality. The argument at three covers zero, single and double curvature. The exclusions at three and five require no chain multiplication.

## Reproducing the finite calculations

The [standalone verifier](verify_carlsson_modp_r4.py) requires Python 3.9+ and the standard library. Run it from the repository root.

~~~sh
python3 -W error -I -B verify_carlsson_modp_r4.py
~~~

The default command computes both modes and compares the complete sorted-key canonical JSON bytes before hashing. To select one implementation, append `--mode primary` or `--mode independent`.

~~~text
PASS sha256=76b51f41cea2f8fc11dcafc251e29e242822a902f59a7ed28524bf48d4b92ce8 controls=307 lists=4468
~~~

### Scope

In Example 1.5 the first two pages have dimensions $384$ and $244$. The abutment has dimension $224$ at $3$ and $220$ at $5,7,11$.

| Primes | Finite calculations |
| --- | --- |
| $3,5,7,11$ | Example 1.5, both product examples, Koszul strands and flag, Čech supports, residue and power pairings, residual ranks, symplectic planes, monomial socles, shuffle signs, inversion characters, cyclic carry and transfer |
| $3,5$ | Cellular spheres for $n=1,2,3$, the tensor differential for two copies of $S^3$, the three quotient arrows and Betti vector $(1,1,1,1)$ of $L^3(p)$, its polynomial Tor dimension, and the total $64$ in Example 21.3 |
| $3,5,7,11,13,17,19$ | Every coefficient of the logarithmic correction, the diagonal at $B=C=0$, and single-parameter curvature modulo $A^{\min(7,p)}$ |
| $13,17,19$ | The deformed diagonal in $\mathbb F_p[u,v,B,C]/(u^p,v^p,B^7,C^7)$ and at $B=u^3,C=v^3$. Paired curvature retains every coefficient through $B^6C^6$ in $(y+B+C)^{p-1}$ and checks the product with $y+B+C$ against $y^p$ |
| $11$ | The defect $F_g(-B,-C)+B+C=9(B^5C^6+B^6C^5)$ modulo $B^7,C^7$ |
| Every odd prime from $3$ through $41$ | Degree and weight cases for three paths |
| Every prime from $13$ through $41$ | Degree and weight cases for the two inputs. At $13$ the one-coordinate identities hold, but the counts still permit $k'=23,n=2,j=0$ with $13$ letters in each of two coordinates |

The two paths compare the complete logarithm coefficient dictionaries and the four path statistics for each of 4,468 balanced parity lists with at least five runs. The counts at lengths $6,8,10,12,14$ are $6,44,210,862,3346$. The maximal lengths with zero, one and two allowed parity changes are $6,11,12$. The maximum cost is $22$.

The remaining checks cover the following ranges.

| Primes | Cyclic and structural calculations |
| --- | --- |
| $3,5,7,11,13$ | Residue pairs and triples, powers through exponent $p+2$, logarithm and diagonal identities, mixed untruncated polynomial Frobenius substitution instance, periodic boundaries through index 12, weighted splits through quotient 8, bit formulas through exponent $2p$, all 32 exterior words and five-variable Koszul support strands, cone signs, three-leg powers, Smith profiles, Jordan partitions through seven and obstruction drops of sum at most four. |
| $3,5,7$ | Two-coordinate untruncated Hom contraction (one cyclic and one spectator coordinate, $\alpha=2$, two target copies), verifying $118$, $1{,}008$, and $5{,}248$ exact monomials with zero differential residual, both discard identities, and nonzero residual ($56$, $516$, $2{,}656$ terms) when the Frobenius correction is omitted. |
| $3,5,7,11,13$ | The tensor equations for $0\le n\le12$ and $0\le j\le15$. The analytic weight bound puts every visible higher projected term for the tested primes $p\ge7$ inside this window. |
| $3,5,7$ | Triangular Jordan multiplicities in sizes five to seven by two recursions, parity and pivot words, contraction signs, the first two reduced powers on four-variable monomials with exponents 0–3, and lens powers through $2p+1$. |
| $3,5$ | For every Jordan type in sizes five to seven and $0\le i\le p$, ranks for $P=A^i,\ Q=-A^{p-i}$ by strings and by full matrices. Further tests cover short path supports, split-line counts, long strings with a spare vector, next coefficients, homogeneous chart examples, and all monic polynomials of degrees one to three with every reduced multiplier ($819$ pairs at $p=3$, $16{,}275$ at $p=5$), comparing both histograms and SHA-256 digests of the complete ordered per-instance rank vectors across modes. |
| $3$ | All strictly upper triangular matrices of sizes four and five, including 59,049 at size five, and 19,683 choices in the six-label square and cube calculation. The norm tests cover 729 quadratic pairs, 153 commuting square-zero pairs among 729 triangular pairs, 6,561 two-by-two matrix pencils and normalized first-step pairs. Two sets of three directions on the 81-dimensional group algebra give the power ranks 81, 54, 27, 0. |
| $5$ | Auxiliary tests of derivative ranks at four nonzero scalars, four-step placements, and exterior contraction on all 625 coefficient vectors. |

The separate cut census tests all 4,356 balanced lists of lengths 12 and 14. The 486 and 2,704 admissible lists have maximum one-change paths of seven and nine edges. Another enumeration uses the 1,272 balanced lists of lengths 6 through 14 starting even and ending odd. The full parity census at lengths 10, 12 and 14 includes 252, 924 and 3,432 words.

### Small-prime calculations

The `small_primes_closure` section compares row reduction with column relations, explicit flag inverses with elimination, and polynomial gcds with projective common roots. It tests the three curvature cases on sample arrows in all $13$ and $31$ invariant flags of a long string and a spare over $\mathbb F_3$ and $\mathbb F_5$, respectively. It enumerates the one-bit order cuts at $m=6,7$ and checks the two-entry generator rule on $192$ and $2,880$ binary-form examples.

At three the verifier checks the coefficients of $D(z)^2=z^3\,1$, exactness modulo $z^3$, bit-homology dimensions, reversal, graded splitting matrices of sizes one to seven and the prefix-rank inequalities. The two computations attach columns using the curvature and commutation equations or the two bit products. They give $486$ normalized extensions through seven labels for $IJJIJII$ and $972$ for $IJJJIII$. Of $1,716$ balanced words of length fourteen beginning with $I$, four pass both end cuts. Formal column reconstructions and a homogeneous four-variable example test the ten-section factorization. The example loses rank away from the origin and illustrates why constant rank on the full punctured space matters.

| Verifier section | Named negative controls |
| --- | ---: |
| `foundations` | 58 |
| `cyclic_directions` | 56 |
| `short_strings` | 60 |
| `small_primes_closure` | 133 |
| **Total** | **307** |

Each mode checks every control's exact exception class and diagnostic substring. These calculations concern finite instances. The bundle, transfer, convergence, transgression and polynomial generation arguments are analytic. The verifier does not enumerate arbitrary polynomial families, complexes or spaces.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
