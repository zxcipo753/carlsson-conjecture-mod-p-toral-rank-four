# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Four

**Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485), corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))

Preprint · December 13, 2026 · Version 2.1.0 · [Repository](https://github.com/zxcipo753/carlsson-conjecture-mod-p-toral-rank-four) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$. The [paper](main.pdf) ([LaTeX source](main.tex)) proves three rank-four bounds.

- **Theorem A.** Let $S=k[t_1,t_2,t_3,t_4]$ with $|t_i|=2$ and $\operatorname{char} k\ne2$. A minimal nonnegatively graded finite free differential $S$-module with finite nonzero cohomology has rank at least $16$ if a binary $S$-linear chain map induces a product with a two-sided unit in degree zero. It suffices that the average of the two actions of a degree-zero cycle be invertible modulo $(t_1,t_2,t_3,t_4)$. Neither homotopy associativity nor homotopy commutativity is assumed. The Koszul module attains equality.
- **Theorem B.** For a continuous action of $T=(S^1)^4$ on a nonempty space $X$, finiteness of $b_k(ET\times_T X)$ implies $b_k(X)\ge16$ in characteristic different from two. The same inequality holds for the homotopy fiber of a map $E\to BT$ from a nonempty space with $b_k(E)<\infty$. For almost free actions on nonempty finite CW complexes the mod-$p$ inequality holds at **every prime**, including isotropy primes, by [the rational rank-four theorem](https://doi.org/10.5281/zenodo.25132063) and the universal coefficient theorem.
- **Theorem C.** Suppose $G=(\mathbb Z/p)^4$ acts freely and continuously on a nonempty finite CW complex $X$. Then $N=b_{\mathbb F_p}(X)$ is at least **16 for every prime $p\ge7$**, at least **12 at $p=5$**, and at least **10 at $p=3$**. Thus $N\ge10$ uniformly at odd primes. These bounds require no dimension restriction, triviality of the action on cohomology, formality, Poincaré duality or additional Loewy-length hypothesis.

For any odd prime, the short filtration also proves $N\ge16$ if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_pG$ and

$$
l=\sum_d\min\{a\ge0:J^aH^d(X;\mathbb F_p)=0\}.
$$

In rank four $l\ge5$, so this test cannot apply for $p\le13$. Theorem C supersedes it for free actions at $p\ge7$. In characteristic two, [VandeBogert’s theorem](https://arxiv.org/abs/2607.22844v3) gives Carlsson’s inequality in every rank.

For nonacyclic bounded finite free $\mathbb F_pG$-complexes, Sections 20 and 22 prove $N\ge\max\{6,\min\{12,p+1\}\}$ and $N\ge12$ when $l<p$. The rank-sixteen argument for spaces uses a product.

## Transgressions and the five remaining pairs

Let $s_i$ be the four classifying one-classes on $Y=X/G$. Write $W_Y=\langle s_as_b\rangle\subset H^2(Y;\mathbb F_p)$ and let $q$ be the kernel dimension of the map $c\mapsto\sum_i c_i\beta s_i\bmod W_Y$ from $\mathbb F_p^4$.

- At every odd prime, $q=4$ implies $N\ge16$. In particular lifting all four $s_i$ modulo $p^2$ suffices. With the extra hypothesis $s_1s_2s_3s_4\ne0$, transfer gives an exterior embedding on four degree-one classes. The weaker criterion alone makes only the numerical assertion.
- For connected $X$, $q$ counts independent degree-one transgressions modulo exterior products. If each parity of cohomology has dimension at most seven, three invariant one-classes with independent projected transgressions generate an exterior subalgebra on three generators, of dimension eight.

All five candidates are connected and have $m=N/2$ classes in each parity. The varying cyclic direction gives matrices $\delta,A$ over $S=\mathbb F_p[\alpha_1,\ldots,\alpha_4]$ with $\delta A=A\delta$ and $\delta^2=-A^p$. The blocks $A_0,A_1$ preserve even and odd parity. One-bit exactness means $A^p=0$ and $(SV,\delta)$ is exact off the origin. Write $h=\dim H^1(X;\mathbb F_p)$ and $h_0=\dim H^1(X;\mathbb F_p)^G$. In general $q\le h_0\le h$, and one-bit exactness forces $h\le m-5$ here.

| Open $(p,N)$ | Proved necessary conditions |
| --- | --- |
| $(5,12)$ | One-bit exactness, $A^4=A^5=0$, $H(A)=0$, and $q\le h_0\le h\le1$. |
| $(5,14)$ | $q\le h_0\le2$. Either one-bit exactness holds or both fifth powers are nonzero and at least one block has generic type $(6,1)$. The two odd arrow ranks in the latter case are at least two and sum to seven or eight. |
| $(3,10)$ | $q\le h_0\le2$. Both cubes are nonzero. At least one block has generic type $(4,1)$. Both odd arrows have generic rank at least two and their ranks sum to five or six. |
| $(3,12)$ | Three independent transgressions force a nonzero cube. If both cubes vanish and $\delta$ is generically exact, a failure component of codimension two requires type $(3,3)$ on at least one side, and codimension three requires it on both. |
| $(3,14)$ | Three independent transgressions preclude one-bit exactness. Under the same zero-curvature and generic exactness hypotheses, the corresponding required type is $(3,3,1)$. |

At five the derivative criterion characterizes a replacement of the cyclic object. The field example with $c=-1$ shows why $A^4=H(A)=0$ alone does not prove that criterion. The vertex comparison of 38 versus at most 28 dimensions requires further hypotheses on the filtered product and resolved algebra. It leaves both pairs at five open.

## Guide to the proof

Parts I and II use a determinant pairing on punctured affine four-space, an adjoint calculation over high powers of the variables, and a polynomial model for singular cochains. Part III gives the path counts for $p\ge37$ and the marked tensor comparison for $p\ge17$. Part IV develops the transfer criterion, finite free replacement, auxiliary bounds and Massey obstruction.

Part V varies a fifth periodic coordinate over affine four-space. On a resolution of length four the Leibniz defect lowers the total input index by at least $p-2$. At seven this already protects the last-column trace and the products generating Tor. Section 30 identifies the original unary projection at eleven and thirteen separately. Part VI proves the transgression and rank-loss results, then describes the remaining obstructions.

## Reproducing the finite calculations

The [standalone verifier](verify_carlsson_modp_r4.py) uses Python 3.9+ and the standard library. Run the following commands from the repository root. The final command uses the macOS timing utility.

~~~sh
python3 -W error -I -B verify_carlsson_modp_r4.py
python3 -O verify_carlsson_modp_r4.py
python3 -W error -I -B verify_carlsson_modp_r4.py --mode primary
python3 -W error -I -B verify_carlsson_modp_r4.py --mode independent
/usr/bin/time -l python3 -W error -I -B verify_carlsson_modp_r4.py
~~~

The default run compares the complete canonical sorted-key JSON bytes of the two modes before hashing. All five invocations produced identical verifier stdout.

~~~text
PASS sha256=842d10dc17435d6614e22ecf1ac0fc7da7acbf85244d9e6f3db0d9d73360cc7f controls=174 lists=4468
~~~

All five invocations exited with status 0 and produced byte-identical verifier stdout on Python 3.13.5 (and Python 3.9.6). The timed default run completed in 4.01 seconds with 62,734,336 bytes (~59.8 MiB) maximum resident set size.

### Scope

In Example 1.4 the first two pages have dimensions $384$ and $244$. The abutment has dimension $224$ at $3$ and $220$ at $5,7,11$.

| Primes | Finite calculations |
| --- | --- |
| $3,5,7,11$ | Example 1.4, both product examples, Koszul strands and flag, Čech supports, residue and power pairings, residual ranks, symplectic planes, monomial socles, shuffle signs, inversion characters, cyclic carry and transfer |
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
| $5$ | All four nonzero coefficients in the derivative example, the four-step terms in the conditional multiplication calculation, and all 625 coefficient vectors for the exterior derivation at the vertex. |

The separate cut census tests all 4,356 balanced lists of lengths 12 and 14. The 486 and 2,704 admissible lists have maximum one-change paths of seven and nine edges. Another enumeration uses the 1,272 balanced lists of lengths 6 through 14 starting even and ending odd. The full parity census at lengths 10, 12 and 14 includes 252, 924 and 3,432 words.

Each mode requires all **174 named negative controls** (58, 56 and 60 in the three sections, combining algebraic mutation tests of computed objects with parameter-boundary checks), checking the exact exception class and a diagnostic substring. The modes share mathematical specifications, small constructors, diagnostic predicates and serialization. The bundle, resolution, convergence, homotopy, product and spectral sequence proofs are analytic. No enumeration of all complexes or spaces is claimed.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
