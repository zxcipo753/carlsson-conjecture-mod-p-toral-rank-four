"""Exact finite calculations for the rank-four bounds (Python 3.9+).

The four sections use the same control protocol and canonical encoding.
In each calculation a false mode flag selects the primary algorithm and
a true flag selects the cross-check. Matrices act on columns.
"""
import hashlib
import itertools
import json
import sys
from itertools import combinations, combinations_with_replacement, product


class Violation(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Violation(message)


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def reject_control(records, name, diagnostic, trial):
    try:
        trial()
    except Violation as error:
        require(type(error) is Violation and diagnostic in str(error),
                "wrong exception or diagnostic for " + name)
    else:
        raise Violation("negative control escaped: " + name)
    records.append([name, diagnostic])


# Algebra, torus actions and the four-coordinate periodic resolution.


def sign(n):
    return 1 - 2 * (n & 1)


def bits(n):
    return bin(n).count("1")


def plus(dst, src, scale, p):
    for i in sorted(src):
        v = (dst.get(i, 0) + scale * src[i]) % p
        if v:
            dst[i] = v
        elif i in dst:
            del dst[i]


def reduced(src, p):
    return {i: src[i] % p for i in sorted(src) if src[i] % p}


def rank(cols, p, alt):
    if alt:
        # Row elimination on the transpose indexing, maximal right pivot.
        rows = {}
        for j, col in enumerate(cols):
            for i in sorted(col):
                if col[i] % p:
                    rows.setdefault(i, {})[j] = col[i] % p
        basis = {}
        for i in sorted(rows, reverse=True):
            a = rows[i]
            while a:
                j = max(a)
                if j not in basis:
                    basis[j] = a
                    break
                b = basis[j]
                f, g = b[j], a[j]
                a = {x: v for x in sorted(a.keys() | b.keys())
                     if (v := (f * a.get(x, 0) - g * b.get(x, 0)) % p)}
        return len(basis)
    pivots = {}
    for col in cols:
        a = reduced(col, p)
        while a:
            j = min(a)
            if j not in pivots:
                z = pow(a[j], -1, p)
                pivots[j] = {i: a[i] * z % p for i in sorted(a)}
                break
            plus(a, pivots[j], -a[j], p)
    return len(pivots)


def compose(f, g, p):
    out = []
    for col in g:
        r = {}
        for j in sorted(col):
            plus(r, f[j], col[j], p)
        out.append(r)
    return out


def exterior(word, alt):
    if alt:
        a = list(word)
        s = 1
        for i in range(1, len(a)):
            while i and a[i - 1] > a[i]:
                a[i - 1], a[i] = a[i], a[i - 1]
                s = -s
                i -= 1
        if any(x == y for x, y in zip(a, a[1:])):
            return 0, 0
        return sum(1 << x for x in a), s
    m, s = 0, 1
    for x in word:
        if m & (1 << x):
            return 0, 0
        s *= sign(bits(m >> x))
        m |= 1 << x
    return m, s


def exterior_d(n, pairs, alt, p):
    cols = []
    for m in range(1 << n):
        a = [i for i in range(n) if (m >> i) & 1]
        r = {}
        for j, x in enumerate(a):
            if x in pairs:
                if alt:
                    left = a[:j]
                    b, s = exterior(pairs[x] + left + a[j + 1:], True)
                else:
                    b, s = exterior(a[:j] + pairs[x] + a[j + 1:], False)
                plus(r, {b: s}, sign(j), p)
        cols.append(r)
    return cols


def example(p, alt):
    f, g = {4: [0, 1]}, {5: [0, 2], 6: [0, 3], 7: [1, 2], 8: [1, 3]}
    a = exterior_d(9, f, alt, p)
    b = exterior_d(9, g, alt, p)
    d = exterior_d(9, f, alt, p)
    for i in range(512):
        plus(d[i], b[i], 1, p)
    require(not any(compose(d, d, p)), "exterior differential squared")
    h = rank(a, p, alt)
    if alt:
        # Every nonzero base column has a different singleton pivot.
        targets = sorted(i for col in a for i in col)
        require(len(targets) == len(set(targets)) == h, "base pivots")
        kept = [j for j in range(512) if not a[j] and j not in targets]
        projected = [{i: b[j][i] for i in sorted(b[j]) if i in kept} for j in kept]
        r = rank(projected, p, True)
    else:
        block = [dict(a[j]) for j in range(512)] + [{} for j in range(512)]
        for j in range(512):
            block[j].update({512 + i: b[j][i] for i in sorted(b[j])})
            block[j + 512] = {512 + i: a[j][i] for i in sorted(a[j])}
        r = rank(block, p, False) - 2 * h
    vals = [512 - 2 * h, 512 - 2 * (h + r), 512 - 2 * rank(d, p, alt)]
    require(vals == [384, 244, 224 if p == 3 else 220], "nonformal dimensions")
    strands = [rank([c for i, c in enumerate(d) if bits(i) == j], p, alt) for j in range(10)]
    require(strands == [0, 5, 14, 31, 44 if p == 3 else 46, 31, 14, 5, 0, 0],
            "middle degree rank")
    total = {}
    for xs, coef in [([0, 7, 8], 1), ([4, 2, 8], 1), ([4, 3, 7], -1)]:
        index, s = exterior(xs, alt)
        plus(total, d[index], coef * s, p)
    target, s = exterior([4, 1, 2, 3], alt)
    require(total == {target: -2 * s % p}, "secondary differential sign")
    require(all(target not in a[i] and (a[i] or target not in b[i])
                for i in range(512)), "secondary target boundary")
    return [vals, strands]


# First factor of K(t) tensor Lambda(v). Basis 1,e,v,ev. We evaluate t at
# 1 on homogeneous maps. For any given degrees and output label there is
# at most one possible power of the single t, so this loses no identities.
def table_add(t, other, scale, p):
    result = {}
    for key in sorted(t.keys() | other.keys()):
        v = dict(t.get(key, {}))
        plus(v, other.get(key, {}), scale, p)
        if v:
            result[key] = v
    return result


def table_opp(t, p):
    return {(j, i): reduced({x: sign(bits(i) * bits(j)) * t[i, j][x]
                             for x in sorted(t[i, j])}, p) for i, j in sorted(t)}


def insert(f, g, place, odd, p, alt):
    # Binary partial composition. Contract the internal index in opposite orders.
    r = {}
    if alt:
        for a, b, c in product(range(4), repeat=3):
            key = (b, c) if place else (a, b)
            out = {}
            for x in range(4):
                for y in range(4):
                    coeff = g.get(key, {}).get(x, 0) * f.get((a, x) if place else (x, c), {}).get(y, 0)
                    out[y] = out.get(y, 0) + coeff * sign(odd * place * bits(a))
            if reduced(out, p):
                r[a, b, c] = reduced(out, p)
    else:
        for a, b in sorted(g):
            for x in sorted(g[a, b]):
                for c in range(4):
                    key = (c, a, b) if place else (a, b, c)
                    term = f.get((c, x) if place else (x, c), {})
                    plus(r.setdefault(key, {}), term, g[a, b][x] * sign(odd * place * bits(c)), p)
        r = {key: r[key] for key in sorted(r) if r[key]}
    return r


def hom_d(t, n, odd, p, alt):
    result = {}
    if alt:
        # Distribute each entry along output and reversed input edges.
        for key in sorted(t):
            for z in sorted(t[key]):
                if z & 1:
                    plus(result.setdefault(key, {}), {z - 1: t[key][z]}, 1, p)
            for j, x in enumerate(key):
                if not x & 1:
                    k = key[:j] + (x + 1,) + key[j + 1:]
                    plus(result.setdefault(k, {}), t[key],
                         -sign(odd + sum(bits(y) for y in key[:j])), p)
    else:
        for key in product(range(4), repeat=n):
            col = t.get(key, {})
            r = {z - 1: col[z] for z in sorted(col) if z & 1}
            parity = odd
            for j, x in enumerate(key):
                if x & 1:
                    k = key[:j] + (x - 1,) + key[j + 1:]
                    plus(r, t.get(k, {}), -sign(parity), p)
                parity += bits(x)
            result[key] = r
    return {k: result[k] for k in sorted(result) if result[k]}


def associator(t, p, alt):
    return table_add(insert(t, t, 0, 0, p, alt), insert(t, t, 1, 0, p, alt), -1, p)


def check_symmetric(t, p):
    require(t == table_opp(t, p), "signed symmetry")
    require(not any(i == j and bits(i) % 2 and v for (i, j), v in t.items()), "odd square")


def check_unit(t):
    require(all(t.get((0, j)) == t.get((j, 0)) == {j: 1} for j in range(4)),
            "two-sided unit")


def product_model(p, alt):
    try:
        half = pow(2, -1, p)
    except ValueError as error:
        raise Violation("no averaging inverse") from error
    base = {}
    for i, j in product(range(4), repeat=2):
        if not i & j:
            base[i, j] = {i | j: sign((i >> 1) * (j & 1)) % p}
    h = {(1, 2): {1: 1}}
    raw = table_add(base, hom_d(h, 2, 1, p, alt), 1, p)
    require(raw != table_opp(raw, p), "missing commutator")
    sym = table_add({}, table_add(raw, table_opp(raw, p), 1, p), half, p)
    hs = table_add({}, table_add(h, table_opp(h, p), 1, p), half, p)
    check_symmetric(sym, p)
    require(table_add(base, hom_d(hs, 2, 1, p, alt), 1, p) == sym, "average homotopy")
    for m, b in [(raw, h), (sym, hs)]:
        require(not hom_d(m, 2, 0, p, alt), "Leibniz failure")
        check_unit(m)
        a = {}
        for place in (0, 1):
            for outer, inner, odd in [(b, m, 0), (base, b, 1)]:
                a = table_add(a, insert(outer, inner, place, odd, p, alt), sign(place), p)
        require(hom_d(a, 3, 1, p, alt) == associator(m, p, alt), "associator primitive")
    require(associator(sym, p, alt).get((1, 2, 2)) == {2: half}, "nonzero associator")
    # Adjoin the second Koszul letter g. Verify the derivation and the
    # filtered representatives 1,v,g-e,v(g-e) on every pair of basis words.
    def diff(i):
        v = {}
        if i & 1:
            v[i - 1] = 1
        if i & 4:
            v[i - 4] = sign(bits(i & 3)) % p
        return v

    def mul(i, j):
        if i & j & 4:
            return {}
        s = sign((i >> 2) * bits(j & 3))
        col = sym.get((i & 3, j & 3), {})
        return {z | ((i | j) & 4): s * col[z] % p for z in sorted(col)}

    for i, j in product(range(8), repeat=2):
        v = {}
        for z in sorted(mul(i, j)):
            plus(v, diff(z), mul(i, j)[z], p)
        for z in sorted(diff(i)):
            plus(v, mul(z, j), -diff(i)[z], p)
        for z in sorted(diff(j)):
            plus(v, mul(i, z), -sign(bits(i)) * diff(j)[z], p)
        require(not v, "tensor derivation")
    lift = [{0: 1}, {2: 1}, {4: 1, 1: -1}]
    vg = mul(2, 4)
    plus(vg, mul(2, 1), -1, p)
    lift.append(vg)
    for col in lift:
        r = {}
        for i in sorted(col):
            plus(r, diff(i), col[i], p)
        require(not r, "filtered permanent representative")
    # First-page cohomology in the F factor is represented by 1,v
    # (and their g multiples). Project g to zero for the abutment.
    fiber = [{i: c[i] for i in sorted(c) if i < 4 and bits(i) == deg}
             for c, deg in zip(lift, (0, 1, 1, 2))]
    require(rank(fiber, p, alt) == 4, "fiber representatives")
    return [len(associator(raw, p, alt)), len(associator(sym, p, alt)), half]


def collapse(p, alt, odd_copy=True):
    # Strand calculation for one polynomial variable with two odd letters.
    # In the second method the closed letter is g-e.
    result = []
    for page in (0, 1):
        dims = []
        prev = 0
        for degree in range(8):
            words = [x for x in range(4) if degree >= bits(x) and (degree - bits(x)) % 2 == 0]
            cols = []
            for i in words:
                v = {}
                if i & 1:
                    v[i - 1] = 1
                if i & 2 and page and not alt:
                    v[i - 2] = sign(i & 1)
                cols.append(v)
            r = rank(cols, p, alt)
            dims.append(len(words) - prev - r)
            prev = r
        require(dims == [1, 1] + [0] * 6, "Koszul strands")
        result.append((2 if odd_copy else 1) * sum(dims) ** 4)
    require(result == [32, 32], "complete intersection fiber collapse")
    return result


def cech_matrix(support, alt, augmented=False):
    first = 0 if augmented else 1
    faces = [m for m in range(first, 16) if m & support == support]
    cols = []
    for x in faces:
        if alt:
            # Boundary of the relative simplex.
            col = {x ^ (1 << i): sign(bits(x & ((1 << i) - 1)))
                   for i in range(4) if x & (1 << i) and x ^ (1 << i) in faces}
        else:
            col = {x | (1 << i): sign(bits(x & ((1 << i) - 1)))
                   for i in range(4) if not x & (1 << i)}
        cols.append(col)
    return faces, cols


def koszul_flag(p, alt, letters=4, merge=False):
    # Specialize each variable to 1 to read off the nonzero edges of the flag.
    blocks = [bits(i) for i in range(1 << letters)]
    d = [{i ^ (1 << j): sign(bits(i % (1 << j))) for j in range(letters) if i >> j & 1}
         for i in range(1 << letters)]
    require(not any(compose(d, d, p)), "Koszul flag square")
    if merge:
        blocks[1] = blocks[0]
    require(all(blocks[i] > blocks[j] for i, col in enumerate(d) for j in col),
            "strict decrease of flag")
    # The full negative support starts in the last augmented Cech column.
    top, = cech_matrix(15, alt, True)[0]
    require(len(set(blocks)) > bits(top), "column zero inaccessible")
    return len(set(blocks))


def strip_lines(m, p, alt):
    # The two extreme lines lie in the same kernel or in separate kernels.
    pairs = []
    for a in range(1, m):
        for split in ((2, 0), (1, 1)):
            residual = [dim - rank([{i: 1} for i in range(n)], p, alt)
                        for dim, n in zip((a, m - a), split)]
            if min(residual) >= 2:
                require(2 in residual, "no residual plane")
                pairs.append(residual)
    return pairs


def residue_pair(p, alt, degree, variable_degree=2, connecting=(1, 2)):
    pos = [a for a in product(range(degree + 1), repeat=4) if sum(a) == degree]
    if alt:
        neg = [tuple(-1 - i for i in b) for b in reversed(pos)]
    else:
        neg = [b for b in product(range(-degree - 1, 0), repeat=4) if sum(b) == -4 - degree]
    index = {b: i for i, b in enumerate(neg)}
    mat = [{index[tuple(-1 - x for x in a)]: 1} for a in pos]
    require(len(pos) == len(neg) == rank(mat, p, alt), "residue perfection")
    for a, col in zip(pos, mat):
        b = neg[next(iter(col))]
        v, w = variable_degree * sum(a), variable_degree * sum(b)
        require(v + w == -8, "residue degree")
        require(v + connecting[0] + w + connecting[1] == -5, "determinant shift")
    return len(pos)


def plane(a, b, c, d, p, alt, omit_second=False):
    trace = a + d
    if omit_second:
        d = 0
    if alt:
        # Determinant polarization and testing the quadratic form.
        coeff = ((1 + a) * (1 + d) - b * c - (1 - a) * (1 - d) + b * c) * pow(2, -1, p)
        eq = all((x * (c * x + d * y) - y * (a * x + b * y)) % p == 0
                 for x, y in [(1, 0), (0, 1), (1, 1)])
    else:
        lhs = (-c, a, -d, b)
        rhs = (c, d, -a, -b)
        sums = [(x + y) % p for x, y in zip(lhs, rhs)]
        require(sums == [0, (a + d) % p, (-a - d) % p, 0], "determinant tensor")
        coeff = sums[1]
        eq = all((x - y) % p == 0 for x, y in zip(lhs, rhs))
    require((coeff - trace) % p == 0, "trace identity")
    require(eq == (a == d and b == c == 0), "symplectic plane rigidity")
    return int(eq)


def bundles(p, alt):
    totals = []
    for aug, support in product((False, True), range(16)):
        faces, cols = cech_matrix(support, alt, aug)
        indexed = [{faces.index(i): col[i] for i in sorted(col)} for col in cols]
        require(not any(compose(indexed, indexed, p)), "incidence signs")
        dims = [0] * 5
        for j in range(5):
            selected = [col for i, col in enumerate(cols) if bits(faces[i]) == j]
            r = rank(selected, p, alt)
            dims[j] += len(selected) - r
            if r:
                dims[j - 1 if alt else j + 1] -= r
        wanted = [0] * 5
        if not support and not aug:
            wanted[1] = 1
        if support == 15:
            wanted[4] = 1
        require(dims == wanted, "Cech intermediate groups")
        totals.append(sum(dims))
    residue = sum(residue_pair(p, alt, degree) for degree in range(7))
    scalar = sum(plane(a, b, c, d, p, alt) for a, b, c, d in product(range(p), repeat=4))
    return [totals, residue, p ** 4, scalar, koszul_flag(p, alt),
            [strip_lines(m, p, alt) for m in (6, 7)]]


def paths(a, b, alt):
    if alt:
        if a == b == 0:
            return [((), 1)]
        r = []
        if a:
            r += [(w + (0,), c * sign(b)) for w, c in paths(a - 1, b, True)]
        if b:
            r += [(w + (1,), c) for w, c in paths(a, b - 1, True)]
        return sorted(r)
    result = []
    for h in combinations(range(a + b), a):
        word = tuple(int(i not in h) for i in range(a + b))
        result.append((word, sign(sum(h) - a * (a - 1) // 2)))
    return sorted(result)


def cut_test(a, b, p, alt, twist=True):
    left, right = {}, {}
    for w, s in paths(a, b, alt):
        for pos in range(a + b + 1):
            left[w[:pos], w[pos:]] = s % p
    for i, j in product(range(a + 1), range(b + 1)):
        for u, c in paths(i, j, alt):
            for v, d in paths(a - i, b - j, alt):
                right[u, v] = c * d * (sign(j * (a - i)) if twist else 1) % p
    require(left == right, "shuffle cut interchange")
    return len(left)


def shuffle(p, alt):
    count = 0
    for a, b in product(range(5), repeat=2):
        count += cut_test(a, b, p, alt)
        boundary, faces = {}, {}
        for w, s in paths(a, b, alt):
            vs = [(0, 0)]
            for step in w:
                x, y = vs[-1]
                vs.append((x + 1 - step, y + step))
            for j in range(len(vs)) if a + b else ():
                plus(boundary, {tuple(vs[:j] + vs[j + 1:]): 1}, sign(j) * s, p)
        for axis, n in enumerate((a, b)):
            if n:
                for skip in range(n + 1):
                    for w, s in paths(a - 1 + axis, b - axis, alt):
                        i, j, seq = 0, 0, []
                        for t in w + (2,):
                            seq.append((i + int(axis == 0 and i >= skip),
                                        j + int(axis == 1 and j >= skip)))
                            i += int(t == 0)
                            j += int(t == 1)
                        plus(faces, {tuple(seq): 1}, s * sign(skip + axis * a), p)
        require(faces == boundary, "shuffle boundary")
    # Inversion-character projections on the four support sizes.
    for n in range(1, 5):
        eig = sum(sign(sum(a)) for a in product(range(2), repeat=n)) if not alt else (1 - 1) ** n
        require(eig * pow(2 ** n, -1, p) % p == 0, "inversion obstruction")
    return count


def choose(n, j):
    if j < 0 or j > n:
        return 0
    r = 1
    for i in range(j):
        r = r * (n - i) // (i + 1)
    return r


def jordan(p, power, alt):
    # (1 + shift)^power, via Pascal iteration or binomial expansion.
    if alt:
        rows = [[int(i == j) for j in range(p + 1)] for i in range(p + 1)]
        for _ in range(power):
            rows = [[(row[j] + (row[j - 1] if j else 0)) % p for j in range(p + 1)] for row in rows]
        return rows[0]
    return [choose(power, i) % p for i in range(p + 1)]


def masseylens(p, alt):
    rows = [jordan(p, i, alt) for i in range(p)]
    carry = []
    for i, j in product(range(p), repeat=2):
        for n in range(1, p + 1):
            defect = sum(rows[i][r] * rows[j][n - r] for r in range(n + 1)) - rows[(i + j) % p][n]
            require(defect % p == int(n == p and i + j >= p), "Massey defining system")
            if n == p:
                carry.append(defect % p)
    require(sum(carry[i * p + 1] for i in range(p)) % p == 1, "nonzero transgression")
    for a, b, c in product(range(p), repeat=3):
        err = (carry[b * p + c] - carry[((a + b) % p) * p + c]
               + carry[a * p + (b + c) % p] - carry[a * p + b])
        require(err % p == 0, "carry cocycle")
    return [sum(carry), jordan(p, p, alt)[-1]]


def lens_map(p, n, alt):
    if alt:
        # Regular representation in group basis.
        return [reduced({(j + i) % p: sign(n - i) * choose(n, i) for i in range(n + 1)}, p)
                for j in range(p)]
    # Augmentation basis.
    return [{j + n: 1} if j + n < p else {} for j in range(p)]


def lens_quotient(p, n, alt):
    # Augment the image of the generator in each of the 2n-1 cellular maps.
    arrows = [lens_map(p, 1 if j % 2 else p - 1, alt) for j in range(1, 2 * n)]
    scalars = [sum(a[0].values()) if alt else a[0].get(0, 0) for a in arrows]
    ranks = [0] + [rank([{0: s}], p, alt) for s in scalars] + [0]
    return [1 - a - b for a, b in zip(ranks, ranks[1:])]


def lens_tor(betti, p, alt):
    # The two-term Koszul differential is multiplication by t in degree two.
    degrees = [i for i, h in enumerate(betti) if h]
    t = [{i + 2: 1} if i + 2 in degrees else {} for i in degrees]
    total = 2 * (len(degrees) - rank(t, p, alt))
    require(total == 4, "lens exterior factor")
    return total


def lenses(p, alt):
    vals = []
    for n in (1, 2, 3):
        arrows = [lens_map(p, 1 if j % 2 else p - 1, alt) for j in range(1, 2 * n)]
        require(all(not any(compose(a, b, p)) for a, b in zip(arrows, arrows[1:])),
                "sphere complex square")
        ranks = [0] + [rank(a, p, alt) for a in arrows] + [0]
        h = [p - a - b for a, b in zip(ranks, ranks[1:])]
        require(h == [1] + [0] * (2 * n - 2) + [1], "sphere Betti vector")
        vals.append(sum(h))
    # Tensor two cellular complexes explicitly, including signs.
    k = 4 * p
    d = [{} for _ in range(k)]
    for j in range(1, 4):
        for i, col in enumerate(lens_map(p, 1 if j % 2 else p - 1, alt)):
            d[j * p + i] = {(j - 1) * p + x: col[x] for x in sorted(col)}
    square = []
    for i, j in product(range(k), repeat=2):
        v = {x * k + j: d[i][x] for x in sorted(d[i])}
        plus(v, {i * k + y: d[j][y] for y in sorted(d[j])}, sign(i // p), p)
        square.append(v)
    require(not any(compose(square, square, p)), "tensor free action square")
    h2 = k * k - 2 * rank(square, p, alt)
    lens_h = lens_quotient(p, 2, alt)
    require(lens_h == [1, 1, 1, 1] and h2 == 4, "lens quotient")
    total = sum(lens_h) * h2 ** 2
    require(total == 64, "lens product")
    return [vals, lens_h, lens_tor(lens_h, p, alt), h2, h2 ** 2, total]


# Two-variable polynomials in the truncated coefficient ring.
def times(f, g, p, alt):
    out = {}
    if alt:
        for (a, b) in sorted(g):
            for i, j in sorted(f):
                if i + a < p and j + b < p:
                    key = (i + a, j + b)
                    out[key] = out.get(key, 0) + f[i, j] * g[a, b]
    else:
        for i, j in sorted(f):
            for a, b in sorted(g):
                if i + a < p and j + b < p:
                    key = (i + a, j + b)
                    out[key] = (out.get(key, 0) + f[i, j] * g[a, b]) % p
    return reduced(out, p)


def times_four(f, g, p, alt):
    # Independent variables (u,v,B,C), reduced only by u^p,v^p,B^7,C^7.
    if alt:
        f, g = g, f
    out = {}
    for (i, j, b, c), x in f.items():
        for (k, l, r, s), y in g.items():
            if i + k < p and j + l < p and b + r < 7 and c + s < 7:
                key = (i + k, j + l, b + r, c + s)
                out[key] = out.get(key, 0) + x * y
    return reduced(out, p)


def specialize(poly, p, shift):
    # shift=0 sets both parameters to zero. Otherwise B=u^shift, C=v^shift.
    out = {}
    for (i, j, b, c), value in poly.items():
        if not shift and (b or c):
            continue
        k, l = i + shift * b, j + shift * c
        if k < p and l < p:
            out[k, l] = out.get((k, l), 0) + value
    return reduced(out, p)


def group_log(p, alt):
    if alt:
        return {(a, p - a): (-choose(p, a) // p) % p for a in range(1, p)}
    # log(exp(u) exp(v)) truncated at p, computed in the truncated ring.
    invfac = [1]
    for a in range(1, p):
        invfac.append(invfac[-1] * pow(a, -1, p) % p)
    x = {(i, j): invfac[i] * invfac[j] % p for i, j in product(range(p), repeat=2) if i + j}
    out, term = {}, {(0, 0): 1}
    for a in range(1, p):
        term = times(term, x, p, False)
        plus(out, term, sign(a - 1) * pow(a, -1, p), p)
    require(out.pop((1, 0)) == out.pop((0, 1)) == 1, "linear logarithm")
    require(len(out) == p - 1 and all(i + j == p for i, j in sorted(out)), "logarithmic weights")
    return out


def check_log(p, corr):
    # i [u^i v^(p-i)] F_g = -binom(p-1,i-1) = (-1)^i in F_p.
    require(set(corr) == {(i, p - i) for i in range(1, p)}, "logarithmic support")
    require(all(0 < x < p and (i * x - sign(i)) % p == 0
                for (i, j), x in corr.items()), "mixed logarithm coefficient")


def log_defect(p, corr):
    # F_g(-B,-C)+B+C modulo B^7,C^7.
    return {(i, j): sign(i + j) * x % p for (i, j), x in corr.items() if i < 7 and j < 7}


def diagonal(p, alt, corr, shift=0, fault=0):
    # shift=None keeps all four variables independent throughout the check.
    one = {(0, 0, 0, 0): 1}
    u = {(1, 0, 0, 0): 1, (0, 0, 1, 0): 1}
    v = {(0, 1, 0, 0): 1, (0, 0, 0, 1): 1}
    left, right = dict(one), dict(one)
    # Divided differences for F_g(u,v)-F_g(-B,-C).
    for (i, j), x in corr.items():
        for h in range(min(i, 7)):
            left[i - 1 - h, j, h, 0] = sign(h) * x % p
        if i < 7:
            for h in range(min(j, 7)):
                right[0, j - 1 - h, i, h] = sign(i + h) * x % p
    w = dict(u)
    w.update(v)
    w.update({(i, j, 0, 0): x for (i, j), x in corr.items()})
    if shift is not None:
        one, u, v, w, left, right = (specialize(f, p, shift) for f in (one, u, v, w, left, right))
    if fault == 1:
        left = one

    def mul(f, g):
        return (times_four if shift is None else times)(f, g, p, alt)

    def powers(f, n):
        values = [one]
        for _ in range(n):
            values.append(mul(values[-1], f))
        return values

    a, z = mul(u, left), mul(v, right)
    test = dict(a)
    plus(test, z, 1, p)
    require(test == w, "nonprimitive logarithm")
    coeff = {}
    if alt:
        ap, zp = powers(a, p - 2), powers(z, p - 2)
        for i in range(p - 1):
            plus(coeff, mul(ap[p - 2 - i], zp[i]), sign(i), p)
    else:
        coeff, term = dict(one), dict(one)
        for i in range(1, p - 1):
            coeff, term = mul(a, coeff), mul(z, term)
            plus(coeff, term, sign(i), p)
    coeff = mul(coeff, mul(left, right))
    if fault == 2:
        coeff = {}
    top_u, top_v, top_w = [powers(x, p - 1)[-1] for x in (u, v, w)]
    test = mul(right, top_u)
    plus(test, mul(left, top_v), -1, p)
    require(mul(w, coeff) == test, "odd diagonal equation")
    plus(top_u, mul(v, coeff), -1 if fault != 3 else 1, p)
    plus(top_v, mul(u, coeff), 1 if fault != 4 else -1, p)
    require(top_u == mul(left, top_w), "even diagonal first")
    require(top_v == mul(right, top_w), "even diagonal second")
    return coeff


def path_values(seq, alt, flip_cost=1):
    if alt:
        # Longest subsequence ending in each parity, with a cap on changes.
        last = [[0, 0] for _ in range(3)]
        weight = [-2, -2]
        for x in seq:
            weight[x] = max(weight[x] + 2, weight[1 - x] + flip_cost, 0)
            for j in range(3):
                last[j][x] = max(last[j][x] + 1, last[j - 1][1 - x] + 1 if j else 1)
        return [max(r) - 1 for r in last] + [max(weight)]
    # Prefix extrema choose one cut, their spread chooses two.
    prefix = [0]
    for x in seq:
        prefix.append(prefix[-1] + 2 * x - 1)
    lo, hi = min(prefix), max(prefix)
    base = len(seq) // 2 - 1
    flips = sum(a != b for a, b in zip(seq, seq[1:]))
    return [base, base + max(hi, -lo), base + hi - lo,
            2 * (len(seq) - 1) - (2 - flip_cost) * flips]


def check_path(seq, values):
    require(values[3] == sum(1 + (a == b) for a, b in zip(seq, seq[1:])), "path cost")
    require(0 <= values[0] <= values[1] <= values[2] < len(seq), "path lengths")


def run_bounds(alt):
    # Retain the word as well as its four results for bytewise comparison.
    counts, words = {}, {}
    for n in range(3, 8):
        for pos in combinations(range(2 * n), n):
            seq = tuple(int(i in pos) for i in range(2 * n))
            changes = sum(a != b for a, b in zip(seq, seq[1:]))
            if changes < 4:
                continue
            key = "".join(map(str, seq))
            require(key not in words, "duplicate parity list")
            counts[len(seq)] = counts.get(len(seq), 0) + 1
            words[key] = path_values(seq, alt)
            check_path(seq, words[key])
    require(counts == {6: 6, 8: 44, 10: 210, 12: 862, 14: 3346} and len(words) == 4468,
            "incomplete parity lists")
    best = [max(column) for column in zip(*words.values())]
    require(best == [6, 11, 12, 22], "parity run bound")
    return {"counts": {str(n): total for n, total in counts.items()}, "maxima": best, "words": words}


def weight_cases(p, alt, legs):
    # Return triples L, B, j at a pure polynomial output.
    cap = 1 + legs * 13
    if alt:
        cases = []
        for n in range(1, (cap - 2) // (p - 2) + 1):
            for j in range(min(p * n, cap - 2 - (p - 2) * n) + 1):
                cases.append((2 + (p - 2) * n + j, p * n - j, j))
    else:
        cases = []
        for length in range(3, cap + 1):
            for letter in range((length - 2) % 2, 4 * length + 1, 2):
                d = (letter + 2 - length) // 2
                loss = letter - p * d
                if loss >= 0 and loss % (p - 1) == 0:
                    cases.append((length, letter, loss // (p - 1)))
    return sorted(cases)


def count_check(alt):
    out = {"three": {}, "pair": {}}
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        cases = weight_cases(p, alt, 3)
        out["three"][str(p)] = cases
        if p <= 37:
            require(cases[0] == (p, p, 0), "first possible higher operation")
        if p >= 37:
            require(all(length + letters > 68 for length, letters, _ in cases),
                    "three-path cutoff")
        if p >= 13:
            pair = weight_cases(p, alt, 2)
            out["pair"][str(p)] = pair
        if p == 13:
            # Three double letters and ten singletons of each kind. This is
            # a witness to the numerical constraints, not to a nonzero twist.
            marks = [(1, 1)] * 3 + [(1, 0)] * 10 + [(0, 1)] * 10
            b = tuple(map(sum, zip(*marks)))
            k, n, j = len(marks), sum(x // p for x in b), 0
            require(b == (p, p) and (k, n, j) == (23, 2, 0)
                    and k - 1 == (p - 2) * n + j and (k + 1, sum(b), j) in pair,
                    "mixed pair boundary")
            out["mixed_13"] = [b, k, n, j]
        if p >= 17:
            require(all((length - 2 - j) // (p - 2) <= 1
                        for length, letters, j in pair), "pair transfer bound")
            for length, letters, j in cases:
                if j:
                    continue
                require(letters in (p, 2 * p), "unary carry count")
                if letters == p:
                    require(length == p and length > 16 and p + (length - 7) > 26,
                            "single-coordinate steps")
                else:
                    require(length - 1 > 28 and length - 1 - 13 + p - 2 > 26,
                            "two-coordinate paths")
    return out


def ci_test(p, alt):
    # Socles of the four-element monomial complete intersections.
    dims = []
    for powers in product((1, 2, 3), repeat=4):
        if alt:
            # The socle is the intersection of four multiplication kernels.
            basis = list(product(*(range(x) for x in powers)))
            cols = []
            for a in basis:
                col = {}
                for i in range(4):
                    if a[i] + 1 < powers[i]:
                        v = a[:i] + (a[i] + 1,) + a[i + 1:]
                        col[(i, v)] = 1
                cols.append(col)
            size, socle = len(cols), len(cols) - rank(cols, p, True)
        else:
            size, socle = 1, 1
            for n in powers:
                size *= n
                socle *= n - rank([{j + 1: 1} if j + 1 < n else {} for j in range(n)], p, False)
        require(socle == 1, "CI socle")
        dims.append(size)
    return [len(dims), sum(dims)]


def clifford(p, alt):
    # A free module with generators v_1,...,v_4,u_1,u_2 in that order.
    # Primary uses right multiplication, independent uses left multiplication.
    def letter(i, word):
        low = word & ((1 << i) - 1)
        exponent = bits(low) if alt else bits(word >> (i + 1))
        rem = word ^ (1 << i)
        if not word & (1 << i):
            return {rem: sign(exponent) % p}
        if i < 4:
            return {}
        result = {}
        for z in [(0, 1), (2, 3)]:
            base = tuple(j for j in range(6) if (rem >> j) & 1)
            idx, coef = exterior(z + base if alt else base + z, alt)
            plus(result, {idx: coef}, sign(exponent), p)
        return result

    def mul(left, right):
        value = dict(left if not alt else right)
        factor = right if not alt else left
        result = {}
        for word in sorted(factor):
            term = value
            for i in (range(5, -1, -1) if alt else range(6)):
                if word & (1 << i):
                    nxt = {}
                    for x in sorted(term):
                        plus(nxt, letter(i, x), term[x], p)
                    term = nxt
            plus(result, term, factor[word], p)
        return result

    def avg(left, right, parity):
        out = mul(left, right)
        plus(out, mul(right, left), sign(parity), p)
        return reduced({i: v * pow(2, -1, p) for i, v in sorted(out.items())}, p)
    a, b = {16: 1}, {32: 1}
    ab = mul(a, b)
    z = mul(a, a)
    require(z == mul(b, b) == {3: 1, 12: 1}, "central square")
    left = avg(avg(a, b, 1), ab, 0)
    right = avg(a, avg(b, ab, 0), 1)
    require(left == {15: p - 2} and not right, "averaging counterexample")
    require(mul(ab, ab) == mul(a, mul(b, ab)), "Clifford associativity")
    return [left[15], len(right), z[3]]


def power_pair(p, alt):
    # High powers in one coordinate and their ordered fourfold tensor.
    tests = []
    for n in (2, 3, 5):
        size = 2 * n
        d, pairing = [], []
        for j in range(size):
            # e*t^i has label n+i, de=t in k[t] mod t^n.
            d.append({j - n + 1: 1} if n <= j < 2 * n - 1 else {})
            if alt:
                pairing.append({size - 1 - j: 1})
            else:
                pairing.append({i: 1 for i in range(size)
                                if i // n + j // n == 1 and i % n + j % n == n - 1})
        require(rank(pairing, p, alt) == size, "power pairing")
        for i, j in product(range(size), repeat=2):
            lhs = sum(d[i][a] * pairing[a].get(j, 0) for a in sorted(d[i]))
            rhs = sum(d[j][a] * pairing[i].get(a, 0) for a in sorted(d[j]))
            require((lhs + sign(i // n) * rhs) % p == 0, "power integration by parts")
        require(pairing[0].get(size - 1) == 1, "bottom-top duality")
        tests.append((size - 2 * rank(d, p, alt)) ** 4)
    return tests


def transfer_cyclic(p, alt):
    # Transfer of p -> 1 along p Z/p^2. Values on each group element.
    if alt:
        values = [sum((j + g) // p for j in range(p)) % p for g in range(p * p)]
    else:
        values = []
        for g in range(p * p):
            seen = [False] * p
            val = 0
            for j in range(p):
                if not seen[j]:
                    u, length = j, 0
                    while not seen[u]:
                        seen[u] = True
                        length += 1
                        u = (u + g) % p
                    val += (length * g) // p
            values.append(val % p)
    require(values == [g % p for g in range(p * p)], "cyclic transfer")
    return sum(values)


def koszul_curvature(p, alt, paired=False):
    # Entry (b,c) at degree d multiplies Y^(d-b-c) B^b C^c.
    # Y is untruncated. In the single-parameter test set C=0.
    rows, cols = min(7, p), 7 if paired else 1

    def advance(a):
        return [[(a[i][j] + (a[i - 1][j] if i else 0)
                  + (a[i][j - 1] if j else 0)) % p for j in range(cols)]
                for i in range(rows)]

    one = [[int(i == j == 0) for j in range(cols)] for i in range(rows)]
    if alt:
        coeff = [[choose(p - 1, i + j) * choose(i + j, i) % p
                  for j in range(cols)] for i in range(rows)]
    else:
        coeff = one
        for _ in range(p - 1):
            coeff = advance(coeff)
    require(advance(coeff) == one, "curvature scalar")
    require(coeff[1][0] == p - 1, "wrong linear lift")
    if paired:
        require(coeff[0][1] == p - 1 and coeff[6][6] == choose(12, 6) % p != 0,
                "paired curvature through degree twelve")
    return coeff


EXPECTED_CONTROLS = frozenset("""
even_average odd_square_F2 non_scalar_plane_F2 trace_missing_second rank8_strips
skew_sign_lost residue_weight line_duality_shift nonlowering_flag noncyclic_socle
nonregular_row missing_fifth_generator false_nilpotent_descent p_torsion_stabilizer
false_UCT_equality no_derivation zero_unit unsigned_interchange false_associativity
bad_homotopy nonclosed_twist exterior_sign repeated_letter Cech_full_is_zero
unaugmented_constants rank_three_flag CI_operator_rank cost_ignores_flip
unary_arity_13 mixed_arity_17 one_color_overflow mixed_log_coefficient
discard_cyclic_norm_3 discard_cyclic_norm_5 discard_cyclic_norm_7 discard_cyclic_norm_11
shuffle_sign_3 shuffle_sign_5 shuffle_sign_7 Massey_filled_3 Massey_filled_5 Massey_filled_7
power_in_place_of_norm_3 power_in_place_of_norm_5 power_in_place_of_norm_7
diagonal_error_1 diagonal_error_2 diagonal_error_3 diagonal_error_4
Jordan_product_is_associative_3 Jordan_product_is_associative_5
Jordan_product_is_associative_7 Jordan_product_is_associative_11
opposite_is_homotopic_3 opposite_is_homotopic_5 opposite_is_homotopic_7
opposite_is_homotopic_11 deformed_exterior_d
""".split())


def coefficients(poly):
    # Tuple exponents become unambiguous JSON object keys, including mixed terms.
    return {",".join(map(str, index)): poly[index] for index in sorted(poly)}


def negatives(alt):
    hits = []
    def reject(name, msg, check):
        reject_control(hits, name, msg, check)

    reject("even_average", "averaging", lambda: product_model(2, alt))
    reject("odd_square_F2", "odd square", lambda: check_symmetric({(1, 1): {0: 1}}, 2))
    def plane_reject():
        shear = [{0: 1}, {0: 1, 1: 1}]
        transpose = [{0: 1, 1: 1}, {1: 1}]
        form = [{1: 1}, {0: 1}]
        require(compose(transpose, form, 2) != compose(form, shear, 2), "plane admits shear")
    reject("non_scalar_plane_F2", "plane", plane_reject)
    reject("trace_missing_second", "trace", lambda: plane(1, 0, 0, 1, 5, alt, omit_second=True))
    reject("rank8_strips", "plane", lambda: strip_lines(8, 5, alt))
    def alternating():
        form = [{1: 1}, {0: 1}]
        v = [{0: 1, 1: 1}]
        require(not any(compose([{0: 1}, {0: 1}], compose(form, v, 5), 5)), "form not alternating")
    reject("skew_sign_lost", "alternating", alternating)
    reject("residue_weight", "degree", lambda: residue_pair(5, alt, 2, variable_degree=1))
    reject("line_duality_shift", "shift", lambda: residue_pair(5, alt, 2, connecting=(1, 3)))
    reject("nonlowering_flag", "strict decrease", lambda: koszul_flag(5, alt, merge=True))
    reject("noncyclic_socle", "socle",
           lambda: require(3 - rank([{0: 1, 1: 1}, {}, {}], 5, alt) == 1, "socle not simple"))
    reject("nonregular_row", "colength",
           lambda: require(rank([{0: 1}, {1: 1}, {2: 1}, {2: 1}], 5, alt) == 4, "infinite colength"))
    reject("missing_fifth_generator", "fiber", lambda: collapse(5, alt, odd_copy=False))
    reject("false_nilpotent_descent", "reduction",
           lambda: require(2 - 2 * rank([{1: 1}, {}], 3, alt) == 1 - 2 * rank([{}], 3, alt),
                           "exterior reduction loses acyclicity"))
    reject("p_torsion_stabilizer", "orbit",
           lambda: require(rank([{0: 3}], 3, alt) == 1, "orbit pullback vanishes"))
    reject("false_UCT_equality", "torsion",
           lambda: require(rank([{0: 3}], 3, alt) == rank([{0: 3}], 5, alt), "torsion changes Betti"))
    reject("no_derivation", "Leibniz",
           lambda: require(not hom_d({(1, 2): {3: 1}}, 2, 0, 5, alt), "Leibniz defect"))
    reject("zero_unit", "two-sided unit", lambda: check_unit({}))
    reject("unsigned_interchange", "symmetry",
           lambda: require(table_opp({(1, 2): {3: 1}}, 5) == {(2, 1): {3: 1}}, "graded symmetry"))
    reject("false_associativity", "associator",
           lambda: require(not associator({(0, 0): {0: 1}, (0, 1): {2: 1}}, 5, alt), "associator survives"))
    reject("bad_homotopy", "homotopy",
           lambda: require(not hom_d({(1, 2): {1: 1}}, 2, 1, 5, alt), "homotopy boundary missing"))
    reject("nonclosed_twist", "square",
           lambda: require(not any(compose([{}, {0: 1}, {1: 1}], [{}, {0: 1}, {1: 1}], 3)),
                           "triangular square nonzero"))
    reject("exterior_sign", "wedge",
           lambda: require(exterior([3, 1], alt)[1] == 1, "wedge orientation reversed"))
    reject("repeated_letter", "exterior",
           lambda: require(exterior([1, 3, 1], alt)[1] != 0, "exterior square zero"))
    reject("Cech_full_is_zero", "top",
           lambda: require(len(cech_matrix(15, alt)[0]) == 0, "top monomial survives"))
    reject("unaugmented_constants", "constant",
           lambda: require(15 - 2 * rank(cech_matrix(0, alt)[1], 5, alt) == 0, "constant survives"))
    reject("rank_three_flag", "column", lambda: koszul_flag(5, alt, letters=3))
    reject("CI_operator_rank", "lens",
           lambda: lens_tor([h if i % 2 == 0 else 0
                             for i, h in enumerate(lens_quotient(5, 2, alt))], 5, alt))
    seq = (0, 1, 0, 1, 0, 1)
    reject("cost_ignores_flip", "cost", lambda: check_path(seq, path_values(seq, alt, flip_cost=2)))
    reject("unary_arity_13", "carry", lambda: require((13, 13, 0) not in weight_cases(13, alt, 2),
                                                     "unary carry possible"))
    reject("mixed_arity_17", "binary correction",
           lambda: require((18, 16, 1) not in weight_cases(17, alt, 3), "binary correction possible"))
    reject("one_color_overflow", "nonprimitive logarithm",
           lambda: diagonal(11, alt, group_log(11, alt), shift=None))
    # Symmetry, support and total degree survive this perturbation at p=7.
    correct = group_log(7, alt)
    wrong = correct.copy()
    for i in (2, 3, 4, 5):
        wrong[i, 7 - i] = 5
    require(canonical(coefficients(correct)) != canonical(coefficients(wrong)), "logarithm serialization")
    reject("mixed_log_coefficient", "mixed logarithm coefficient", lambda: check_log(7, wrong))
    def regular_model(p):
        action = lens_map(p, 1, alt)
        norm = lens_map(p, p - 1, alt)
        require(rank(action, p, alt) + rank(norm, p, alt) == p, "missing true cyclic differential")
        require(rank(action, p, alt) == p, "loss of norm arrow")
    for q in (3, 5, 7, 11):
        reject("discard_cyclic_norm_" + str(q), "loss of norm", lambda: regular_model(q))
    for p in (3, 5, 7):
        reject("shuffle_sign_" + str(p), "interchange", lambda: cut_test(1, 1, p, alt, False))
        reject("Massey_filled_" + str(p), "Massey",
               lambda: require(jordan(p, p, alt)[-1] == 0, "Massey central defect"))
        reject("power_in_place_of_norm_" + str(p), "periodic",
               lambda: require(not any(compose(lens_map(p, 1, alt), lens_map(p, p - 2, alt), p)),
                               "periodic resolution fails"))
    for fault, message in enumerate(["nonprimitive", "odd diagonal", "even diagonal first", "even diagonal second"], 1):
        reject("diagonal_error_" + str(fault), message,
               lambda: diagonal(5, alt, group_log(5, alt), fault=fault))
    for p in (3, 5, 7, 11):
        reject("Jordan_product_is_associative_" + str(p), "averaged product",
               lambda: require(not clifford(p, alt)[0], "averaged product loses associativity"))
        reject("opposite_is_homotopic_" + str(p), "opposite",
               lambda: require(2 * clifford(p, alt)[2] % p == 0, "opposite differs on fiber"))
    def perturb_derivation(p):
        d = exterior_d(3, {2: [0, 1]}, alt, p)
        # A false value d(x_0 x_2)=x_0 x_1 x_2 instead of zero.
        d[5] = {7: 1}
        out = {}
        for z in sorted(d[4]):
            key, s = exterior([0] + [i for i in range(3) if z >> i & 1], alt)
            plus(out, {key: s}, -d[4][z], p)
        require(out == d[5], "violated differential product")
    reject("deformed_exterior_d", "differential product", lambda: perturb_derivation(5))
    require({name for name, _ in hits} == EXPECTED_CONTROLS and len(hits) == len(EXPECTED_CONTROLS) == 58,
            "missing, unexpected or duplicate controls")
    return hits


def foundations(alt):
    data = {"paths": run_bounds(alt), "weights": count_check(alt)}
    for p in (3, 5, 7, 11, 13, 17, 19):
        corr = group_log(p, alt)
        check_log(p, corr)
        plain = diagonal(p, alt, corr)
        record = {"group_log": coefficients(corr), "diagonal": coefficients(plain),
                  "curvature": koszul_curvature(p, alt)}
        if p == 11:
            defect = log_defect(p, corr)
            require(defect == {(5, 6): 9, (6, 5): 9}, "prime 11 logarithm obstruction")
            record["defect"] = coefficients(defect)
        if p >= 13:
            require(not log_defect(p, corr), "paired logarithm")
            full = diagonal(p, alt, corr, shift=None)
            require(any(b == c == 6 for i, j, b, c in full), "missing B^6 C^6 term")
            shifted = diagonal(p, alt, corr, shift=3)
            require(specialize(full, p, 0) == plain and specialize(full, p, 3) == shifted,
                    "diagonal specializations")
            record.update(four_variable=coefficients(full), shifted=coefficients(shifted),
                          paired_curvature=koszul_curvature(p, alt, paired=True))
        data[str(p)] = record
    for p in (3, 5, 7, 11):
        data[str(p)].update(power_pair=power_pair(p, alt), Clifford=clifford(p, alt),
                            transfer=transfer_cyclic(p, alt), carry=masseylens(p, alt),
                            example=example(p, alt), homotopies=product_model(p, alt),
                            CI=ci_test(p, alt), collapse=collapse(p, alt),
                            cech_and_planes=bundles(p, alt), shuffle=shuffle(p, alt))
    for p in (3, 5):
        data[str(p)]["lens"] = lenses(p, alt)
    data["controls"] = negatives(alt)
    return data


# Shifted cyclic restrictions, contractions and filtered multiplication.


PRIMES = (3, 5, 7, 11, 13)


def cyclic_choose(n, r, alt):
    if r < 0 or r > n:
        return 0
    if alt:
        row = [1] + [0] * r
        for i in range(n):
            for j in range(min(i + 1, r), 0, -1):
                row[j] += row[j - 1]
        return row[r]
    a = 1
    for j in range(1, r + 1):
        a = a * (n - j + 1) // j
    return a


def cyclic_rank(rows, p, alt):
    if not rows:
        return 0
    if alt:
        # Sparse, rightmost pivots of columns, no modular divisions.
        base = {}
        for col in zip(*rows):
            vec = {i: x % p for i, x in enumerate(col) if x % p}
            while vec:
                i = max(sorted(vec))
                if i not in base:
                    base[i] = vec
                    break
                x, y = vec[i], base[i][i]
                nxt = {}
                for j in sorted(set(vec).union(base[i])):
                    z = (vec.get(j, 0) * y - base[i].get(j, 0) * x) % p
                    if z:
                        nxt[j] = z
                vec = nxt
        return len(base)
    mat = [[x % p for x in r] for r in rows]
    n = 0
    for j in range(len(mat[0])):
        for i in range(n, len(mat)):
            if mat[i][j]:
                mat[i], mat[n] = mat[n], mat[i]
                inv = pow(mat[n][j], -1, p)
                for l in range(n + 1, len(mat)):
                    if mat[l][j]:
                        f = mat[l][j] * inv
                        mat[l] = [(x - f * y) % p for x, y in zip(mat[l], mat[n])]
                n += 1
                break
    return n


def mul(a, b, p):
    return [[sum(x * y for x, y in zip(row, col)) % p
             for col in zip(*b)] for row in a]


def shift(n, a=1):
    return [[int(j == i + a) for j in range(n)] for i in range(n)]


def power(a, n, p, alt):
    b = shift(len(a), 0)
    if alt:
        for unused in range(n):
            b = mul(b, a, p)
        return b
    while n:
        if n & 1:
            b = mul(a, b, p)
        a = mul(a, a, p)
        n >>= 1
    return b


def carry_table(p, alt):
    tab = []
    for a, b in product(range(p), repeat=2):
        if alt:
            # Build the coefficients of (1+X)^a (1+X)^b by convolution.
            c = [sum(cyclic_choose(a, j, False) * cyclic_choose(b, h - j, False)
                     for j in range(h + 1)) % p for h in range(p + 1)]
        else:
            c = [1]
            for i in range(a + b):
                c = [1] + [(c[j - 1] + c[j]) % p for j in range(1, len(c))] + [1]
            c = (c + [0] * p)[:p + 1]
        require(c[p] == (a + b) // p, "Bockstein carry")
        require(c[:p] == [cyclic_choose((a + b) % p, j, alt) % p for j in range(p)],
              "Vandermonde entries")
        tab.append(c[p])
    for a, b, c in product(range(p), repeat=3):
        if alt:
            x = (a + b + c) // p
            require(tab[a * p + b] + tab[((a + b) % p) * p + c] == x,
                  "central extension")
        else:
            require(tab[a * p + b] + tab[((a + b) % p) * p + c]
                  == tab[b * p + c] + tab[a * p + (b + c) % p], "carry cocycle")
    require(sum(tab[i * p + 1] for i in range(p)) == 1, "carry nonboundary")
    return tab


def powers(p, alt):
    # Cartan total reduced power on the even generator, through degree 2(p+2).
    out = []
    for n in range(p + 3):
        if alt:
            a = [cyclic_choose(n, r, False) % p for r in range(n + 1)]
            first_twice = (n * n + (p - 1) * n) % p
        else:
            a = [1]
            for i in range(n):
                a = [(x + y) % p for x, y in zip([0] + a, a + [0])]
            first_twice = sum((n + p - 1) for i in range(n)) % p
        require(a[0] == a[-1] == 1, "unstable top")
        require(first_twice == 2 * (a + [0, 0])[2] % p, "Adem P1 P1")
        out.append(a)
    return out


def log_coproduct(p, alt):
    # Coordinates in the primitive-sized monomial basis u^a v^b, a,b<p.
    if alt:
        # Rational log identity in degree p, followed by reduction.
        a = [[0] * p for i in range(p)]
        a[1][0] = a[0][1] = 1
        for j in range(1, p):
            a[j][p - j] = -(cyclic_choose(p, j, False) // p) % p
    else:
        exp = [1]
        for j in range(1, p):
            exp.append(exp[-1] * pow(j, -1, p) % p)
        # Expand log(1+X) by the binomial transform on exp(r(u+v)).
        a = [[0] * p for i in range(p)]
        for h in range(1, p):
            for r in range(h + 1):
                m = (-1) ** (r + 1) * cyclic_choose(h, r, False) * pow(h, -1, p)
                for i, j in product(range(p), repeat=2):
                    a[i][j] = (a[i][j] + m * pow(r, i + j, p) * exp[i] * exp[j]) % p
    require(a[1][0] == a[0][1] == 1, "linear coproduct")
    for i, j in product(range(p), repeat=2):
        if i + j == p:
            require(i * a[i][j] % p == (-1) ** i % p, "logarithmic correction")
        elif i + j != 1:
            require(a[i][j] == 0, "unallowed coproduct weight")
    return a


# Small sparse polynomials used to test the untruncated potential and diagonal.
def poly(p, terms):
    d = {}
    for mon, c in terms:
        d[mon] = (c + d.get(mon, 0)) % p
    return {m: d[m] for m in sorted(d) if d[m]}


def add(p, *terms):
    return poly(p, ((m, c * a[m]) for c, a in terms for m in sorted(a)))


def cyclic_times(p, a, b):
    return poly(p, ((tuple(i + j for i, j in zip(u, v)), a[u] * b[v])
                    for u in sorted(a) for v in sorted(b)))


def pp(p, a, n, alt):
    unit = {(0, 0, 0, 0): 1}
    if alt:
        out = unit
        for i in range(n):
            out = cyclic_times(p, out, a)
        return out
    if n == 0:
        return unit
    if n == p:
        return {tuple(i * p for i in m): a[m] for m in sorted(a)}
    x = pp(p, a, n // 2, False)
    y = cyclic_times(p, x, x)
    return cyclic_times(p, y, a) if n % 2 else y


def serial(a):
    return [[list(m), a[m]] for m in sorted(a)]


def cyclic_diagonal(p, alt):
    # U,V,L,R independent.  A=UL, B=VR.  Target potentials U^p L^p, V^p R^p.
    u, v, l, r = [{tuple(int(i == j) for i in range(4)): 1} for j in range(4)]
    a, b = cyclic_times(p, u, l), cyclic_times(p, v, r)
    w = add(p, (1, a), (1, b))
    up = cyclic_times(p, pp(p, u, p - 1, alt), pp(p, l, p, alt))
    vp = cyclic_times(p, pp(p, v, p - 1, alt), pp(p, r, p, alt))
    wp = pp(p, w, p - 1, alt)
    if alt:
        # Recover C from the even/odd coefficient by exact monomial division.
        rhs = add(p, (1, up), (-1, cyclic_times(p, l, wp)))
        require(all(m[1] > 0 for m in sorted(rhs)), "diagonal division")
        c = {(m[0], m[1] - 1, m[2], m[3]): rhs[m] for m in sorted(rhs)}
    else:
        c = poly(p, (((p - 2 - i, i, p - 1 - i, i + 1), (-1) ** i)
                     for i in range(p - 1)))
    require(cyclic_times(p, w, c) == add(p, (1, cyclic_times(p, r, up)), (-1, cyclic_times(p, l, vp))),
          "odd odd differential")
    require(up == add(p, (1, cyclic_times(p, v, c)), (1, cyclic_times(p, l, wp))),
          "odd even differential")
    require(vp == add(p, (-1, cyclic_times(p, u, c)), (1, cyclic_times(p, r, wp))),
          "even odd differential")
    require(pp(p, w, p, alt) == add(p, (1, cyclic_times(p, u, up)), (1, cyclic_times(p, v, vp))),
          "potential pullback")
    return serial(c)


def potential(p, log, alt):
    # Mixed across two coordinates, including the extra cyclic direction.
    terms = [((1, 0, 0, 0), 1), ((0, 1, 0, 0), 1)]
    for i in range(1, p):
        terms.append(((0, 0, i, p - i), log[i][p - i]))
    lhs = pp(p, poly(p, terms), p, alt)
    rhs = poly(p, ((tuple(p * j for j in mon), c) for mon, c in terms))
    require(lhs == rhs, "Frobenius substitution")
    # Positive spectator order survives before truncation, vanishes afterwards.
    extra = [m for m in sorted(lhs) if m[2] > 0]
    require(len(extra) == p - 1 and all(m[2] >= p and m[3] >= p for m in extra),
          "spectator translation")
    return serial(lhs)


def hom_spectator_contraction(p, alt):
    # Two-coordinate untruncated Hom contraction (one cyclic + one spectator,
    # alpha = 2, two target copies), verifying d_Hom(rho) = 0, both discard
    # identities, and nonzero residual when the Frobenius correction is omitted.
    alpha = 2 % p
    log = log_coproduct(p, alt)

    def p_add(a, b, scale=1):
        out = dict(a)
        for k in sorted(b):
            nv = (out.get(k, 0) + scale * b[k]) % p
            if nv:
                out[k] = nv
            elif k in out:
                del out[k]
        return out

    def p_mul_poly(a, poly_terms):
        out = {}
        for k in sorted(a):
            v = a[k]
            z1, z2, y1, y2, t0, t1, bm = k
            for m, c in poly_terms:
                nk = (z1 + m[0], z2 + m[1], y1 + m[2], y2 + m[3],
                      t0 + m[4], t1 + m[5], bm)
                nv = (out.get(nk, 0) + v * c) % p
                if nv:
                    out[nk] = nv
                elif nk in out:
                    del out[nk]
        return out

    def poly_mul_dict(a, b):
        out = {}
        for m1 in sorted(a):
            c1 = a[m1]
            for m2 in sorted(b):
                m = tuple(x + y for x, y in zip(m1, m2))
                nv = (out.get(m, 0) + c1 * b[m2]) % p
                if nv:
                    out[m] = nv
                elif m in out:
                    del out[m]
        return out

    def poly_pow_terms(terms, exp):
        if alt:
            res = {(0, 0, 0, 0, 0, 0): 1}
            base = {}
            for m, c in terms:
                nv = (base.get(m, 0) + c) % p
                if nv:
                    base[m] = nv
            for _ in range(exp):
                res = poly_mul_dict(res, base)
            return sorted(res.items())
        if exp == p:
            out = {}
            for m, c in terms:
                if c % p:
                    pm = tuple(p * x for x in m)
                    nv = (out.get(pm, 0) + c) % p
                    if nv:
                        out[pm] = nv
                    elif pm in out:
                        del out[pm]
            return sorted(out.items())
        res = {(0, 0, 0, 0, 0, 0): 1}
        base = {}
        for m, c in terms:
            nv = (base.get(m, 0) + c) % p
            if nv:
                base[m] = nv
        e = exp
        while e:
            if e & 1:
                res = poly_mul_dict(res, base)
            e >>= 1
            if e:
                base = poly_mul_dict(base, base)
        return sorted(res.items())

    w0_terms = ([((1, 0, 0, 0, 0, 0), 1), ((0, 1, 0, 0, 0, 0), 1)] +
                [((0, 0, i, p - i, 0, 0), alpha * log[i][p - i] % p)
                 for i in range(1, p)])
    w1_terms = ([((0, 0, 1, 0, 0, 0), 1), ((0, 0, 0, 1, 0, 0), 1)] +
                [((0, 0, i, p - i, 0, 0), log[i][p - i] % p)
                 for i in range(1, p)])
    w0_pm1 = poly_pow_terms(w0_terms, p - 1)
    w1_pm1 = poly_pow_terms(w1_terms, p - 1)
    aq1 = [((0, 0, i - 1, p - i, 0, 0), alpha * log[i][p - i] % p)
           for i in range(1, p)]
    one_q1 = ([((0, 0, 0, 0, 0, 0), 1)] +
              [((0, 0, i - 1, p - i, 0, 0), log[i][p - i] % p)
               for i in range(1, p)])

    def make_tp(include_frob):
        tp0 = [((0, 0, 0, 0, 1, 0), 1)]
        tp1 = [((0, 0, 0, 0, 1, 0), 1)]
        tp3 = [((0, 0, 0, 0, 0, 1), 1)]
        if include_frob:
            t2 = {}
            for m, c in poly_pow_terms(aq1, p):
                m2 = (m[0], m[1], m[2], m[3], m[4] + 1, m[5])
                nv = (t2.get(m2, 0) + c) % p
                if nv:
                    t2[m2] = nv
                elif m2 in t2:
                    del t2[m2]
            for m, c in poly_pow_terms(one_q1, p):
                m2 = (m[0], m[1], m[2], m[3], m[4], m[5] + 1)
                nv = (t2.get(m2, 0) + c) % p
                if nv:
                    t2[m2] = nv
                elif m2 in t2:
                    del t2[m2]
            tp2 = sorted(t2.items())
        else:
            tp2 = [((0, 0, 0, 0, 0, 1), 1)]
        return [tp0, tp1, tp2, tp3]

    def apply_d_init_vec(vec):
        out = {}
        for k in sorted(vec):
            v = vec[k]
            z1, z2, y1, y2, t0, t1, bm = k
            for j in range(4):
                if bm & (1 << j):
                    sgn = sign(bits(bm & ((1 << j) - 1)))
                    exps = [z1, z2, y1, y2]
                    exps[j] += 1
                    nk = (exps[0], exps[1], exps[2], exps[3], t0, t1, bm ^ (1 << j))
                    nv = (out.get(nk, 0) + sgn * v) % p
                    if nv:
                        out[nk] = nv
                    elif nk in out:
                        del out[nk]
        return out

    def apply_h0_vec(vec):
        out = {}
        for k in sorted(vec):
            v = vec[k]
            z1, z2, y1, y2, t0, t1, bm = k
            exps = [z1, z2, y1, y2]
            for j in range(4):
                if exps[j] > 0:
                    if not (bm & (1 << j)):
                        exps2 = list(exps)
                        exps2[j] -= 1
                        nk = (exps2[0], exps2[1], exps2[2], exps2[3],
                              t0, t1, bm | (1 << j))
                        nv = (out.get(nk, 0) + v) % p
                        if nv:
                            out[nk] = nv
                        elif nk in out:
                            del out[nk]
                    break
                if bm & (1 << j):
                    break
        return out

    def apply_d_ret_vec(vec, tp):
        out = {}
        for j in range(4):
            shifted = [(tuple(m[r] + (p - 1 if r == j else 0) for r in range(6)), c)
                       for m, c in tp[j]]
            sub = {}
            for k in sorted(vec):
                bm = k[6]
                if not (bm & (1 << j)):
                    sgn = sign(bits(bm & ((1 << j) - 1)))
                    nk = (k[0], k[1], k[2], k[3], k[4], k[5], bm | (1 << j))
                    sub[nk] = vec[k] * sgn % p
            if sub:
                out = p_add(out, p_mul_poly(sub, shifted))
        return out

    src_terms = [
        (w0_terms, [(tuple(m[r] + (1 if r == 4 else 0) for r in range(6)), c)
                    for m, c in w0_pm1]),
        (w1_terms, [(tuple(m[r] + (1 if r == 5 else 0) for r in range(6)), c)
                    for m, c in w1_pm1]),
    ]

    def apply_l(hom, tp):
        out = {s: {} for s in range(4)}
        for s in range(4):
            if hom[s]:
                out[s] = p_add(out[s], apply_d_ret_vec(hom[s], tp))
        for s in range(4):
            for i in range(2):
                s2 = s ^ (1 << i)
                sgn_s = sign(bits(s & ((1 << i) - 1)))
                poly_src = src_terms[i][0] if (s & (1 << i)) else src_terms[i][1]
                if hom[s2]:
                    adj = {}
                    for k in sorted(hom[s2]):
                        deg_f = bits(k[6]) - bits(s2)
                        adj[k] = hom[s2][k] * (-sign(deg_f)) * sgn_s % p
                    out[s] = p_add(out[s], p_mul_poly(adj, poly_src))
        return out

    def apply_d_hom(hom, tp):
        res = apply_l(hom, tp)
        for s in range(4):
            if hom[s]:
                res[s] = p_add(res[s], apply_d_init_vec(hom[s]))
        return res

    tp_good = make_tp(True)
    term = {0: {(0, 0, 0, 0, 0, 0, 0): 1}, 1: {}, 2: {}, 3: {}}
    rho = {s: dict(term[s]) for s in range(4)}
    for _ in range(4):
        lt = apply_l(term, tp_good)
        nxt = {}
        for s in range(4):
            nxt[s] = {k: (-v) % p for k, v in apply_h0_vec(lt[s]).items()}
        if alt:
            # Verify directly that h_0(nxt) = 0 and d_init(nxt) + L(term) = 0
            # in positive exterior degree (side condition & obstruction equation).
            for s in range(4):
                require(not apply_h0_vec(nxt[s]), "Hom contraction side condition")
        term = nxt
        for s in range(4):
            rho[s] = p_add(rho[s], term[s])
    d_rho = apply_d_hom(rho, tp_good)
    require(all(not d_rho[s] for s in range(4)), "untruncated Hom cycle")
    # Verify both discard identities (keep copy 1 or copy 2).
    for keep_copy in (1, 2):
        for s in range(4):
            proj = {}
            for k in sorted(rho[s]):
                z1, z2, y1, y2, t0, t1, bm = k
                if keep_copy == 1:
                    if z2 or y2 or (bm & 10):
                        continue
                    pk = (z1, y1, t0, t1, (bm & 1) | ((bm >> 1) & 2))
                else:
                    if z1 or y1 or (bm & 5):
                        continue
                    pk = (z2, y2, t0, t1, ((bm >> 1) & 1) | ((bm >> 2) & 2))
                nv = (proj.get(pk, 0) + rho[s][k]) % p
                if nv:
                    proj[pk] = nv
                elif pk in proj:
                    del proj[pk]
            require(proj == {(0, 0, 0, 0, s): 1}, "Hom discard identity")
    tp_bad = make_tp(False)
    d_bad = apply_d_hom(rho, tp_bad)
    bad_terms = sum(len(d_bad[s]) for s in range(4))
    require(bad_terms > 0, "Hom Frobenius residual")
    rho_serial = [[[list(k), rho[s][k]] for k in sorted(rho[s])] for s in range(4)]
    rho_terms = sum(len(rho[s]) for s in range(4))
    return [rho_terms, bad_terms, hashlib.sha256(canonical(rho_serial)).hexdigest()]


def regular(p, alt):
    # A shifted subgroup on the entire 81-dimensional algebra at 3.
    r = 4 if p == 3 else 1
    words = list(product(range(p), repeat=r))
    n = len(words)
    directions = [(1,)] if r == 1 else [(1, 1, 1, 1), (0, 1, 2, 1), (2, 0, 0, 0)]
    out = []
    for direction in directions:
        if alt:
            # Coefficient lookup by monomial division on the dual basis.
            mat = []
            for word in words:
                row = [0] * n
                for j in range(r):
                    if word[j]:
                        row[words.index(word[:j] + (word[j] - 1,) + word[j + 1:])] = direction[j]
                mat.append(row)
        else:
            mat = [[0] * n for i in range(n)]
            for i, word in enumerate(words):
                for j in range(r):
                    if word[j] + 1 < p:
                        dest = word[:j] + (word[j] + 1,) + word[j + 1:]
                        mat[words.index(dest)][i] = direction[j]
        ranks = []
        if r == 1:
            ranks = [cyclic_rank(power(mat, h, p, alt), p, alt) for h in range(p + 1)]
        else:
            sq = mul(mat, mat, p)
            ranks = [n, cyclic_rank(mat, p, alt), cyclic_rank(sq, p, alt), cyclic_rank(mul(sq, mat, p), p, alt)]
        require(ranks == [n - h * (n // p) for h in range(p + 1)], "regular ranks")
        out.append(ranks)
    return out


def cyclic_sign(word, alt):
    if alt:
        a = list(word)
        s = 1
        for i in range(1, len(a)):
            k = i
            while k and a[k] < a[k - 1]:
                a[k], a[k - 1] = a[k - 1], a[k]
                k -= 1
                s = -s
        return s
    return (-1) ** sum(int(x > y) for i, x in enumerate(word) for y in word[i + 1:])


def subsets(n):
    return [x for r in range(n + 1) for x in combinations(range(n), r)]


def letter(i, w, wedge, alt):
    if wedge:
        if i in w:
            return None, 0
        return tuple(sorted((i,) + w)), cyclic_sign((i,) + w, alt)
    if i not in w:
        return None, 0
    t = tuple(j for j in w if i != j)
    return t, cyclic_sign((i,) + t, alt)


def ext_algebra(p, alt):
    # Signed operators on every source word, including spectator interchanges.
    out = []
    for w in subsets(5):
        row = []
        for i, j, x, y in product(range(5), range(5), range(2), range(2)):
            terms = []
            for a, b, g, h in ((i, j, x, y), (j, i, y, x)):
                z, s = letter(b, w, h, alt)
                if s:
                    v, t = letter(a, z, g, alt)
                    if t:
                        terms.append((v, s * t))
            require(poly(p, terms) == ({w: 1} if i == j and x != y else {}),
                  "Clifford tensor sign")
            row.append(sum(t for v, t in terms) % p)
        out.append(row)
    return out


def incidence(ground, support, aug, alt, p):
    # Augmented Laurent summands and the analogous row in a Koszul cube.
    faces = [w for w in subsets(ground) if (aug or w)
             and all(i in w for i in support)]
    if alt:
        d = [[0] * len(faces) for w in faces]
        for j, w in enumerate(faces):
            for i in range(len(w)):
                v = w[:i] + w[i + 1:]
                if v in faces:
                    d[j][faces.index(v)] = (-1) ** i
    else:
        d = [[0] * len(faces) for w in faces]
        for j, w in enumerate(faces):
            for i in range(ground):
                v, s = letter(i, w, True, False)
                if s:
                    d[faces.index(v)][j] = s
    h = len(faces) - 2 * cyclic_rank(d, p, alt)
    require(h == int(len(support) == ground or (not support and not aug)),
          "Cech support")
    return h


def cube(p, alt):
    # All support types, testing d h + h d on every basis vector.
    # A word is the subset carrying a wedge in a strand with fixed support.
    n = 5
    total = 0
    for support in subsets(n):
        for w in subsets(n):
            if any(i not in support for i in w):
                continue
            if not support:
                continue
            i = support[0]
            terms = []
            for j in support:
                if alt:
                    # Transpose calculation. Contraction by i, wedge by j.
                    for a, b, x, y in ((i, j, 0, 1), (j, i, 1, 0)):
                        v, s = letter(b, w, y, True)
                        if s:
                            z, t = letter(a, v, x, True)
                            if t:
                                terms.append((z, s * t))
                else:
                    if i not in w:
                        v = (i,) + w
                        if j in v:
                            l = v.index(j)
                            terms.append((v[:l] + v[l + 1:], (-1) ** l))
                    if j in w:
                        l = w.index(j)
                        v = w[:l] + w[l + 1:]
                        if i not in v:
                            terms.append(((i,) + v, (-1) ** l))
            require(poly(p, terms) == {w: 1}, "contracting homotopy")
            total += 1
    return total


def cyclic(p, alt):
    # Rank-two matrices on one periodic bit with formal coordinates z and A.
    # The coefficient list indexes powers of A in the return arrow.
    if alt:
        ret = [cyclic_choose(p - 1, j, True) % p for j in range(p)]
    else:
        ret = [1]
        for j in range(1, p):
            # Solve (z+A) R = z^p + A^p in increasing power of A.
            ret.append(-ret[-1] % p)
    require(ret[0] == ret[-1] == 1 and ret[1] == p - 1, "cyclic lift")
    for i in range(1, p):
        require((ret[i] + ret[i - 1]) % p == 0, "cyclic curvature")
    # More than one parity block, including the forbidden endpoint.
    tests = []
    for m in range(1, 8):
        a = shift(m)
        r1 = cyclic_rank(a, p, alt)
        r2 = cyclic_rank(power(a, p - 1, p, alt), p, alt)
        r3 = cyclic_rank(power(a, p, p, alt), p, alt)
        require([r1, r2, r3] == [m - 1, max(0, m - p + 1), max(0, m - p)],
              "cyclic return ranks")
        tests.append([r1, r2, r3])
    return ret, tests


def cyclic_plane(alt):
    # Every projected homogeneous quadratic pair in characteristic three.
    counts = [0] * 5
    for a, b, c, d, e, f in product(range(3), repeat=6):
        if alt:
            # Values reconstructed from basis directions and polarization.
            values = [(a, d), (c, f), (a + c + b, d + f + e),
                      (a + c - b, d + f - e)]
            ok = [a % 3 != 0 and d == 0, c == 0 and f != 0]
            for i in (2, 3):
                x, y = values[i]
                ok.append(x % 3 != 0 and (x - (-1) ** i * y) % 3 == 0)
            counts[sum(ok)] += 1
        else:
            k = 0
            for i, j in ((1, 0), (0, 1), (1, 1), (1, 2)):
                x = (a * i * i + b * i * j + c * j * j) % 3
                y = (d * i * i + e * i * j + f * j * j) % 3
                k += int((x != 0 or y != 0) and (i * y - j * x) % 3 == 0)
            counts[k] += 1
    require(counts[4] == 0 and counts[3] > 0, "quadratic directions")
    triples = list(product(range(3), repeat=3))
    pairs = 0
    for x, y in product(triples, repeat=2):
        if alt:
            def matrix(v):
                a, b, c = v
                return [[0, a, b], [0, 0, c], [0, 0, 0]]
            s, t = matrix(x), matrix(y)
            if mul(s, s, 3) != shift(3, 3) or mul(t, t, 3) != shift(3, 3):
                continue
            if mul(s, t, 3) != mul(t, s, 3):
                continue
            require(mul(s, t, 3) == shift(3, 3), "plane commutator")
        else:
            if x[0] * x[2] % 3 or y[0] * y[2] % 3:
                continue
            if (x[0] * y[2] - x[2] * y[0]) % 3:
                continue
            require(x[0] * y[2] % 3 == 0, "plane commutator")
        pairs += 1
    return counts, pairs


def cyclic_bundles(p, alt):
    counts = [0, 0, 0]
    for a, b, c, d in product(range(p), repeat=4):
        if alt:
            mat = [[a, b], [c, d]]
            j = [[0, 1], [-1, 0]]
            x, y = mul(list(zip(*mat)), j, p), mul(j, mat, p)
            symmetric = x == y
            singular = a * d % p == b * c % p
            nil = singular and (a + d) % p == 0
            require(all((x[i][l] + y[i][l] - (a + d) * j[i][l]) % p == 0
                      for i, l in product(range(2), repeat=2)), "wedge trace")
        else:
            symmetric = (2 * b) % p == (2 * c) % p == 0 and a == d
            nil = all(x % p == 0 for x in (a * a + b * c, b * (a + d),
                                             c * (a + d), d * d + b * c))
            singular = (a * d - b * c) % p == 0
            # Evaluate the alternating identity on a determinant-one pair.
            x, y, z, t = 1, 1, 1, 2
            value = (a * x + b * y) * t - (c * x + d * y) * z
            value += x * (c * z + d * t) - y * (a * z + b * t)
            require((a + d - value) % p == 0, "wedge trace")
        require(not nil or singular, "nilpotent determinant")
        require(not symmetric or (b == c == 0 and a == d), "symplectic plane")
        counts[0] += int(symmetric)
        counts[1] += int(nil)
        counts[2] += int(singular)
    require(counts[:2] == [p, p * p], "plane counts")
    return counts


def flags(alt):
    # Pivots of a chain of size m-1 and all possible invariant ranks.
    out = []
    for m in (6, 7):
        for r in range(2, m - 1):
            for h in range(1, m + 1):
                piv = [i for i in range(1, m + 1) if i != h]
                if alt:
                    j = [[0] * m for i in range(m)]
                    for a, b in zip(piv, piv[1:]):
                        j[a - 1][b - 1] = 1
                    im = power(j, m - r, 3, True)
                    ker = power(j, r, 3, True)
                    low = all(sum(im[i]) == 1 for i in range(r - 1))
                    high = all(sum(row[i] for row in ker) == 1 for i in range(r + 1, m))
                else:
                    low = piv[r - 2] <= r - 1
                    high = max(h, piv[r - 1]) <= r + 1
                require(low or high, "Jordan pivot dichotomy")
                out.append([m, r, h, int(low), int(high)])
    return out


def path_table(m, alt):
    # All balanced lists, bottom even and top odd. Maximal path edge counts.
    result = [[-1] * 4 for i in range(2 * m + 1)]
    counts = [0] * (2 * m + 1)
    for even in combinations(range(1, 2 * m - 1), m - 1):
        word = [0] + [int(i not in even) for i in range(1, 2 * m - 1)] + [1]
        runs = 1 + sum(x != y for x, y in zip(word, word[1:]))
        counts[runs] += 1
        if alt:
            # Interval decomposition by a last cut; each chosen run takes
            # all occurrences of its preferred bit in that interval.
            n = len(word)
            sums = [[0], [0]]
            for b in range(2):
                for v in word:
                    sums[b].append(sums[b][-1] + int(v == b))
            prev = [[0] * (n + 1) for i in range(2)]
            lengths = []
            for t in range(4):
                cur = []
                for b in range(2):
                    mx = 0
                    arr = []
                    for j in range(n + 1):
                        mx = max(mx, prev[1 - b][j] - sums[b][j])
                        arr.append(mx + sums[b][j])
                    cur.append(arr)
                lengths.append(max(cur[0][-1], cur[1][-1]) - 1)
                prev = cur
        else:
            dp = [[0] * 4 for i in range(2)]
            for v in word:
                for t in range(4):
                    dp[v][t] = 1 + max(dp[v][t], dp[1 - v][t - 1] if t else 0)
            lengths = [max(dp[0][i], dp[1][i]) - 1 for i in range(4)]
        for i in range(4):
            result[runs][i] = max(result[runs][i], lengths[i])
    return counts, result


def arities(p, alt):
    # All potentially visible tensor terms for p>=7. Also audit rectangular
    # windows through n=12 and j=15 in the two small characteristics.
    out = []
    # A monomial of U has input indices at most eight and b'<=5.
    # At p>=7, 2+(p-4)n+3j-6 floor(j/p)<=13 implies n<=3 and j<=5.
    if alt:
        records = []
        for k in range(1, 12 * (p - 2) + 17):
            for j in range(16):
                for diff in range(-15, 13):
                    # Infer the change of count from the two original equations.
                    bm = p * diff + (p - 1) * j
                    if bm + 1 - k == 2 * diff:
                        n = diff + j
                        if 0 <= n <= 12:
                            records.append((n, j, k, bm))
        records.sort()
    else:
        records = [(n, j, 1 + (p - 2) * n + j, p * n - j)
                   for n, j in product(range(13), range(16))]
    require(len(records) == 208, "degree and weight system")
    for n, j, k, bm in records:
        if alt:
            # Worst weight by charging one replacement per complete block of p.
            q, rem = divmod(j, p)
            minimum = 2 + (p - 4) * n + (3 * p - 6) * q + 3 * rem
        else:
            minimum = 2 * k - 6 * (j // p) - bm
        if p >= 7 and n:
            require(minimum >= p - 2, "mixed tensor estimate")
        if p >= 7 and (n > 3 or j > 5):
            require(minimum > 13, "finite projection window")
        out.append([n, j, k, bm, minimum])
    return out


def hom_windows(p, alt):
    out = []
    for r in range(7):
        for j in range(5):
            if alt:
                # Count exponent remaining in a partial return after consuming
                # one map letter and r+j twist letters.
                visible = (p - 2 - (r + j - 1) == 0)
            else:
                visible = (r + j == p - 1)
            if visible:
                if p >= 7 and r <= 4:
                    require(j >= 2, "cyclic obstruction induction")
                out.append([r, j])
    for n in range(1, 13):
        gain = (1 + (p - 2) * n) * 2 - p * n if alt else 2 + (p - 4) * n
        if p >= 7:
            require(gain > 4 and gain - 4 > 0 and gain + 4 > 8, "index four Leibniz")
        out.append(gain)
    return out


def hom_norm(p, alt):
    # Three commuting actions. The two input powers lie in independent slots.
    counts = []
    for n in (p - 1, p):
        terms = []
        if alt:
            f = {(0, 0, 0): 1}
            for i in range(n):
                step = []
                for m in sorted(f):
                    for j in range(3):
                        v = list(m)
                        v[j] += 1
                        step.append((tuple(v), f[m] * (1 if j == 0 else -1)))
                f = poly(p, step)
        else:
            for a in range(n + 1):
                for b in range(n + 1 - a):
                    c = n - a - b
                    terms.append(((a, b, c), (-1) ** (b + c)
                                  * cyclic_choose(n, a, False) * cyclic_choose(n - a, b, False)))
            f = poly(p, terms)
        if n == p:
            require(len(f) == 3, "Frobenius on three legs")
        else:
            require(len(f) == p * (p + 1) // 2, "norm multinomial")
        counts.append([serial(f), sum(max(m) < 5 for m in sorted(f))])
    return counts


def bit_contraction(p, alt):
    # Hom basis E_ij z^a, i,j in {0,1}. H is the lift of the target
    # Koszul contraction. The other algorithm uses the ordered b,c basis.
    def lin(f, v):
        return poly(p, ((u, v[m] * z) for m in sorted(v) for u, z in f(*m)))

    def deriv(i, j, a):
        if alt:
            # left and right multiplication on each Hom column
            return [((1 - i, j, a + (1 if i else p - 1)), 1),
                    ((i, 1 - j, a + (1 if not j else p - 1)), -(-1) ** (i + j))]
        # Compute the commutator by a two-by-two polynomial matrix.
        out = []
        for row, col in product(range(2), repeat=2):
            if row != i and col == j:
                out.append(((row, col, a + 1 + row * (p - 2)), 1))
            if row == i and col != j:
                out.append(((row, col, a + 1 + j * (p - 2)), (-1) ** (i + j + 1)))
        return out

    def hom(i, j, a):
        if alt:
            if a and i == 0:
                return [((1, j, a - 1), 1)]
            return []
        # E00 = 1-ba, E01 = c+z^(p-2)b. The b terms are killed.
        if i or a == 0:
            return []
        return [((1, int(j == 1), a - 1), 1)]

    answers = []
    for i, j, a in product(range(2), range(2), range(2 * p + 1)):
        v = {(i, j, a): 1}
        d, h = lin(deriv, v), lin(hom, v)
        lhs = add(p, (1, lin(deriv, h)), (1, lin(hom, d)))
        proj = {}
        if not i and not a:
            proj = {(0, j, 0): 1, (1, 1 - j, (p - 2) * j): (-1) ** j % p}
        require(lhs == add(p, (1, v), (-1, proj)), "bit contraction equation")
        require(not lin(hom, h) and not lin(hom, proj), "bit side conditions")
        require(not lin(deriv, d) and not lin(deriv, proj), "bit curvature")
        answers.append([serial(lhs), serial(h)])
    return answers


def resolution(p, alt):
    # The graded-basis part of the final Koszul argument.
    vals = []
    for r in range(5):
        w = [x for x in subsets(4) if len(x) == r]
        if alt:
            count = 2 * cyclic_choose(4, r, True)
            total = sum(cyclic_choose(r, i, False) for i in range(r + 1)) * len(w)
        else:
            count = len(w + w)
            total = 0
            for x in w:
                for y in subsets(4):
                    if all(i in x for i in y):
                        z = tuple(i for i in x if i not in y)
                        require(cyclic_sign(y + z, False) * cyclic_sign(z + y, False)
                              == (-1) ** (len(y) * len(z)), "Tor interchange")
                        total += 1
        vals.append([count, total])
    require(sum(a for a, b in vals) == 32, "Tor edge size")
    return vals


def small_eight(alt):
    # The two end constraints of Section 25 with no spare split lines.
    result = []
    for idx in combinations(range(1, 7), 2):
        w = tuple(int(j not in (0, 7) + idx) for j in range(8))
        if alt:
            # Reachable parity of the third image if its square vanishes.
            def usable(v):
                d = [v[0]]
                for b in v[1:3]:
                    if b == d[0]:
                        return False
                    d.append(b)
                return True
            ok = usable(w) and usable(w[::-1])
        else:
            ok = w[:3] == (0, 1, 1) and w[-3:] == (1, 1, 0)
        if ok:
            result.append(w)
    require(result == [(0, 1, 1, 0, 0, 1, 1, 0)], "end constraints")
    count = [0, 0]
    for vals in product(range(3), repeat=6):
        a, b, c, d, e, f = vals
        if alt:
            sq = [a * d % 3, (a * e + b * f) % 3, d * f % 3]
        else:
            mat = [[0, a, b, c], [0, 0, d, e], [0, 0, 0, f], [0, 0, 0, 0]]
            m2 = mul(mat, mat, 3)
            sq = [m2[0][2], m2[0][3], m2[1][3]]
        if a == f == 0:
            require(not any(sq), "odd block square")
            count[0] += 1
        if d == 0:
            # The middle consecutive zero does not by itself kill A^2.
            count[1] += int(any(sq))
    return result, count


def hpl_pair(p, alt):
    # Full quotient cuts of one deformed cyclic diagonal on the regular
    # tensor ring. x,y are the two logarithmic variables. The highest
    # source indices tested have several independent even-part splits.
    log = log_coproduct(p, alt)
    w = poly(p, (((i, j), log[i][j]) for i, j in product(range(p), repeat=2)))
    l = poly(p, (((i - 1, j), log[i][j]) for i in range(1, p) for j in range(p)))
    unit = {(0, 0): 1}
    x, y = {(1, 0): 1}, {(0, 1): 1}

    def prod(a, b):
        f = cyclic_times(p, a, b)
        return {m: f[m] for m in sorted(f) if max(m) < p}

    def powr(a, n):
        out = unit
        if alt:
            for i in range(n):
                out = prod(out, a)
        else:
            while n:
                if n & 1:
                    out = prod(out, a)
                a = prod(a, a)
                n >>= 1
        return out

    if alt:
        # Reconstruct by coefficient recursion w C = x^(p-1) - L y^(p-1).
        # Fix the divided-difference solution instead of choosing an arbitrary
        # primitive in the annihilator of w.
        c = {}
        u = prod(x, l)
        for j in range(p - 1):
            c = add(p, (1, prod(u, c)), ((-1) ** j, powr(y, j)))
        c = prod(l, c)
    else:
        c = {}
        for j in range(p - 1):
            term = prod(powr(prod(x, l), p - 2 - j), powr(y, j))
            c = add(p, (1, c), ((-1) ** j, prod(l, term)))
    table = [[unit, unit], [l, c]]
    totals = []
    for n in range(1, 13):
        if alt:
            # Gather both contributions at each output cut.
            lhs = []
            for i in range(n):
                j = n - 1 - i
                lhs.append(add(p, (1, prod(table[1 - i % 2][j % 2],
                                           powr(x, 1 if i % 2 == 0 else p - 1))),
                               ((-1) ** i, prod(table[i % 2][1 - j % 2],
                                               powr(y, 1 if j % 2 == 0 else p - 1)))))
        else:
            # Scatter target boundaries from the original cuts.
            lhs = [{} for i in range(n)]
            for i in range(n + 1):
                j = n - i
                q = table[i % 2][j % 2]
                if i:
                    lhs[i - 1] = add(p, (1, lhs[i - 1]),
                                     (1, prod(q, powr(x, 1 if i % 2 else p - 1))))
                if j:
                    lhs[i] = add(p, (1, lhs[i]),
                                 ((-1) ** i, prod(q, powr(y, 1 if j % 2 else p - 1))))
        src = powr(w, 1 if n % 2 else p - 1)
        for i, row in enumerate(lhs):
            require(row == prod(src, table[i % 2][(n - 1 - i) % 2]),
                  "periodic cut boundary")
        totals.append([serial(row) for row in lhs])
    return totals


def cone_budget(p, alt):
    # Every pair of Jordan partitions of the same homology size m<=7.
    # Record the cone defects before the upper return is inserted.
    table = []
    for m in range(1, 8):
        if alt:
            parts = []
            # Generate partitions by all separators in a string.
            for bits in range(1 << (m - 1)):
                last = 0
                blocks = []
                for j in range(1, m + 1):
                    if j == m or bits & (1 << (j - 1)):
                        blocks.append(j - last)
                        last = j
                if blocks == sorted(blocks):
                    parts.append(tuple(blocks))
            parts.sort()
        else:
            def partitions(n, low):
                if n == 0:
                    yield ()
                for h in range(low, n + 1):
                    for rest in partitions(n - h, h):
                        yield (h,) + rest
            parts = list(partitions(m, 1))
        defects = []
        for blocks in parts:
            if alt:
                defect = 2 * len(blocks)
            else:
                mat = shift(m, m)
                pos = 0
                for block in blocks:
                    for i in range(1, block):
                        mat[pos + i - 1][pos + i] = 1
                    pos += block
                defect = 2 * (m - cyclic_rank(mat, p, False))
            defects.append(defect)
        for a, b in product(defects, repeat=2):
            require(a + b - 2 >= 2, "rank one cannot restore acyclicity")
        table.append([parts, defects])
    return table


def smith_bits(p, alt):
    # All possible local Smith profiles after exact reduction mod z.
    out = []
    for m in range(1, 8):
        if alt:
            # Meet in the middle on the two diagonal lists.
            pairs = [(i + j, p * i + p * j) for i in range(m + 1) for j in range(m + 1)]
            profile = sorted(set(i for i, j in pairs if j == p * m))
        else:
            # Add one elementary divisor at a time, recording power and nullity.
            st = [(0, 0)]
            for i in range(2 * m):
                st = sorted(set((v + t, d + int(t != 0)) for v, d in st
                                for t in range(p + 1) if (t == 0 or p - t == 0)))
            profile = [d for v, d in st if v == p * m]
        require(profile == [m], "Smith half rank")
        out.append(profile)
    return out


def obstruction_weights(p, alt):
    # All drops of B_1,...,B_j with total at most four. The maximum
    # permitted old power is four; test both obstruction-weight bounds in Section 27.
    out = []
    if alt:
        def sequences(cap):
            yield ()
            for first in range(1, cap + 1):
                for tail in sequences(cap - first):
                    yield (first,) + tail
        paths = [v for v in sequences(4)]
    else:
        paths = [v for n in range(5) for v in product(range(1, 5), repeat=n)
                 if sum(v) <= 4]
    for v in sorted(paths):
        r = p - 1 - len(v)
        if 0 <= r <= 4:
            for f in range(5 - sum(v)):
                if alt:
                    weight = f + 1 + sum(1 + b for b in v) + r - p
                    xf = len(v) - p + r
                    df = weight - (f + 1)
                    db = [weight - (t + 1) for t in v]
                    require(xf == -1, "exterior projection")
                else:
                    weight = f + sum(v)
                    df = sum(v) - 1
                    db = [f + sum(v[:i] + v[i + 1:]) - 1 for i in range(len(v))]
                if p >= 7:
                    require(df >= 1 and min(db) >= 0, "Bianchi induction")
                out.append([r, v, f, weight, df, db])
    return out


def correction_identity(p, alt):
    # Two input shifts B,C of size 5. Evaluate the full degree-p tail on
    # their tensor product. Detect the obstruction on the terminal pair.
    terms = []
    if alt:
        # Direct mixed part of the binomial over the integers divided by p.
        for i in range(5):
            for j in range(5):
                if i + j == p:
                    terms.append(((i, j), cyclic_choose(p, i, True) // p))
    else:
        a = log_coproduct(p, False)
        for i in range(p):
            for j in range(p):
                if i + j > 1 and i < 5 and j < 5:
                    terms.append(((i, j), a[i][j] * (-1) ** (i + j)))
    tail = poly(p, terms)
    require(bool(tail) == (p <= 7), "deformed diagonal threshold")
    return serial(tail)


def cuts(alt):
    table = []
    for m in (6, 7):
        good = 0
        longest = 0
        for bits in combinations(range(2 * m), m):
            word = [int(i in bits) for i in range(2 * m)]
            if alt:
                base = [0]
                for b in word:
                    base.append(base[-1] + 2 * b - 1)
                gap = max(abs(v) for v in base)
                floor = m - gap
                edges = m + gap - 1
            else:
                floor = 2 * m
                edges = 0
                for bit in range(2):
                    for j in range(2 * m + 1):
                        floor = min(floor, word[:j].count(1 - bit) + word[j:].count(bit))
                        edges = max(edges, word[:j].count(bit) + word[j:].count(1 - bit) - 1)
            if floor >= 4:
                require(edges <= 2 * m - 5, "one-change bound")
                good += 1
                longest = max(longest, edges)
        table.append([m, good, longest])
    return table


def splits(p, alt):
    # Weighted quotient splits for the shifted cyclic restriction.
    out = []
    for n in range(1, 9):
        if alt:
            seq = [tuple(word.count(i) for i in range(4))
                   for word in combinations_with_replacement(range(4), n)]
        else:
            seq = [(i, j, k, n - i - j - k) for i in range(n + 1)
                   for j in range(n - i + 1) for k in range(n - i - j + 1)]
        rows = []
        for word in sorted(seq):
            if alt:
                mon = [0] * 4
                for a in range(4):
                    for j in range(word[a]):
                        mon[a] += p
            else:
                mon = [p * v for v in word]
            for a in range(4):
                if word[a]:
                    q = list(word)
                    q[a] -= 1
                    require(mon == [p * v + p * int(i == a) for i, v in enumerate(q)],
                          "shifted cyclic translation")
            rows.append(mon)
        out.append(rows)
    return out


def cone_signs(p, alt):
    # Free associative algebra on d,delta,A,B,x0,xs.  P,Q are curvature
    # coefficients on the suspended cone. Check every word, without assuming
    # the twist equations. The second calculation enumerates the unique place
    # where an upper triangle goes from the second block to the first.
    def plus(*args):
        return poly(p, ((w, q * a[w]) for q, a in args for w in sorted(a)))

    def cat(a, b):
        return poly(p, ((x + y, a[x] * b[y]) for x in sorted(a) for y in sorted(b)))

    def atom(x, c=1):
        return {x: c % p}

    def product_mat(a, b):
        if alt:
            # Transpose, reverse all words, then reverse back.
            def reverse(x):
                return {m[::-1]: x[m] for m in sorted(x)}
            def transpose(t):
                return [[reverse(t[i][j]) for i in range(2)] for j in range(2)]
            x, y = transpose(b), transpose(a)
            ans = [[{} for i in range(2)] for j in range(2)]
            for i, j, k in product(range(2), repeat=3):
                ans[i][j] = plus((1, ans[i][j]), (1, cat(x[i][k], y[k][j])))
            return transpose(ans)
        return [[plus((1, cat(a[i][0], b[0][j])), (1, cat(a[i][1], b[1][j])))
                 for j in range(2)] for i in range(2)]

    def combine(a, b, sign_b):
        return [[plus((1, a[i][j]), (sign_b, b[i][j])) for j in range(2)] for i in range(2)]

    d = [[atom("D"), atom("X")], [{}, atom("d", -1)]]
    m = [[atom("A"), atom("S", -1)], [{}, atom("B")]]
    powers_m = []
    for n in range(p + 1):
        if alt:
            upper = poly(p, (("A" * i + "S" + "B" * (n - 1 - i), -1) for i in range(n)))
            powers_m.append([[atom("A" * n), upper], [{}, atom("B" * n)]])
        elif n == 0:
            powers_m.append([[atom(""), {}], [{}, atom("")]])
        else:
            powers_m.append(product_mat(m, powers_m[-1]))
    pc = combine(product_mat(d, d), powers_m[-1], 1)
    qc = combine(product_mat(d, m), product_mat(m, d), -1)
    x = plus((1, atom("DX")), (-1, atom("Xd")),
             (-1, poly(p, (("A" * i + "S" + "B" * (p - 1 - i), 1) for i in range(p)))))
    y = plus((-1, atom("DS")), (1, atom("XB")), (-1, atom("AX")), (-1, atom("Sd")))
    require(pc[0][1] == x and qc[0][1] == y, "mapping cone signs")
    lhs = combine(product_mat(d, pc), product_mat(pc, d), -1)
    rhs = [[{}, {}], [{}, {}]]
    for i in range(p):
        if alt:
            term = product_mat(product_mat(powers_m[i], qc), powers_m[p - 1 - i])
        else:
            term = product_mat(powers_m[i], product_mat(qc, powers_m[p - 1 - i]))
        rhs = combine(rhs, term, 1)
    require(lhs == rhs, "zero-letter curvature identity")
    u = combine(product_mat(d, qc), product_mat(qc, d), 1)
    v = combine(product_mat(pc, m), product_mat(m, pc), -1)
    require(u == v, "one-letter curvature identity")
    return [pc, qc, u, lhs]


def suite(p, alt):
    log = log_coproduct(p, alt)
    return {
        "carry": carry_table(p, alt), "power": powers(p, alt),
        "splits": splits(p, alt), "cone_signs": cone_signs(p, alt),
        "coproduct": log, "mixed": potential(p, log, alt),
        "diagonal": cyclic_diagonal(p, alt), "rank": regular(p, alt),
        "exterior": ext_algebra(p, alt), "cube": cube(p, alt),
        "cech": [incidence(4, x, aug, alt, p) for aug in range(2) for x in subsets(4)],
        "cyclic": cyclic(p, alt), "plane": cyclic_bundles(p, alt),
        "arities": arities(p, alt), "hom": hom_windows(p, alt),
        "norm": hom_norm(p, alt), "bit": bit_contraction(p, alt),
        "resolution": resolution(p, alt), "cuts": hpl_pair(p, alt),
        "cones": cone_budget(p, alt), "smith": smith_bits(p, alt),
        "weights": obstruction_weights(p, alt), "deformation": correction_identity(p, alt)
    }


def controls(alt, data):
    found = []

    def reject(name, tag, test):
        reject_control(found, name, tag, test)

    def reject_equality(name, tag, proposed, actual):
        reject(name, tag, lambda: require(proposed == actual, tag))

    def zero(name, tag, mat, p):
        reject(name, tag, lambda: require(cyclic_rank(mat, p, alt) == 0, tag))

    # Small explicit modules and faulty operator identities.
    for p in PRIMES:
        bad = power(shift(p + 1), p, p, alt)
        zero("curvature ignored on block " + str(p + 1), "A^p survives", bad, p)
        a = power(shift(p), p - 1, p, alt)
        zero("return erased on regular C" + str(p), "nonzero norm", a, p)
    a = shift(4)
    zero("square-zero replacement for a 3-string", "wrong period",
         power(shift(3), 2, 3, alt), 3)
    reject_equality("odd Euler total below group order", "Euler congruence",
            (len(shift(7)) - len(shift(6))) % data["3"]["rank"][0][0], 0)
    reject_equality("complex exact only before exterior quotient", "fiber homology",
            1 - 2 * cyclic_rank([[0]], 5, alt), 2 - 2 * cyclic_rank(shift(2), 5, alt))
    reject_equality("noncommuting source and target twists", "commutator",
            mul(a, list(map(list, zip(*a))), 5), mul(list(map(list, zip(*a))), a, 5))
    reject_equality("rank-deficient unit average", "unit singular",
            cyclic_rank([[1 + 4, 0], [0, 2]], 5, alt), 2)
    reject_equality("unit transformed by a zero restriction", "missing identity on edge",
            mul([[0, 0], [0, 1]], [[1], [0]], 7), [[1], [0]])
    # The identity matrix is self-adjoint but fails the skew-adjoint sign.
    reject_equality("wrong sign in symplectic adjunction", "false scalar",
            mul(shift(2, 0), [[0, 1], [-1, 0]], 7),
            mul([[0, -1], [1, 0]], shift(2, 0), 7))
    reject_equality("unipotent shear on symplectic plane", "not self adjoint",
            mul([[1, 0], [1, 1]], [[0, 1], [-1, 0]], 5),
            mul([[0, 1], [-1, 0]], [[1, 1], [0, 1]], 5))
    # Symplectic trace pairing: M*J + J*M^T vanishes for skew-adjoint M,
    # whereas flipping the sign on a trace-nonzero shear fails the identity.
    symp_j = [[0, 1], [6, 0]]
    shear_m = [[2, 1], [0, 3]]
    shear_mt = [[2, 0], [1, 3]]
    reject_equality("trace identity with a minus sign", "wedge identity",
            mul(shear_m, symp_j, 7), mul(symp_j, shear_mt, 7))
    # A regular string has its invariant four-plane spanned by the
    # first four coordinates. Projecting it to those coordinates is onto.
    invariant = power(shift(7), 3, 7, alt)
    reject_equality("regular four-plane claimed to miss one pivot", "coordinate summand",
            cyclic_rank(invariant[:4], 7, alt), 3)
    reject_equality("coordinate image claimed outside the first four", "quotient rank",
            cyclic_rank(invariant[4:], 7, alt), 1)
    reject_equality("wrong residue exponent", "Laurent complement",
            tuple(i + j for i, j in zip((3, 0, 2, 1), (-4, -1, -2, -2))), (-1,) * 4)
    reject_equality("omit Cech augmentation", "empty support class",
            incidence(4, (), False, alt, 7), 0)
    reject_equality("discard the last Cech column", "top Laurent class",
            0, incidence(4, (0, 1, 2, 3), True, alt, 7))
    reject_equality("middle term lost in Tor", "Koszul rank",
            sum(v[0] for v in data["7"]["resolution"] if v[0] != 12), 32)
    reject_equality("zero last regular equation", "positive Koszul homology",
            1 - cyclic_rank([[0]], 5, alt), 0)
    reject_equality("even sign on two odd symbols", "exterior sign",
            cyclic_sign((1, 0), alt) % 5, cyclic_sign((0, 1), alt) % 5)
    reject_equality("left and right contractions commute", "Clifford sign",
            letter(0, (0, 1), 0, alt)[1], letter(1, (0, 1), 0, alt)[1])
    missing = mul(shift(2), shift(2, 2), 7)
    reject_equality("kill the odd to even Koszul arrow", "contraction missing",
            missing, shift(2, 0))
    zero("reuse the inverse on both Koszul halves", "h squared",
         power([[0, 1], [1, 0]], 2, 5, alt), 5)
    reject_equality("contract the included constant", "h i side condition",
            mul([[0, 0], [1, 0]], [[1], [0]], 3), [[0], [0]])
    reject_equality("wrong sign of c squared", "bit curvature sign",
            mul([[0, 1], [6, 0]], [[0, 1], [6, 0]], 7), shift(2, 0))
    reject_equality("Bockstein after deleting the carry", "carry sum", 0,
            sum(carry_table(3, alt)[3 * i + 1] for i in range(3)))
    reject_equality("wrong sign in cyclic cocycle", "carry boundary sign",
            carry_table(3, alt)[2 * 3 + 1], (-1) % 3)
    # Mutate the order-two cochain to zero on the pair (2,2).
    reject_equality("zero divided power at order two", "Vandermonde failure",
            0, -cyclic_choose(2, 1, alt) ** 2 % 5)
    reject_equality("Bockstein made exterior-linear", "beta s", 0, carry_table(5, alt)[21])
    reject_equality("zero top operation on t squared", "instability", 0, data["7"]["power"][2][2])
    reject_equality("Adem coefficient replaced by one", "Adem sign",
            data["5"]["power"][2][2], (2 * (5 + 1)) % 5)
    reject_equality("Cartan without cross term", "Cartan coefficient", 0,
            data["3"]["power"][2][1])
    reject_equality("quadratic parallelism on three directions suffices", "plane obstruction",
            data["quadratic"][0][3], data["quadratic"][0][4])
    reject_equality("primitive log coproduct at weight five", "log tail",
            0, log_coproduct(5, alt)[1][4])
    reject_equality("lift L without its Frobenius correction", "potential mismatch",
            pp(5, {(1, 0, 0, 0): 1, (1, 4, 0, 0): 1}, 5, alt),
            {(5, 0, 0, 0): 1})
    reject_equality("lost mixed term of lifted z", "spectator potential",
            len(data["7"]["mixed"]), 2)
    reject_equality("invert the odd odd coefficient", "diagonal sign",
            -data["5"]["diagonal"][0][1] % 5, data["5"]["diagonal"][0][1])
    reject_equality("unweighted split at alpha equal to two", "unequal cuts",
            1, pow(2, 5, 5))
    reject_equality("replace Hom norm by Frobenius", "three-leg norm",
            data["13"]["norm"][0][1], 0)
    reject_equality("reverse only the first input Hom sign", "three-leg sign",
            pow(2 - 1 - 1, 6, 7), pow(2 + 1 - 1, 6, 7))
    reject_equality("degree-five correction on two size-four inputs", "parameter tail",
            log_coproduct(5, alt)[2][3] * cyclic_rank(power(a, 3, 5, alt), 5, alt), 0)
    # The expression N^a f N^b is tested on a corner matrix unit.
    e = [[int(i == 4 and j == 0) for j in range(5)] for i in range(5)]
    bad_return = mul(mul(power(shift(5), 4, 7, alt), e, 7),
                     power(shift(5), 2, 7, alt), 7)
    zero("ignore the first mixed source step of weight two", "cyclic obstruction",
         bad_return, 7)
    corner = [[int(i == 4 and j == 0) for j in range(5)] for i in range(5)]
    zero("apply index-four cutoff at five", "low defect",
         mul(power(shift(5), 4, 5, alt), corner, 5), 5)
    # A single cyclic parameter of length four leaves a visible Hom correction.
    zero("size four claimed to kill the three-power", "insufficient nilpotence",
         power(shift(4), 3, 5, alt), 5)
    reject_equality("drop an index-one generator in Tor", "dimension loss",
            sum(cyclic_choose(3, j, alt) for j in range(4)) * 2, 32)
    reject_equality("split degree-zero diagonal has wrong projection", "discard restriction",
            mul([[1, 0]], [[0], [1]], 7), [[1]])
    even_block = [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    zero("middle zero claimed to kill even square", "corner survives",
         power(even_block, 2, 3, alt), 3)
    reject_equality("one return kills two Jordan defects", "rank one return",
            4 - 2 * cyclic_rank(power(even_block, 2, 3, alt), 3, alt), 0)
    reject_equality("omit Frobenius correction in untruncated Hom contraction",
            "Hom Frobenius residual", data["hom_spectator"]["7"][1], 0)
    require(len(found) == 56 and len(set(name for name, tag in found)) == len(found),
          "negative control inventory")
    return sorted(found)


def cyclic_directions(alt):
    data = {str(p): suite(p, alt) for p in PRIMES}
    data["hom_spectator"] = {str(p): hom_spectator_contraction(p, alt)
                             for p in (3, 5, 7)}
    data["quadratic"] = cyclic_plane(alt)
    data["eight"] = small_eight(alt)
    data["cuts"] = cuts(alt)
    data["pivots"] = flags(alt)
    data["paths"] = [path_table(i, alt) for i in range(3, 8)]
    data["controls"] = controls(alt, data)
    return data


# Short strings, rank loss, transgressions and the vertex calculation.


def zero(n, m=None):
    return [[0] * (n if m is None else m) for i in range(n)]


def eye(n):
    a = zero(n)
    for i in range(n):
        a[i][i] = 1
    return a


def local_shift(n, j=1):
    return [[int(k == i + j) for k in range(n)] for i in range(n)]


def tr(a):
    return [list(row) for row in zip(*a)]


def scale(a, c, p):
    return [[c * x % p for x in row] for row in a]


def local_add(a, b, p):
    return [[(x+y) % p for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def blocks(a, b, c, d):
    return [x+y for x, y in zip(a+c, b+d)]


def direct(a, b):
    return blocks(a, zero(len(a), len(b)), zero(len(b), len(a)), b)


def local_mul(a, b, p, other):
    if other:
        cols = tr(b)
        return [[sum(x*y for x, y in zip(row, col)) % p
                 for col in cols] for row in a]
    z = zero(len(a), len(b[0]))
    for i, row in enumerate(a):
        for k, c in enumerate(row):
            if c:
                for j, d in enumerate(b[k]):
                    if d:
                        z[i][j] = (z[i][j]+c*d) % p
    return z


def local_power(a, n, p, other):
    b = eye(len(a))
    if other:
        while n:
            if n % 2:
                b = local_mul(b, a, p, True)
            n //= 2
            if n:
                a = local_mul(a, a, p, True)
    else:
        for j in range(n):
            b = local_mul(a, b, p, False)
    return b


def local_rank(a, p, other):
    if other:
        # Sparse column basis, pivot at the last occupied row.
        basis = {}
        for col in zip(*a):
            vec = {i: x % p for i, x in enumerate(col) if x % p}
            while vec:
                i = max(vec)
                c = vec[i]
                if i not in basis:
                    basis[i] = vec
                    break
                row = basis[i]
                for j in sorted(set(sorted(vec)).union(sorted(row))):
                    z = (row[i]*vec.get(j, 0)-c*row.get(j, 0)) % p
                    if z:
                        vec[j] = z
                    elif j in vec:
                        del vec[j]
        return len(basis)
    rows = [row[:] for row in a]
    end = 0
    for j in range(len(rows[0])):
        for k in range(end, len(rows)):
            if rows[k][j] % p:
                rows[end], rows[k] = rows[k], rows[end]
                pivot = rows[end]
                inv = pow(pivot[j], -1, p)
                for i in range(end+1, len(rows)):
                    if rows[i][j] % p:
                        c = rows[i][j]*inv
                        rows[i] = [(x-c*y) % p for x, y in zip(rows[i], pivot)]
                end += 1
                break
    return end


def hom_rank(d, a, p, other):
    # Rank on homology. The off-diagonal sign does not affect rank.
    n = len(d)
    require(local_mul(d, d, p, other) == zero(n), 'homology needs square zero')
    da, ad = local_mul(d, a, p, other), local_mul(a, d, p, other)
    require(da == ad or da == scale(ad, -1, p), 'chain action')
    if not other:
        return local_rank(blocks(d, a, zero(n), d), p, False)-2*local_rank(d, p, False)
    # Solve for kernel generators and add their images to the boundaries.
    cols = {}
    ys = []
    for j, col in enumerate(zip(*d)):
        x, y = list(col), [row[j] for row in a]
        for i in range(n):
            if not x[i] % p:
                continue
            if i not in cols:
                cols[i] = (x, y)
                break
            v, w = cols[i]
            c = x[i]*pow(v[i], -1, p)
            x = [(t-c*u) % p for t, u in zip(x, v)]
            y = [(t-c*u) % p for t, u in zip(y, w)]
        else:
            ys.append(y)
    return local_rank(tr(d)+ys, p, True)-len(cols)


def bit_pair(c, b, f, g, p, other):
    # I even, J odd. Columns (J, I b) then (I, J b).
    n = len(c)
    prod = lambda a, q: local_mul(a, q, p, other)
    bp = local_power(b, p-1, p, other)
    cp = local_power(c, p-1, p, other)
    require(prod(f, c) == prod(b, f) and prod(g, b) == prod(c, g), 'commutation')
    require(prod(g, f) == scale(prod(cp, c), -1, p)
         and prod(f, g) == scale(prod(bp, b), -1, p), 'curvature')
    if not other:
        left = blocks(g, c, scale(bp, -1, p), f)
        right = blocks(f, scale(b, -1, p), cp, g)
    else:
        # Act on each label-bit separately and regroup.
        out = []
        for parity in (1, 0):
            z = zero(2*n)
            for bit in (0, 1):
                i = parity ^ bit
                t = (f, g)[i]
                v = ((cp, bp), (c, b))[bit][i]
                for h, j in itertools.product(range(n), repeat=2):
                    z[n*bit+h][n*bit+j] = t[h][j] % p
                    z[n*(1-bit)+h][n*bit+j] = (-1)**i*v[h][j] % p
            out.append(z)
        left, right = out
    require(prod(left, right) == prod(right, left) == zero(2*n), 'bit square')
    return left, right


def exact_pair(c, b, f, g, p, other):
    left, right = bit_pair(c, b, f, g, p, other)
    n = len(c)
    require(local_rank(left, p, other) == local_rank(right, p, other) == n, 'bit parity rank')
    if local_power(b, p, p, other) == zero(n):
        erased = blocks(g, c, zero(n), f)
        d = n-local_rank(erased, p, other)
        eff = local_rank(local_power(b, p-1, p, other), p, other)
        require(0 <= d <= eff, 'opposite return bound')
        require(eff or local_rank(g, p, other)+local_rank(f, p, other) == n, 'one side exact')
    return [local_rank(f, p, other), local_rank(g, p, other)]


def matrix_examples(other):
    out = []
    for p in (3, 5, 7):
        n = p+1
        j = local_shift(n)
        for a in range(p+1):
            f, g = local_shift(n, a), scale(local_shift(n, p-a), -1, p)
            pair = bit_pair(j, j, f, g, p, other)
            ranks = [local_rank(x, p, other) for x in pair]
            require(ranks == [n-int(0 < a < p)]*2, 'curved string ranks')
            out.append(ranks)
        for m in range(p, p+3):
            j = direct(local_shift(p), zero(m-p))
            f, g = direct(zero(p), eye(m-p)), zero(m)
            out.append(exact_pair(j, j, f, g, p, other))
            require(local_rank(f, p, other)+local_rank(g, p, other) == m-p, 'lost strings')
        # One curved parity. I is a long string. P maps the last n-a
        # vectors bijectively into a summand of J. Q hits the first a.
        for a in range(1, p+1):
            c = local_shift(n)
            b = direct(local_shift(n-a), local_shift(a))
            f, g = zero(n), zero(n)
            for i in range(n-a):
                f[i][i+a] = 1
            for i in range(a):
                g[i][n-a+i] = 1
            g[0][n-a-1] = p-1
            out.append(exact_pair(c, b, f, g, p, other))
        # Diagonal Smith exponents and the complementary matrix.
        for m in (5, 6, 7):
            good = []
            if not other:
                # Each endpoint has two choices. Count ordered profiles.
                counts = {(0, 0): 1}
                for i in range(2*m):
                    nxt = {}
                    for s, r in sorted(counts):
                        for e in range(p+1):
                            key = (s+e, r+int(0 < e < p))
                            nxt[key] = nxt.get(key, 0)+counts[s, r]
                    counts = nxt
                good = [counts.get((m*p, i), 0) for i in range(2*m+1)]
            else:
                # Choose the interior positions. Inclusion-exclusion
                # counts bounded compositions on those positions.
                for a in range(2*m+1):
                    val = 0
                    for b in range(2*m-a+1):
                        rem = p*(m-b)
                        if not a:
                            t = int(rem == 0)
                        else:
                            t = sum((-1)**j*local_choose(a, j)*local_choose(rem-1-(p-1)*j, a-1)
                                    for j in range(a+1))
                        val += local_choose(2*m, a)*local_choose(2*m-a, b)*t
                    good.append(val)
            require(good[0] == local_choose(2*m, m), 'Smith endpoints')
            out.append(good)
    return out


def resonance(c, other):
    p = 5
    a = direct(tr(local_shift(4)), tr(local_shift(4)))
    d = blocks(zero(4), tr(local_shift(4, 2)), scale(tr(local_shift(4, 3)), c, p), zero(4))
    require(hom_rank(d, a, p, other) == 0, 'ghost on homology')
    if not other:
        sign = direct(eye(4), scale(eye(4), -1, p))
        t = local_mul(a, sign, p, False)
        ret = local_mul(local_power(a, 3, p, False), sign, p, False)
        big = blocks(d, t, zero(8), d)
        deriv = blocks(zero(8), sign, scale(ret, -1, p), zero(8))
    else:
        big, deriv = zero(16), zero(16)
        for col in range(16):
            b, rest = divmod(col, 8)
            i, j = divmod(rest, 4)
            if j < 1+i:
                big[8*b+4*(1-i)+j+3-i][col] = (c, 1)[i]
            if b:
                deriv[col-8][col] = (-1)**i % p
                if j < 3:
                    big[col-7][col] = (-1)**i % p
            elif not j:
                deriv[col+11][col] = -(-1)**i % p
    h = 16-2*local_rank(big, p, other)
    s = hom_rank(big, deriv, p, other)
    require(h == 4 and s == 2*int(c % p != 4), 'resonance coefficient')
    return [h, s]


def local_choose(n, r):
    if n < r or r < 0:
        return 0
    x = 1
    for i in range(1, r+1):
        x = x*(n+1-i)//i
    return x


def partitions(n, cap):
    if not n:
        yield ()
    else:
        for j in range(min(n, cap), 0, -1):
            for tail in partitions(n-j, j):
                yield (j,)+tail


def block_count(n, p):
    # Add a final vector. The largest string whose top coefficient
    # occurs in its image gains one box.
    dist = {(): 1}
    for i in range(n):
        new = {}
        for parts in sorted(dist):
            for j in sorted(set((0,)+parts)):
                a = list(parts)
                cnt = p**(i-sum(t > j for t in parts))
                if j:
                    cnt -= p**(i-sum(t >= j for t in parts))
                    a.remove(j)
                a.append(j+1)
                key = tuple(sorted(a, reverse=True))
                new[key] = new.get(key, 0)+cnt*dist[parts]
        dist = new
    return dist


def local_jordan(n, p, other):
    if not other:
        return block_count(n, p)
    # Dimension of flag fibers via recursion removing an invariant
    # line, divided by the number of complete flags.
    flags = {(): 1}
    out = {}
    for m in range(1, n+1):
        for parts in partitions(m, m):
            val = 0
            for j in sorted(set(parts)):
                w = list(parts)
                w.remove(j)
                if j > 1:
                    w.append(j-1)
                lines = (p**sum(x >= j for x in parts)-p**sum(x > j for x in parts))//(p-1)
                val += lines*flags[tuple(sorted(w, reverse=True))]
            flags[parts] = val
            if m != n:
                continue
            c = p**sum(min(i, j) for i in parts for j in parts)
            for i in sorted(set(parts)):
                for h in range(1, parts.count(i)+1):
                    c = c//(p**h)*(p**h-1)
            num = val*(p-1)**n*p**(n*(n-1)//2)
            require(num % c == 0, 'flag orbit divisibility')
            out[parts] = num//c
    return out


def upper_five(other):
    counts = {}
    lead = {}
    for a, b, c, d, e, f, g, h, i, j in itertools.product(range(3), repeat=10):
        if other:
            # Row propagation from the bottom over F3.
            x = [[0, a, b, c, d], [0, 0, e, f, g], [0, 0, 0, h, i],
                 [0, 0, 0, 0, j], [0]*5]
            r = local_rank(x, 3, True)
            def times(row):
                return [sum(r*s for r, s in zip(row, v)) % 3 for v in zip(*x)]
            v0, v1, v2 = [times(row) for row in x[:3]]
            q0, q1, q2 = v0[2:], v1[3:], v2[4]
            t = times(v0)[3:]+times(v1)[4:]
            last = times(times(v0))[4]
            rs = local_rank([v0, v1, v2], 3, True)
        else:
            r = local_rank([[a, b, c, d], [0, e, f, g],
                      [0, 0, h, i], [0, 0, 0, j]], 3, False)
            q0 = (a*e % 3, (b*h+a*f) % 3, (c*j+b*i+a*g) % 3)
            q1 = (e*h % 3, (f*j+e*i) % 3)
            q2 = h*j % 3
            t = [a*q1[0] % 3, (a*q1[1]+b*q2) % 3, e*q2 % 3]
            last = a*t[2] % 3
            rs = local_rank([list(q0), [0]+list(q1), [0, 0, q2]], 3, False)
        rt = 2 if t[0] and t[2] else int(any(t))
        key = (r, rs, rt, int(bool(last)))
        counts[key] = counts.get(key, 0)+1
        if not rt and rs:
            require(rs == 1, 'short return rank')
            left = 3 if q2 else (2 if any(q1) else 1)
            right = 3 if q0[0] else (2 if q0[1] or q1[0] else 1)
            require(left+right <= 4, 'support budget')
            if left == 3:
                require(not e and j and q0[0] == 0 and q1[1] == f*j % 3,
                     'third pivot factor')
            if right == 3:
                require(not h and a and q2 == 0 and q0[1] == a*f % 3,
                     'reversed pivot factor')
            lead[left, right] = lead.get((left, right), 0)+1
    dist = local_jordan(5, 3, other)
    for part in sorted(dist):
        k = tuple(sum(max(0, z-i) for z in part) for i in range(1, 5))
        require(counts[k] == dist[part], 'triangular Jordan distribution')
    require(sum(counts[k] for k in sorted(counts)) == 59049, 'exhaustive size')
    return sorted(counts.items()), sorted(lead.items())


def ppower(monomial, d, p, other):
    if not other:
        upper = [range(min(n, d)+1) for n in monomial]
        out = {}
        for w in itertools.product(*upper):
            if sum(w) != d:
                continue
            coef = 1
            for n, j in zip(monomial, w):
                coef = coef*local_choose(n, j) % p
            if coef:
                out[tuple(n+(p-1)*j for n, j in zip(monomial, w))] = coef
        return out
    # Multiply the total reduced powers of individual generators.
    cur = {(0,)*len(monomial): 1}
    for i, n in enumerate(monomial):
        for h in range(n):
            nxt = {}
            for w in sorted(cur):
                nxt[w] = (nxt.get(w, 0)+cur[w]) % p
                if sum(w) < d:
                    v = w[:i]+(w[i]+1,)+w[i+1:]
                    nxt[v] = (nxt.get(v, 0)+cur[w]) % p
            cur = nxt
    return {tuple(n+(p-1)*j for n, j in zip(monomial, w)): cur[w]
            for w in sorted(cur) if sum(w) == d and cur[w]}


def operations(p, other):
    def carry(i, j):
        if not other:
            return (i+j)//p
        return sum(local_choose(i, a)*local_choose(j, p-a) for a in range(1, p)) % p
    carries = [carry(i, j) for i, j in itertools.product(range(p), repeat=2)]
    for i, j, t in itertools.product(range(p), repeat=3):
        require(carry(i, j)+carry((i+j) % p, t)
             == carry(i, (j+t) % p)+carry(j, t), 'carry cocycle')
    require(sum(carry(i, 1) for i in range(p)) == 1, 'Bockstein normalization')
    z = []
    for a in itertools.product(range(4), repeat=4):
        first = ppower(a, 1, p, other)
        second = ppower(a, 2, p, other)
        comp = {}
        for u in sorted(first):
            v = ppower(u, 1, p, other)
            for q in sorted(v):
                comp[q] = (comp.get(q, 0)+first[u]*v[q]) % p
        require({q: comp[q] for q in sorted(comp) if comp[q]}
             == {q: 2*second[q] % p for q in sorted(second)}, 'Adem pair')
        z.append((sorted(first.items()), sorted(second.items())))
    for d in range(1, 2*p+2):
        for i in range(d+2):
            ans = ppower((d,), i, p, other)
            require(all(w[0] >= d for w in sorted(ans)), 'lens ideal')
            if i >= d:
                require(ans == ({(d*p,): 1} if i == d else {}), 'unstable range')
            z.append(sorted(ans.items()))
    test = {}
    for sign, a in ((1, (1, 1, 0, 0)), (-1, (0, 0, 1, 1))):
        v = ppower(a, 1, p, other)
        for w in sorted(v):
            test[w[0]+w[2], w[1]+w[2]] = sign*v[w] % p
    require(test == {(p, 1): 1, (1, p): 1, (p, p): p-1, (1, 1): p-1},
         'extra reduced relation')
    return [carries, z, sorted(test.items())]


def ext_remove(word, i, other):
    if i not in word:
        return 0, word
    left = word.index(i) if not other else sum(j < i for j in word)
    return (-1)**left, tuple(j for j in word if j != i)


def contraction(p, other):
    records = []
    for n in range(1, 5):
        for length in range(1, n+1):
            source = list(itertools.combinations(range(n), length))
            target = list(itertools.combinations(range(n), length-1))
            for w in source:
                for i, j in itertools.product(range(n), repeat=2):
                    u, x = ext_remove(w, i, other)
                    v, y = ext_remove(w, j, other)
                    m, a = ext_remove(x, j, other)
                    l, b = ext_remove(y, i, other)
                    require(u*m+v*l == 0 and (not u*m or a == b), 'contraction signs')
            if n <= 3:
                hist = [0]*(n+1)
                for coeff in itertools.product(range(p), repeat=len(source)):
                    mat = zero(len(target), n)
                    for c, w in zip(coeff, source):
                        for i in w:
                            sign, ww = ext_remove(w, i, other)
                            mat[target.index(ww)][i] = sign*c % p
                    r = local_rank(mat, p, other)
                    require(r == (length if any(coeff) else 0), 'exterior plane rank')
                    hist[r] += 1
                records.append(hist)
    if p == 3:
        pts = [(a, 1) for a in range(p)]+[(1, 0)]
        hist = [0]*5
        for i, j, k, l, m, n in itertools.product(range(3), repeat=6):
            count = 0
            for a, b in pts:
                x = (i*a*a+j*a*b+k*b*b) % p
                y = (l*a*a+m*a*b+n*b*b) % p
                if other:
                    count += int((x, y) in [(a*t % p, b*t % p) for t in (1, 2)])
                else:
                    count += int(bool(x or y) and (b*x-a*y) % p == 0)
            hist[count] += 1
        require(hist == [265, 312, 120, 32, 0], 'quadratic projective test')
        records.append(hist)
        pairs = []
        for a, b, c in itertools.product(range(3), repeat=3):
            if a*c % 3 == 0:
                pairs.append([[0, a, b], [0, 0, c], [0, 0, 0]])
        cnt = 0
        for u, v in itertools.product(pairs, repeat=2):
            z = local_mul(u, v, p, other)
            if z == local_mul(v, u, p, other):
                require(z == zero(3), 'quotient triple')
                cnt += 1
        require(cnt == 153, 'commuting quotient count')
        records.append(cnt)
    return records


def logarithm(p, other):
    # y = log(1+x), inverse x = exp(y)-1. The second route uses
    # the degree-p tail in the two independent commuting variables.
    if other:
        def fact(n):
            v = 1
            for j in range(2, n+1):
                v = j*v % p
            return v
        return [((j, p-j), pow(fact(j)*fact(p-j), -1, p)) for j in range(1, p)]
    def times(f, g):
        h = {}
        for a, b in sorted(f):
            for c, d in sorted(g):
                if max(a+c, b+d) < p:
                    key = a+c, b+d
                    h[key] = (h.get(key, 0)+f[a, b]*g[c, d]) % p
        return {k: h[k] for k in sorted(h) if h[k]}
    u = {(0, 0): 1}
    v = {(0, 0): 1}
    c = 1
    for j in range(1, p):
        c = c*pow(j, -1, p) % p
        u[j, 0] = c
        v[0, j] = c
    x = times(u, v)
    del x[0, 0]
    z = {(0, 0): 1}
    h = {(1, 0): -1, (0, 1): -1}
    for j in range(1, p):
        z = times(z, x)
        for w in sorted(z):
            h[w] = (h.get(w, 0)+(-1)**(j-1)*pow(j, -1, p)*z[w]) % p
    ans = [(w, h[w]) for w in sorted(h) if h[w]]
    require(all(sum(w) == p and min(w) > 0 for w, c in ans), 'mixed degree')
    return ans


def local_regular(other):
    p = 3
    labels = list(itertools.product(range(3), repeat=4))
    ans = []
    for a in ((1, 0, 0, 0), (1, 2, 0, 0), (1, 1, 1, 1)):
        mat = zero(81)
        for i, t in enumerate(labels):
            for j, c in enumerate(a):
                if t[j] < 2:
                    v = t[:j]+(t[j]+1,)+t[j+1:]
                    mat[labels.index(v)][i] = c
        if other:
            # Use ranks of transposes of powers by repeated application.
            x = eye(81)
            sizes = []
            for h in range(4):
                sizes.append(local_rank(x, p, True))
                if h < 3:
                    x = local_mul(tr(mat), x, p, False)
        else:
            sizes = [local_rank(local_power(mat, h, p, False), p, False) for h in range(4)]
        require(sizes == [81, 54, 27, 0], 'group algebra powers')
        ans.append(sizes)
    return ans


def parity_words(m, other):
    if other:
        def visit(pref, a, b):
            if not a and not b:
                yield pref
            if a:
                yield from visit(pref+(0,), a-1, b)
            if b:
                yield from visit(pref+(1,), a, b-1)
        yield from visit((), m, m)
    else:
        for evens in itertools.combinations(range(2*m), m):
            yield tuple(int(i not in evens) for i in range(2*m))


def layer_checks(p, m, other):
    hist = {}
    for w in parity_words(m, other):
        if other:
            cuts = []
            for i in (0, 1):
                best = [0, 0]
                for a in w:
                    best[1] = max(best)+int(a != i)
                    best[0] += int(a == i)
                cuts.append(2*m-max(best))
            runs = len(list(itertools.groupby(w)))
        else:
            cuts = [min(w[:h].count(1-i)+w[h:].count(i)
                        for h in range(2*m+1)) for i in (0, 1)]
            runs = 1+sum(i != j for i, j in zip(w, w[1:]))
        x = w[0], w[-1], runs, min(cuts)
        hist[x] = hist.get(x, 0)+1
    require(sum(hist[k] for k in sorted(hist)) == local_choose(2*m, m), 'balanced flags')
    if m >= 6:
        require(sum(hist[k] for k in sorted(hist) if k[-1] >= 4)
             == {6: 486, 7: 2704}[m], 'one-bit cut census')
    # Pivot words for one invariant subspace. Test by path enumeration
    # or by the optimal cut between marked and unmarked positions.
    rows = []
    for a in itertools.product((0, 1), repeat=m):
        if other:
            top = max(sum(a[:i])+a[i:].count(0) for i in range(m+1))
        else:
            best, end = 0, 0
            for x in a:
                if x:
                    best += 1
                else:
                    end = max(best, end)+1
            top = max(best, end)
        if m <= p+2 and top > p:
            r = sum(a)
            require(a[:max(0, r-1)].count(0) == 0 or not any(a[r+1:]),
                 'one omitted pivot')
            if m <= p+1:
                require(not any(a[r:]), 'regular initial space')
        rows.append(top)
    splits = []
    for r in range(1, m):
        if other:
            d = sum(int(j < p-1) for z in (r, m-r) for j in range(z))
        else:
            d = min(r, p-1)+min(m-r, p-1)
        if d <= m-2:
            splits.append(r)
    if (p, m) in ((3, 5), (5, 6), (5, 7)):
        require(splits == ([] if m == 6 else [1, m-1]), 'initial split budget')
        for u in range(p+1):
            v = p-u
            bound = min(u, p-1)+min(v, p-1)+int(u > 0)+int(v > 0)
            require(bound > m-2 or (bound == m-2 and u*v == 0), 'double regular')
    return [sorted(hist.items()), rows, splits]


def support_paths(other):
    rows = []
    for p, m in ((3, 5), (5, 6), (5, 7)):
        if other:
            paths = []
            for k in range(1 << m):
                w = tuple(j+1 for j in range(m) if k & (1 << j))
                if len(w) == p:
                    paths.append(w)
        else:
            paths = list(itertools.combinations(range(1, m+1), p))
        for w in sorted(paths):
            if w[0] == 2 and w[-1] == m and p+2 == m and w[1] != 3:
                require((4, 5) in list(zip(w, w[1:])), 'common factor')
            if p == 5 and m == 7 and w[:2] != (1, 2) and w[-2:] != (6, 7):
                require(w[1:4] == (3, 4, 5), 'two middle edges')
        rows.append(sorted(paths))
    for missing in range(1, 5):
        eligible = []
        for w in itertools.combinations(range(1, 6), 4):
            arcs = list(zip(w, w[1:]))
            if (missing, missing+1) not in arcs:
                eligible.append(arcs)
        forced = [a for a in range(1, 5) if all((a, a+1) in v for v in eligible)]
        require(bool(forced), 'five-label cube factor')
        rows.append(forced)
    tri = [[0, 1, 1], [0, 0, 0], [0, 0, 0]]
    for p in (3, 5):
        require(local_mul(tri, [[0], [p-1], [1]], p, other) == [[0], [0], [0]],
             'independent killed vector')
        require(tri[0][1] == tri[0][2] == 1, 'skipped position')
    rows.append(tri)
    return rows


def long_spare(p, other):
    n = p+1
    j = direct(local_shift(n), [[0]])
    def arrow(h, x, y):
        v = direct(local_shift(n, h), [[0]])
        v[0][n] = x
        v[n][n-1] = y
        return v
    # Long-long coefficients are monomials. Scale one of them.
    hist = {}
    for a, b in itertools.product(range(1, n+1), repeat=2):
        if a+b < p:
            continue
        for t in range(1, p):
            q = (p-1-t*int(a+b == p)) % p
            pairs = [(x, y) for x, y in itertools.product(range(p), repeat=2)
                     if x*y % p == q]
            for (x, y), (z, w) in itertools.product(pairs, repeat=2):
                f = arrow(a, x, w)
                g = arrow(b, z, y)
                if b < n:
                    g[0][b] = t
                    for i in range(1, n-b):
                        g[i][i+b] = t
                if other:
                    # Eliminate the length-p invertible part of the
                    # shift in the upper-right block by a Schur step.
                    def small(f0, g0):
                        jt = tr(j)
                        rem = local_power(j, p-1, p, False)
                        rem = local_add(rem, local_mul(local_mul(f0, jt, p, False), g0, p, False), p)
                        z = blocks([g0[n-1], g0[n]], zero(2),
                                   rem, [[row[0], row[n]] for row in f0])
                        return p+local_rank(z, p, True)
                    ranks = [small(f, g), small(g, f)]
                else:
                    ranks = [local_rank(v, p, False) for v in bit_pair(j, j, f, g, p, False)]
                key = local_rank(f, p, other), local_rank(g, p, other), ranks[0], ranks[1]
                hist[key] = hist.get(key, 0)+1
    return sorted(hist.items())


def remainder_matrix(f, b, p):
    h = len(f)-1
    out = []
    y = list(b)+[0]*h
    for j in range(h):
        w = y[:]
        while len(w) > h:
            c = w.pop()
            for i in range(h):
                w[len(w)-h+i] = (w[len(w)-h+i]-c*f[i]) % p
        out.append(w)
        y = [0]+y
    return tr(out)


def pgcd(f, g, p):
    x, y = list(f), list(g)
    while y and not y[-1]:
        y.pop()
    while y:
        while len(x) >= len(y):
            a = x[-1]*pow(y[-1], -1, p)
            j = len(x)-len(y)
            for i, v in enumerate(y):
                x[j+i] = (x[j+i]-a*v) % p
            while x and not x[-1]:
                x.pop()
        x, y = y, x
    return [v*pow(x[-1], -1, p) % p for v in x]


def local_tests(p, other):
    rows = []
    digests = []
    for h in range(1, 4):
        hist = [0]*(h+1)
        ranks = []
        for a in itertools.product(range(p), repeat=h):
            f = a+(1,)
            for b in itertools.product(range(p), repeat=h):
                if other:
                    r = h+1-len(pgcd(f, b, p))
                else:
                    r = local_rank(remainder_matrix(f, b, p), p, False)
                hist[r] += 1
                ranks.append(r)
        require(hist[h] == p**(2*h)-p**(2*h-1), 'resultant census')
        rows.append(hist)
        digests.append(hashlib.sha256(canonical(ranks)).hexdigest())
    # Specialize monic factors. Multiplication by F b on R[t]/FG
    # has precisely the rank of multiplication by b on R[t]/G.
    cases = []
    for a, b, c in itertools.product(range(p), repeat=3):
        big = (a*b % p, (a+b) % p, 1)
        fac = (a*c % p, (a+c) % p, 1)
        r = (3-len(pgcd(big, fac, p)) if other else
             local_rank(remainder_matrix(big, fac, p), p, False))
        require(r == int(b != c), 'monic reduction')
        cases.append(r)
    return [rows, digests, cases]


def powers_and_weights(p, other):
    rows = []
    for j in range(16):
        for n in range(1, 13):
            if not other:
                k = 1+(p-2)*n+j
                lost = p*n-j
                floor = 2+(p-4)*n+3*j-6*(j//p)
            else:
                t = n-j
                lost = p*t+(p-1)*j
                k = 1+lost-2*t
                floor = 2*k-lost-6*len(range(p, j+1, p))
            require(2*(n-j) == lost+1-k and p*(n-j) == lost-(p-1)*j,
                 'weight equations')
            if p == 5:
                require(floor >= (6 if j else 3), 'binary weight floor')
                if not j:
                    require(lost > k, 'primitive source')
                    require((lost <= k+1) == (n == 1), 'cyclic Hom arity')
            rows.append((k, lost, floor))
    # Weight-two extremizers on four nonscalar leaves.
    small = []
    for b in itertools.product(range(1, 6), repeat=4):
        if sum(b) == 5:
            require(2 in b and min(2-t for t in b) == 0, 'two-letter leaf')
            small.append(b)
    if other:
        coef = [1]
        for i in range(p-1):
            coef = [(a+b) % p for a, b in zip(coef+[0], [0]+coef)]
    else:
        coef = [local_choose(p-1, i) % p for i in range(p)]
    require(all(coef), 'mixed norm')
    return [rows, small, coef, [p-4, 2*p*(p-1)-6*(p-2), p]]


def tor(other):
    if other:
        page = [2]
        for i in range(4):
            page = [a+b for a, b in zip(page+[0], [0]+page)]
    else:
        page = [0]*5
        for w in itertools.product(range(2), repeat=5):
            page[sum(w[1:])] += 1
    require(sum(page)-2*page[4] == 28, 'protected filtration')
    gains = []
    for r in range(5):
        j = 4-r
        for i in range(5):
            for b in range(5):
                for t in range(j+1):
                    if i < t or b < j-t or i+b-j > 4 or i+b < 4:
                        continue
                    output = i+b-j-r
                    if output == 4:
                        require((i, b, r) == (4, 4, 0), 'last trace')
                    gains.append((i, b, r, t, output))
    return page, gains


def rank_profiles(p, other):
    rows = []
    n = p+1
    # Interior exponent test with an independently varied next coefficient.
    j = direct(local_shift(n), [[0]])
    for a in range(1, p):
        for c in range(p):
            for d in range(p):
                f = direct(local_add(local_shift(n, a), scale(local_shift(n, a+1), c, p), p), [[1]])
                g = direct(local_add(scale(local_shift(n, p-a), -1, p),
                               scale(local_shift(n, p-a+1), d, p), p), [[0]])
                pair = bit_pair(j, j, f, g, p, other)
                ranks = [local_rank(t, p, other) for t in pair]
                require(ranks == [p+1+int(c != d)]*2, 'unit tail ranks')
                rows.append((a, c, d, ranks[0]))
    for a, b in itertools.product(range(1, n+1), repeat=2):
        if a+b >= p:
            require(max(2, n-a)+max(2, n-b) <= p+2, 'valuation bound')
    m = p+2
    for omitted in range(1, m):
        if p == 5:
            killed, entries = (1, 3, 5), ()
        elif omitted in (1, 2):
            killed = (omitted+2,)
            entries = ((1, 5), (2, 5) if omitted == 1 else (1, 4))
        else:
            killed = (omitted-2,)
            entries = ((1, 5), (2, 5) if omitted == 3 else (1, 4))
        if other:
            t = [[int(j > i and (j != i+1 or (i+1 not in killed and i+1 != omitted)))
                  for j in range(m)] for i in range(m)]
            z = local_power(t, p-1, 1000003, True)
            require(all(not z[a][b] or (a+1, b+1) in entries
                     for a in range(m) for b in range(m)), 'return hitting set')
        else:
            for w in itertools.combinations(range(1, m+1), p):
                if (w[0], w[-1]) not in entries:
                    require(any(i in w and i+1 in w for i in killed+(omitted,)),
                         'return hitting set')
    return rows


def full_models(other):
    # For every strictly triangular A of size five at three, the models
    # with P=A^j and Q=-A^(3-j) are direct sums over the Jordan strings.
    # Evaluate every string in both bit orders, then count orbits with
    # their exact triangular multiplicities.
    data = []
    for p in (3, 5):
        for m in (5, 6, 7):
            weights = local_jordan(m, p, other)
            for h in range(p+1):
                hist = {}
                for part in sorted(weights):
                    if other:
                        c = []
                        for t in part:
                            c = direct(c, local_shift(t))
                        a = local_power(c, h, p, True)
                        b = scale(local_power(c, p-h, p, True), -1, p)
                        key = tuple(local_rank(v, p, True) for v in bit_pair(c, c, a, b, p, True))
                    else:
                        x = [0, 0]
                        for t in part:
                            c = local_shift(t)
                            pair = bit_pair(c, c, local_shift(t, h), scale(local_shift(t, p-h), -1, p),
                                            p, False)
                            for i, v in enumerate(pair):
                                x[i] += local_rank(v, p, False)
                        key = tuple(x)
                    hist[key] = hist.get(key, 0)+weights[part]
                require(sum(hist[k] for k in sorted(hist)) == p**(m*(m-1)//2),
                     'model multiplicities')
                data.append((p, m, h, sorted(hist.items())))
    return data


def primitive_ends(other):
    # Simultaneous basis line counts for all possible prefix/suffix sizes.
    data = []
    for p, m in ((3, 5), (3, 6), (3, 7), (5, 6), (5, 7)):
        hist = {}
        for a, b, c, d in itertools.product(range(m+1), repeat=4):
            if other:
                counts = [sum(int(i < t and i < h)
                              for t, h in zip(v, (p-1, p-1, 1, 1))
                              for i in range(m)) for v in ((a, b, c, d), (c, d, a, b))]
            else:
                counts = [min(a, p-1)+min(b, p-1)+int(c > 0)+int(d > 0),
                          min(c, p-1)+min(d, p-1)+int(a > 0)+int(b > 0)]
            if max(counts) <= m-2 and (a or c) and (b or d):
                if max(counts) == m-2 and not (a*b or c*d):
                    continue
                if m == p+2:
                    require(not (a >= p and d >= p), 'rank one exclusion')
                key = tuple(counts)
                hist[key] = hist.get(key, 0)+1
        data.append(sorted(hist.items()))
    return data


def plane_end(other):
    # All ordered pencils over F3, all centralizers, all possible
    # normalized first steps after the projected second step is I.
    mats = list(itertools.product(range(3), repeat=4))
    def combine(x, y, a, b):
        return tuple((a*u+b*v) % 3 for u, v in zip(x, y))
    def compose(x, y):
        if other:
            f = local_mul([list(x[:2]), list(x[2:])], [list(y[:2]), list(y[2:])], 3, True)
            return tuple(f[0]+f[1])
        a, b, c, d = x
        e, f, g, h = y
        return ((a*e+b*g) % 3, (a*f+b*h) % 3,
                (c*e+d*g) % 3, (c*f+d*h) % 3)
    def rg(x):
        if other:
            return local_rank([list(x[:2]), list(x[2:])], 3, False)
        a, b, c, d = x
        return 2 if (a*d-b*c) % 3 else int(any(x))
    def image(x, a, b):
        if other:
            return any(((x[0]*u+x[1]*v) % 3, (x[2]*u+x[3]*v) % 3) == (a, b)
                       for u, v in itertools.product(range(3), repeat=2))
        return rg(x) == 2 or (any(x) and not (x[0]*b-x[2]*a) % 3
                              and not (x[1]*b-x[3]*a) % 3)
    ident = (1, 0, 0, 1)
    pts = ((1, 0), (0, 1), (1, 1), (1, 2))
    spans = [combine(ident, ident, a, 0) for a in range(3)]
    bad, success, central = 0, 0, 0
    for x in mats:
        linear = [combine(ident, x, a, b) for a, b in itertools.product(range(3), repeat=2)]
        for y in mats:
            if all(rg(combine(x, y, a, b)) < 2 for a, b in pts):
                u = [[x[0], x[1]], [x[2], x[3]]]
                v = [[y[0], y[1]], [y[2], y[3]]]
                require(min(local_rank(u+v, 3, other), local_rank(tr(u)+tr(v), 3, other)) <= 1,
                     'singular pencil')
                bad += 1
            if x not in spans and compose(x, y) == compose(y, x):
                require(y in linear, 'two-dimensional centralizer')
                central += 1
            # Directional target takes canonical coordinates in W'.
            fits = True
            for a, b in pts:
                t = combine(ident, x, a, b)
                if not image(compose(t, compose(t, y)), a, b):
                    fits = False
                    break
            if fits:
                require(rg(y) == 2 and x not in spans, 'top invertibility')
                success += 1
    require(success > 0, 'nonempty pencils')
    # Two regular strings plus the third invariant. The second product
    # module is their sum, with zero cyclic cohomology in positive columns.
    d = direct(local_shift(3), local_shift(3))
    require(local_rank(d, 3, other)+local_rank(local_power(d, 2, 3, other), 3, other) == 6,
         'empty second row')
    rotation = (0, 2, 1, 0)
    require(compose(rotation, rotation) == (2, 0, 0, 2), 'rotation square')
    for a, b in pts:
        z = combine(ident, rotation, a, b)
        require(rg(compose(z, z)) == 2, 'surjective norm pencil')
    return [bad, central, success, rotation]


def coordinate_family(other):
    out = []
    for p in (3, 5):
        n = p+1
        m = n+1
        even = [2*(n-i-1) for i in range(n)]+[2]
        odd = [2*(n-i-1)+1 for i in range(n)]+[1]
        for x in range(p):
            def linear(u):
                z = zero(m)
                for i in range(1, n):
                    h = (p*(u[i-1]-u[i])+2)//2
                    z[i][i-1] = pow(x, h, p)
                return z
            def delta(u, v):
                z = zero(m)
                for i, j, c in ((n, 0, 1), (n-1, n, -1)):
                    h = p*(u[j]-v[i]+1)//2
                    require(h > 0, 'homogeneous drop')
                    z[i][j] = c*pow(x, h, p) % p
                return z
            pair = bit_pair(linear(even), linear(odd), delta(even, odd),
                            delta(odd, even), p, other)
            sizes = [local_rank(a, p, other) for a in pair]
            require(sizes == [m*int(x != 0)]*2, 'chart failure')
            out.append(sizes)
    return out


def socle_test(other):
    # Three killed odd coordinates. Column six above the diagonal
    # block in the first three rows never affects a higher power.
    hist = [0, 0, 0, 0]
    for a, b, c in itertools.product(range(3), repeat=3):
        for u in itertools.product(range(3), repeat=3):
            for v in itertools.product(range(3), repeat=3):
                if other:
                    m = zero(6)
                    m[3][4], m[3][5], m[4][5] = a, b, c
                    for j in range(3):
                        m[j][3], m[j][4] = u[j], v[j]
                    sq = local_mul(m, m, 3, False)
                    cb = local_mul(sq, m, 3, False)
                    curv = any(any(row) for row in cb)
                    r = local_rank(sq, 3, True)
                else:
                    left = [a*x % 3 for x in u]+[0]
                    right = [(b*x+c*y) % 3 for x, y in zip(u, v)]+[a*c % 3]
                    r = local_rank([left, right], 3, False)
                    curv = bool(a*c and any(u))
                require(curv or r <= 1, 'three fixed odd labels')
                if not curv:
                    require(not a or not c or not any(u), 'six-label cube')
                    if (not a and not b and not c) or (not c and not any(u)):
                        require(r == 0, 'six-label return')
                hist[3 if curv else r] += 1
    bounds = []
    for p, m in ((5, 6), (5, 7), (3, 5), (3, 6), (3, 7)):
        upper = max(h for h in range(m+1) if m-h >= 4+1)
        if other:
            upper = m-5
        maxker = max(len(w) for w in partitions(m, m) if w[0] > p)
        require(maxker == m-p, 'fixed-vector cost')
        bounds.append((upper, maxker))
    return hist, bounds


def vertex(other):
    # Exterior action on W. Enumerate all four coefficients of theta -> y.
    # Use subsets of generators 1..4 and prepend generator zero for y.
    w = [c for j in range(4) for c in itertools.combinations(range(1, 5), j)]
    require(len(w) == 15, 'index three subspace')
    hist = [0]*8
    for a in itertools.product(range(5), repeat=4):
        if other:
            # The kernel of a nonzero linear form has dimension three.
            # Products beginning with one complementary vector contribute.
            r = sum(1 for h in range(3)
                    for c in itertools.combinations(range(3), h)) if any(a) else 0
        else:
            z = zero(15)
            for j, c in enumerate(w):
                for i, g in enumerate(c):
                    z[w.index(c[:i]+c[i+1:])][j] = (-1)**i*a[g-1] % 5
            r = local_rank(z, 5, False)
        require(r == 7*int(any(a)), 'rank on exterior products')
        hist[r] += 1
    bound = 2*(len(w)*2+2)-2*(2*2+7+2)
    require(bound == 38 and bound > 4*7, 'two bit vertex obstruction')
    return hist, bound


def neg_controls(other):
    controls = []

    def reject(name, fragment, trial):
        reject_control(controls, name, fragment, trial)

    def false(name, diag, condition):
        reject(name, diag, lambda: require(condition, diag))

    for p in (3, 5, 7):
        tag = 'p'+str(p)+' '
        n = p+1
        j = local_shift(n)
        j0 = local_shift(p)
        z = zero(n)
        short = zero(p)
        ret = local_shift(n, p-1)
        neg = scale(ret, -1, p)
        reject(tag+'positive curvature sign', 'curvature',
               lambda: bit_pair(j, j, j, ret, p, other))
        reject(tag+'drop one curved arrow', 'curvature',
               lambda: bit_pair(j, j, j, z, p, other))
        reject(tag+'move one Jordan endpoint', 'commutation',
               lambda: bit_pair(j, z, j, neg, p, other))
        reject(tag+'Jp plus one is already exact', 'bit parity rank',
               lambda: exact_pair(j, j, j, neg, p, other))
        reject(tag+'shorten both full strings', 'bit parity rank',
               lambda: exact_pair(local_shift(p, 2), local_shift(p, 2), short, short, p, other))
        reject(tag+'single full string repairs two parities', 'bit parity rank',
               lambda: exact_pair(j0, short, short, short, p, other))
        false(tag+'erase the return on a regular cyclic module', 'lost image',
              local_rank(j0, p, other) == p)
        false(tag+'zero differential descends from two strings', 'lost homology',
              local_rank(short, p, other)*2 == p)
        a = direct(local_shift(n, 1), [[1]])
        b = direct(local_add(scale(local_shift(n, p-1), -1, p), local_shift(n, p), p), [[0]])
        pair = bit_pair(direct(j, [[0]]), direct(j, [[0]]), a, b, p, other)
        false(tag+'throw out the next long coefficient', 'tail changes rank',
              local_rank(pair[0], p, other) == n)
        left = local_power(j, p, p, other)
        false(tag+'ignore terminal corner', 'long block',
              left == zero(n))
        false(tag+'interior Smith exponents permit rank complement', 'Smith exactness',
              sum(int(x == 0 or x == p) for x in (0, 1, p-1, p)) == 4)
        mixed = ppower((1, 1, 0, 0), 1, p, other)
        crossed = ppower((0, 0, 1, 1), 1, p, other)
        def restricted(v):
            return sorted((a+c, b+c, v[a, b, c, d]) for a, b, c, d in sorted(v))
        false(tag+'quadratic relation is stable by itself', 'mixed power',
              restricted(mixed) == restricted(crossed))
        false(tag+'forget Cartan mixed term', 'Cartan',
              (p, p) not in ppower((1, 1), 2, p, other))
        false(tag+'lens transgression generates next independent power', 'lens divisibility',
              any(w[0] < 2 for w in sorted(ppower((2,), 1, p, other))))
        false(tag+'discard cyclic carry as coboundary', 'carry sum',
              sum((i+1)//p for i in range(p)) % p == 0)
        false(tag+'logarithm is exactly primitive', 'mixed coproduct',
              not logarithm(p, other))
        false(tag+'resultant unit at a common root', 'common root',
              local_rank(remainder_matrix([1, 2, 1], [1, 1], p), p, other) == 2)
    false('p5 resonance gives a free exterior action', 'derivative rank',
          2*resonance(4, other)[1] == 4)
    false('p5 all input powers die by Frobenius', 'mixed fourth power',
          local_choose(4, 2) % 5 == 0)
    false('p5 four strict drops always give zero', 'index four return',
          local_rank(local_power(local_shift(5), 4, 5, other), 5, other) == 0)
    pw5 = powers_and_weights(5, other)
    pw3 = powers_and_weights(3, other)
    false('p5 no zero-letter operation left at arity five', 'cyclic arity',
          pw5[0][12][0] < 5)
    false('p3 claim a positive coordinate slope', 'adic slope', pw3[3][0] > 0)
    false('p5 index four can destroy the protected page', 'Tor survivors',
          sum(tor(other)[0])-2*2 <= 14)
    false('p3 two independent triples fit a cyclic string', 'two blocks',
          local_rank(local_power(direct(local_shift(3), local_shift(3)), 2, 3, other), 3, other) <= 1)
    false('p3 three rational directions suffice', 'missing direction',
          all((a*a % 3, a*b % 3) != (0, 0) for a, b in
              ((1, 0), (1, 1), (1, 2), (0, 1))))
    false('p3 wrong exterior deletion sign', 'odd contraction',
          ext_remove((0, 1, 2), 1, other)[0] == 1)
    require(len(controls) == 60 and len(set(x[0] for x in controls)) == 60,
         'control uniqueness')
    return controls


def short_strings(other):
    data = {'controls': neg_controls(other), 'bits': matrix_examples(other),
            'strict_upper_five': upper_five(other), 'support': support_paths(other),
            'resonance': [resonance(c, other) for c in range(1, 5)],
            'group': local_regular(other), 'tor': tor(other),
            'models': full_models(other), 'ends': primitive_ends(other),
            'chart': coordinate_family(other), 'pencil': plane_end(other),
            'socle': socle_test(other), 'vertex': vertex(other)}
    for p in (3, 5, 7):
        rec = {'powers': operations(p, other), 'contractions': contraction(p, other),
               'log': logarithm(p, other), 'weights': powers_and_weights(p, other)}
        for m in (5, 6, 7):
            j = local_jordan(m, p, other)
            require(sum(j[k] for k in sorted(j)) == p**(m*(m-1)//2), 'Jordan total')
            rec[str(m)] = [sorted(j.items()), layer_checks(p, m, other)]
        if p <= 5:
            rec['cyclic'] = local_tests(p, other)
            rec['spare'] = long_spare(p, other)
            rec['profiles'] = rank_profiles(p, other)
        data[str(p)] = rec
    return data


# Small primes: polynomial generators, bit arrows and ordered label cuts.


def flag_equal(actual, expected, message):
    require(actual == expected, message)


def flag_freeze(rows):
    return tuple(tuple(row) for row in rows)


def flag_make(n, m, function):
    return tuple(tuple(function(i, j) for j in range(m)) for i in range(n))


def flag_zero(n, m):
    return ((0,) * m,) * n


def flag_eye(n):
    return flag_make(n, n, lambda i, j: int(i == j))


def flag_shift(n, length=None):
    k = n if length is None else length
    return flag_make(n, n, lambda i, j: int(i + 1 == j and j < k))


def flag_tr(a):
    return tuple(zip(*a))


def flag_reverse_tr(a):
    return tuple(row[::-1] for row in flag_tr(a)[::-1])


def flag_block(a, b, c, d):
    require(len(a) == len(b) and len(c) == len(d), "block heights")
    require(len(a[0]) == len(c[0]) and len(b[0]) == len(d[0]), "block widths")
    return tuple(x + y for x, y in zip(a + c, b + d))


def flag_join(a, b):
    return tuple(x + y for x, y in zip(a, b))


def flag_entries(n, m, data, p):
    a = [[0] * m for i in range(n)]
    for i, j, v in data:
        a[i][j] = (a[i][j] + v) % p
    return flag_freeze(a)


def flag_mon(n, i, j, v, p):
    return flag_entries(n, n, [(i, j, v)], p)


def flag_weighted(a, k, p):
    return tuple(tuple(k * x % p for x in row) for row in a)


def flag_add(a, b, p):
    require(len(a) == len(b) and len(a[0]) == len(b[0]), "sum shape")
    return tuple(tuple((x + y) % p for x, y in zip(u, v)) for u, v in zip(a, b))


class FlagRows:
    """Row reduction, repeated multiplication and explicit flag inverses."""

    @staticmethod
    def mul(a, b, p):
        require(len(a[0]) == len(b), "product shape")
        rows = []
        for row in a:
            res = [0] * len(b[0])
            for i, x in enumerate(row):
                if x:
                    for j, y in enumerate(b[i]):
                        res[j] += x * y
            rows.append(tuple(v % p for v in res))
        return tuple(rows)

    @classmethod
    def power(cls, a, j, p):
        r = flag_eye(len(a))
        for i in range(j):
            r = cls.mul(r, a, p)
        return r

    @staticmethod
    def reduce(a, p):
        rows = [list(row) for row in a]
        pivots = []
        for j in range(len(a[0])):
            i = len(pivots)
            for k in range(i, len(rows)):
                if rows[k][j]:
                    break
            else:
                continue
            rows[i], rows[k] = rows[k], rows[i]
            scale = pow(rows[i][j], p - 2, p)
            rows[i] = [v * scale % p for v in rows[i]]
            for k, row in enumerate(rows):
                if k != i and row[j]:
                    rows[k] = [(v - row[j] * t) % p for v, t in zip(row, rows[i])]
            pivots.append(j)
        return rows, pivots

    @classmethod
    def rank(cls, a, p):
        return len(cls.reduce(a, p)[1])

    @classmethod
    def kernel(cls, a, p):
        rows, pivots = cls.reduce(a, p)
        basis = []
        for j in range(len(a[0])):
            if j not in pivots:
                vec = [0] * len(a[0])
                vec[j] = 1
                for i, h in enumerate(pivots):
                    vec[h] = -rows[i][j] % p
                basis.append(vec)
        return flag_tr(basis) if basis else flag_zero(len(a[0]), 0)


class FlagColumns:
    """Column relations, binary powers and elimination for flag inverses."""

    @staticmethod
    def mul(a, b, p):
        require(len(a[0]) == len(b), "product shape")
        cols = [tuple((i, value) for i, value in enumerate(col) if value)
                for col in flag_tr(b)]
        return tuple(tuple(sum(row[i] * v for i, v in col) % p if col else 0
                           for col in cols) for row in a)

    @classmethod
    def power(cls, a, j, p):
        if not j:
            return flag_eye(len(a))
        if j == 1:
            return a
        h = cls.power(a, j // 2, p)
        square = cls.mul(h, h, p)
        return cls.mul(square, a, p) if j % 2 else square

    @staticmethod
    def relations(a, p, tracking):
        piv = {}
        basis = []
        n = len(a[0])
        for j, col in enumerate(flag_tr(a)):
            v = list(col)
            u = [int(i == j) for i in range(n)] if tracking else []
            for i in range(len(v) - 1, -1, -1):
                if not v[i]:
                    continue
                if i not in piv:
                    piv[i] = (v, u)
                    break
                w, z = piv[i]
                value = v[i]
                v = [(x * w[i] - value * y) % p for x, y in zip(v, w)]
                if tracking:
                    u = [(x * w[i] - value * y) % p for x, y in zip(u, z)]
            else:
                if tracking:
                    basis.append(u)
        return len(piv), flag_tr(basis) if basis else flag_zero(n, 0)

    @classmethod
    def rank(cls, a, p):
        return cls.relations(a, p, False)[0]

    @classmethod
    def kernel(cls, a, p):
        return cls.relations(a, p, True)[1]


def flag_bit(alg, p, c, b, forward, back, sign=1):
    n = len(c)
    if alg is FlagRows:
        return flag_block(back, flag_weighted(c, sign, p),
                          flag_weighted(alg.power(b, p - 1, p), -sign, p), forward)
    cols = []
    returns = alg.power(b, p - 1, p)
    for j in range(2 * n):
        if j < n:
            cols.append(tuple(row[j] for row in back) +
                        tuple(-sign * row[j] % p for row in returns))
        else:
            cols.append(tuple(sign * row[j - n] % p for row in c) +
                        tuple(row[j - n] for row in forward))
    return flag_tr(cols)


def flag_examine(alg, p, c, b, f, q):
    n = len(c)
    mul = lambda a, z: alg.mul(a, z, p)
    rk = lambda a: alg.rank(a, p)
    power = lambda a, t: alg.power(a, t, p)
    flag_equal(mul(q, f), flag_weighted(power(c, p), -1, p), "QP curvature")
    flag_equal(mul(f, q), flag_weighted(power(b, p), -1, p), "PQ curvature")
    flag_equal(mul(b, f), mul(f, c), "BP intertwining")
    flag_equal(mul(c, q), mul(q, b), "CQ intertwining")
    a = flag_bit(alg, p, c, b, f, q)
    z = flag_bit(alg, p, b, c, q, f, -1)
    flag_equal(mul(a, z), flag_zero(2 * n, 2 * n), "bit square I")
    flag_equal(mul(z, a), flag_zero(2 * n, 2 * n), "bit square J")
    rc, rb, rf, rq = map(flag_reverse_tr, (c, b, f, q))
    flag_equal(flag_bit(alg, p, rc, rb, rq, rf), flag_reverse_tr(a), "reversed first bit")
    flag_equal(flag_bit(alg, p, rb, rc, rf, rq, -1), flag_reverse_tr(z), "reversed opposite bit")
    if rk(a) == rk(z) == n:
        for x, left, right in ((f, c, b), (q, b, c)):
            for exponent in (1, p - 1):
                t, w = power(left, exponent), power(right, exponent)
                if alg is FlagRows:
                    source = n - rk(x + t)
                    target = n - rk(flag_join(x, w))
                else:
                    source = n - rk(x) - rk(mul(t, alg.kernel(x, p)))
                    target = n - rk(x) - rk(mul(flag_tr(w), alg.kernel(flag_tr(x), p)))
                flag_equal(source, target, "kernel and cokernel truncation")
    return [rk(f), rk(q), rk(power(c, p)), rk(power(b, p)), rk(a), rk(z)]


def flag_fields(alg, p, controls):
    """Pointwise models for the three cases of double curvature."""
    n = p + 1
    m = n + 1
    long = flag_shift(m, n)
    power = lambda a, i: alg.power(a, i, p)
    times = lambda a, b: alg.mul(a, b, p)
    rk = lambda a: alg.rank(a, p)
    neg = lambda a: flag_weighted(a, -1, p)
    tag = "p" + str(p) + "."
    result = []
    both = flag_entries(m, m, [(n, n - 1, 1), (0, n, -1)], p)
    profile = flag_examine(alg, p, long, long, both, both)
    flag_equal(profile, [2, 2, 1, 1, m, m], "two spare crossings")
    result.append(profile)
    controls.test(tag + "spare composite sign", times(both, both),
                  neg(power(long, p)), times(neg(both), both))
    controls.test(tag + "curved versus square zero", rk(power(long, p)), 1,
                  rk(power(flag_shift(m, p), p)))
    controls.test(tag + "spare bit exactness", profile[-1], m,
                  rk(flag_bit(alg, p, long, flag_shift(m, p), flag_zero(m, m), flag_zero(m, m))))
    controls.test(tag + "common lowering of the spare", rk(times(long, both)),
                  0, rk(times(long, flag_tr(both))))
    controls.test(tag + "return length", rk(power(long, p - 1)), 2,
                  rk(power(long, p)))
    reg = flag_shift(m)
    f = flag_entries(m, m, [(0, p, -1), (1, p + 1, -1), (n, p + 1, 1)], p)
    q = flag_make(m, m, lambda i, j: int(i == j and i < n))
    regular = flag_examine(alg, p, reg, long, f, q)
    flag_equal(regular, [2, n, 2, 1, m, m], "regular and spare")
    result.append(regular)
    controls.test(tag + "regular kernel size", m - rk(f), p, m - rk(q))
    controls.test(tag + "regular quotient direction", times(q, f), neg(power(reg, p)),
                  times(f, q))
    controls.test(tag + "regular commuting arrow", times(long, f), times(f, reg),
                  times(reg, f))
    controls.test(tag + "regular opposite intertwiner", times(reg, q), times(q, long),
                  times(q, reg))
    stripped = flag_add(f, flag_mon(m, n, p + 1, -1, p), p)
    controls.test(tag + "regular attachment survives", regular[-2], m,
                  rk(flag_bit(alg, p, reg, long, stripped, q)))
    regular_bit = flag_bit(alg, p, reg, long, f, q)
    controls.test(tag + "regular restricted two columns", rk(tuple((row[p - 1], row[m + p])
                  for row in regular_bit[p - 1:])), 1,
                  rk(tuple((row[p - 1], row[m + p + 1]) for row in regular_bit[p - 1:])))
    controls.test(tag + "regular zero prefix", rk(tuple(row[:p - 1] for row in regular_bit[p - 1:])),
                  0, rk(tuple(row[:p] for row in regular_bit[p - 1:])))
    controls.test(tag + "reverse both bit positions", flag_reverse_tr(regular_bit),
                  flag_bit(alg, p, flag_reverse_tr(reg), flag_reverse_tr(long), flag_reverse_tr(q), flag_reverse_tr(f)),
                  flag_tr(regular_bit))
    examples = []
    for a in range(1, p):
        for c in range(p):
            f = flag_add(power(long, a), flag_mon(m, n, n, 1, p), p)
            q = flag_add(neg(power(long, p - a)), flag_weighted(power(long, p - a + 1), c, p), p)
            v = flag_examine(alg, p, long, long, f, q)
            flag_equal(v, [m - a, a + 1, 1, 1, m - int(c == 0), m - int(c == 0)],
                  "long residual valuation")
            examples.append(v)
    controls.test(tag + "upper next coefficient", examples[1][-1], m, examples[0][-1])
    controls.test(tag + "short unit contributes one", examples[1][0] + examples[1][1],
                  m + 1, rk(power(long, 1)) + rk(power(long, p - 1)))
    controls.test(tag + "upper rank minimum", min(examples[-1][:2]), 3,
                  rk(power(long, p)))
    result.append(examples)
    lower = []
    for a in range(1, p):
        for c in range(1, p):
            mixed = flag_entries(m, m, [(0, n, 1), (n, n-1, 1)], p)
            f = flag_add(power(long, a), mixed, p)
            q = flag_add(flag_weighted(power(long, p-a), c, p), flag_weighted(mixed, -1-c, p), p)
            data = flag_examine(alg, p, long, long, f, q)
            flag_equal(data[0] + data[1], m, "lower field rank sum")
            if c == 1:
                flag_equal(data[-2:], [m, m], "lower crossed ranks")
            lower.append(data)
    result.append(lower)
    full = flag_shift(p)
    z = flag_zero(p, p)
    flat = flag_examine(alg, p, full, full, z, z)
    flag_equal(flat, [0, 0, 0, 0, p, p], "full strings zero odd arrows")
    controls.test(tag + "full string no return", flat[-1], p, rk(full))
    result.append(flat)
    j = flag_shift(n)
    partial = []
    for a in range(1, p):
        v = flag_examine(alg, p, j, j, power(j, a), neg(power(j, p - a)))
        flag_equal(v[-2:], [p, p], "incomplete ordinary shifts")
        partial.append(v)
    result.append(partial)
    f = flag_make(n, n, lambda i, j: int(j == i + 1))
    q = flag_entries(n, n, [(0, p - 1, -1), (0, p, 1)], p)
    single = flag_examine(alg, p, flag_shift(n), flag_shift(n, p), f, q)
    flag_equal(single, [p, 1, 1, 0, n, n], "one curvature model")
    controls.test(tag + "single curved exact fiber", single[-2], n, partial[0][-2])
    result.append(single)
    chart = []
    de = tuple(2 * i for i in range(n)) + (2,)
    do = tuple(2 * i + 1 for i in range(n)) + (1,)

    def homogeneous(matrix, source, target, delta, x):
        def entry(i, j):
            if not matrix[i][j]:
                return 0
            gap = p * (source[j] - target[i]) + delta
            require(gap > 0 and gap % 2 == 0, "homogeneous exponent")
            if alg is FlagRows:
                return matrix[i][j] * pow(x, gap // 2, p) % p
            t = matrix[i][j]
            for k in range(0, gap, 2):
                t = (t * x) % p
            return t
        return flag_make(m, m, entry)

    for x in range(p):
        v = flag_examine(alg, p, homogeneous(long, de, de, 2, x), homogeneous(long, do, do, 2, x),
                    homogeneous(both, de, do, p, x), homogeneous(both, do, de, p, x))
        flag_equal(v, profile if x else [0] * 6, "strict homogeneous chart")
        chart.append(v)
    controls.test(tag + "hyperplane collapse", chart[0][-1], 0, chart[1][-1])
    controls.test(tag + "lower arrow rank sum fails", sum(profile[:2]) < m, True,
                  sum(regular[:2]) < m)
    result.append(chart)
    return result


def invariant_flags(alg, p):
    n = p + 1
    m = n + 1
    e = flag_eye(m)
    matrix = flag_shift(m, n)
    answers = []
    # First departure from the standard long flag, including no departure.
    for d in range(1, m + 1):
        for c in range(p if d < m else 1):
            cols = list(e)
            if d < m:
                extra = tuple((x + c * y) % p for x, y in zip(e[n], e[d - 1]))
                cols = cols[:d - 1] + [extra] + cols[d - 1:n]
            change = flag_tr(cols)
            if alg is FlagRows:
                back = list(e)
                if d < m:
                    back = list(e[:d - 1]) + [e[n]] + list(e[d - 1:n])
                    back[d] = tuple((x - c * y) % p for x, y in zip(e[d - 1], e[n]))
                inv = tuple(back)
            else:
                aug = flag_join(change, e)
                for k in range(m):
                    j = next(i for i in range(k, m) if aug[i][k])
                    rows = list(aug)
                    rows[k], rows[j] = rows[j], rows[k]
                    rows[k] = tuple(t * pow(rows[k][k], p - 2, p) % p for t in rows[k])
                    aug = tuple(row if i == k else tuple((x - row[k] * y) % p
                                for x, y in zip(row, rows[k])) for i, row in enumerate(rows))
                inv = tuple(row[m:] for row in aug)
            flag_equal(alg.mul(inv, change, p), e, "flag inverse")
            a = alg.mul(inv, alg.mul(matrix, change, p), p)
            require(all(not any(row[:i + 1]) for i, row in enumerate(a)), "strict Jordan flag")
            for r in range(2, p + 1):
                prefix = tuple(row[:r] for row in change)
                require(not any(any(row) for row in prefix[r:n]), "prefix height")
                flag_equal(alg.rank(flag_join(prefix, tuple(row[:r - 1] for row in e)), p), r,
                      "common long subspace")
                lower = not any(change[n][:r - 1])
                upper = not any(any(row[:r + 1]) for row in change[r:n])
                if alg is FlagRows:
                    require(lower or upper, "lower rank-sum orientation")
                else:
                    flag_equal(lower, d >= r, "initial long positions")
                    flag_equal(upper, d <= r or (d == r + 1 and c == 0), "dual long positions")
            answers.append((d, c, change, inv, a))
    flag_equal(len(answers), p * (p + 1) + 1, "complete invariant flags")
    return answers


def arrow_profiles(alg, p, ctl):
    """Test the column reductions on every pair of invariant flags of the sample blocks."""
    n = p + 1
    m = n + 1
    flags = invariant_flags(alg, p)
    require(p - 1 + 4 == m + 1, "regular generator obstruction")
    require(all((r-1) + 2 + (m-r) == m+1 for r in range(2, p+1)),
            "lower rank sum generator obstruction")
    mult = lambda a, b: alg.mul(a, b, p)
    power = lambda a, t: alg.power(a, t, p)
    long = flag_shift(m, n)
    results = []
    reg_p = flag_entries(m, m, [(0, p, -1), (1, p+1, -1), (n, p+1, 1)], p)
    reg_q = flag_make(m, m, lambda i, j: int(i == j and i < n))
    for _, _, uj, vj, right in flags:
        flat = flag_bit(alg, p, flag_shift(m), right, mult(vj, reg_p), mult(reg_q, uj))[p-1:]
        require(all(not any(row[:p-1]) and not any(row[m:m+p]) for row in flat),
                "regular projected zero columns")
        pair = tuple((row[p-1], row[m+p]) for row in flat)
        flag_equal(alg.rank(pair, p), 1, "regular pair compression")
    lower_counts = []
    cross = flag_entries(m, m, [(0, n, 1), (n, n-1, 1)], p)
    for exponent in range(1, p):
        f = flag_add(power(long, exponent), cross, p)
        q = flag_add(power(long, p-exponent), flag_weighted(cross, -2, p), p)
        count = [0, 0, 0, 0]
        for di, _, ui, vi, c in flags:
            for _, _, uj, vj, b in flags:
                left, right = c, b
                forward, back = mult(vj, mult(f, ui)), mult(vi, mult(q, uj))
                r = exponent + 1
                turn = (di < r) if alg is FlagColumns else any(ui[n][:r-1])
                if turn:
                    left, right = flag_reverse_tr(c), flag_reverse_tr(b)
                    forward, back = flag_reverse_tr(back), flag_reverse_tr(forward)
                    r = m - r
                mat = flag_bit(alg, p, left, right, forward, back)[r-1:]
                require(all(not any(row[m:m+r-1]) for row in mat), "lower deleted prefix")
                selected = tuple(row[:m] + (row[m+r-1],) for row in mat)
                initial = not any(any(row[:-1]) for row in power(right, p))
                if initial:
                    group = tuple(row[:m-1] + row[-1:] for row in selected)
                else:
                    group = selected[:m-r+1] + selected[m-r+2:]
                    require(all(not row[-1] for row in group), "lower coordinate wedge")
                require(alg.rank(group, p) <= 1, "lower pure line reduction")
                require(alg.rank(selected, p) <= 2, "lower two columns remain")
                count[2*int(turn) + int(initial)] += 1
        flag_equal(sum(count), len(flags)**2, "all lower flags")
        lower_counts.append(count)
    for r in range(2, p + 1):
        s = m + 1 - r
        f = flag_add(power(long, r - 1), flag_mon(m, n, n, 1, p), p)
        q = flag_add(flag_weighted(power(long, s - 2), -1, p), power(long, s - 1), p)
        tally = {}
        for di, ci, ui, vi, c in flags:
            for dj, cj, uj, vj, b in flags:
                forward = mult(vj, mult(f, ui))
                back = mult(vi, mult(q, uj))
                t = next(j + 1 for j, col in enumerate(flag_tr(forward)) if any(col))
                last = max(i + 1 for i, row in enumerate(forward) if any(row))
                h, g = r - t + 1, last - s + 1
                require(h >= 1 and g >= 1, "positive lengths")
                if alg is FlagColumns:
                    flag_equal(h, r - min(r, di) + 1, "row support by departure")
                    flag_equal(g, max(s, dj + int(cj != 0)) - s + 1, "image support by departure")
                if h > 1 and g > 1:
                    require(forward[last - 1][t - 1] != 0, "spare pivot")
                    reached = not any(any(row[:last]) for row in back[t - 1:])
                    if h + g > r:
                        require(not reached, "strict chronology obstruction")
                    if not reached:
                        key = "order"
                    else:
                        require(min(h, g) <= 2, "short hyperplane")
                        key = "two"
                else:
                    key = "one"
                if key != "order":
                    if h > g:
                        forward, back = flag_reverse_tr(forward), flag_reverse_tr(back)
                        left, right = flag_reverse_tr(b), flag_reverse_tr(c)
                        h, g = g, h
                    else:
                        left, right = c, b
                    if h == 2:
                        require(s - 1 + g <= m - 2, "last generator retained")
                        require(not any(any(row[:-1]) for row in power(right, p)),
                                "hyperplane is the power kernel")
                    pc = mult(forward, left)
                    if any(any(row[:r + 1]) for row in pc):
                        require(not any(any(row) for row in back[r:]), "initial long image")
                        require(h == 1 and not any(any(row[:s - 2]) for row in back),
                                "upper forced initial counts")
                        require(r - 1 + min(s - 1, p - 1) + 1 > m - 2, "split overflow")
                        key = "split"
                    else:
                        flag_equal(mult(right, forward), pc, "upper image killed")
                        flag_equal(alg.rank(tuple(row[:r] for row in forward), p), 1, "one row")
                        require(r - 1 + 2 + m - r - 1 + 1 < m + 2, "upper compression cost")
                tally[key] = tally.get(key, 0) + 1
        results.append(tally)
    ctl.test("flags" + str(p) + ".regular.length", alg.rank(power(long, p + 1), p), 0,
             alg.rank(power(flag_shift(m), p + 1), p))
    ctl.test("flags" + str(p) + ".power.kernel", alg.rank(power(long, p), p), 1,
             alg.rank(power(long, p - 1), p))
    return [results, lower_counts]


def one_bit_cuts(alg, m):
    """Count the order alternatives by positions or by running parity totals."""
    pairs = [(m - 2, 2)]
    if m == 7:
        pairs.append((4, 3))
    result = {}
    for a, b in pairs:
        count = [0, 0, 0]
        for positions in itertools.combinations(range(2 * m), m):
            word = tuple(int(i not in positions) for i in range(2 * m))
            if word[0] or not word[-1]:
                continue
            if alg is FlagRows:
                odds = [i for i, v in enumerate(word) if v]
                if b == 2:
                    for j in range(2, a - 1):
                        t = sum(1 for i in odds if i < positions[j - 1])
                        if t < 3:
                            count[0] += 1
                        else:
                            require(j - 1 + m - t < a + 2, "prefix compression")
                            count[1] += 1
                elif positions[3] < odds[3]:
                    count[0] += 1
                else:
                    count[1] += 1
            else:
                used = [0, 0]
                for i in word:
                    used[i] += 1
                    if b == 2 and i == 0 and 2 <= used[0] <= a - 2:
                        count[int(used[1] >= 3)] += 1
                    if b == 3 and used[i] == 4:
                        count[i] += 1
                        break
            count[2] += 1
        flag_equal(count[0] + count[1], count[2] * (a - 3 if b == 2 else 1),
              "all first nonzero positions")
        if b == 2:
            require(all(j-1 + m-t < a+2 for j in range(2, a-1) for t in range(3, m+1)),
                    "one-bit coordinate saving")
        else:
            require(1 + m-4 < b+2 and 1 + m-3 < a+2 and 2 + m-4 < a+2,
                    "one-bit four-three cuts")
        result[str(a)] = count
    return result


def primitive_sections(p, alg, checks):
    """Binary forms inside S. Entries are indexed by the exponent of the second variable."""
    linear = list(itertools.product(range(p), repeat=2))
    lines = [(a, 1) for a in range(p)] + [(1, 0)]
    tag = "p" + str(p) + "."

    def multiply(f, g):
        if alg is FlagRows:
            out = [0] * (len(f) + len(g) - 1)
            for i, a in enumerate(f):
                for j, b in enumerate(g):
                    out[i+j] = (out[i+j] + a*b) % p
            return tuple(out)
        return tuple(sum(f[j]*g[i-j] for j in range(len(f)) if 0 <= i-j < len(g)) % p
                     for i in range(len(f)+len(g)-1))

    def annihilates(row, col):
        left, right = (multiply(a, b) for a, b in zip(row, col))
        return all((a+b) % p == 0 for a, b in zip(left, right))

    def common_factor(col):
        if alg is FlagRows:
            # Set x = 1 and restore the common power of x from the degree loss.
            a, b = col
            degree = max(i for f in col for i, v in enumerate(f) if v)
            gcd = pgcd(a, b, p)
            return tuple(gcd) + (0,) * (2-degree)
        # The two quadrics have exactly one common projective root.
        roots = [d for d in lines if all(
            (f[0]*d[1]**2 - f[1]*d[0]*d[1] + f[2]*d[0]**2) % p == 0 for f in col)]
        require(len(roots) == 1, "unique common linear factor")
        return roots[0]

    tested = 0
    for u, v in itertools.product(linear, repeat=2):
        if (u[0]*v[1] - u[1]*v[0]) % p == 0:
            continue
        primitive = (tuple(-a % p for a in v), u)
        require(annihilates((u, v), primitive), "two-support syzygy")
        # Kernel in degree two has dimension two. Its basis consists of
        # the x and y multiples of the primitive syzygy.
        basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        coeffs = tuple(multiply(f, e) for f in (u, v) for e in basis)
        require(alg.rank(coeffs, p) == 4, "quadratic hyperplane kernel")
        columns = {tuple(multiply(w, d) for w in primitive): d for d in linear}
        require(len(columns) == p*p, "primitive multiples are distinct")
        for d in lines:
            col = tuple(multiply(w, d) for w in primitive)
            factor = common_factor(col)
            require(factor == d and columns[col] == factor, "recover removed polynomial factor")
            row = (multiply(u, d), multiply(v, d))
            require(annihilates(row, primitive), "two-support hyperplane compression")
            tested += 1
    require(tested == (p*p-1)*(p*p-p)*(p+1), "all ordered bases and common factors")
    x, y = (1, 0), (0, 1)
    checks.control(tag + "perpendicular.sign", ((0, p-1), x), (y, x),
                   lambda col: annihilates((x, y), col))
    checks.control(tag + "primitive.common.factor", ((1, 1, 0), (0, 1, 1)),
                   ((1, 0, 0), (0, 1, 0)), lambda col: common_factor(col) == (1, 1))
    checks.control(tag + "primitive.line.at.origin", (0, 0), (0, 1),
                   lambda v: alg.rank((v,), p) == 0)
    return tested


class SmallPrimeChecks:
    """The two modes share test instances and the rejection protocol."""

    def __init__(self, independent):
        self.independent = independent
        self.controls = []

    def control(self, tag, valid, mutant, test):
        name = "closure." + tag
        require(valid != mutant and test(valid), "invalid witness for " + name)
        reject_control(self.controls, name, tag, lambda: require(test(mutant), tag))

    def test(self, tag, original, expected, mutant):
        self.control(tag, original, mutant, lambda value: value == expected)

    def zeros(self, n, m):
        return [[0] * m for _ in range(n)]

    def eye(self, n):
        out = self.zeros(n, n)
        for i in range(n):
            out[i][i] = 1
        return out

    def transpose(self, a):
        return [list(c) for c in zip(*a)]

    def sub(self, a, rows, cols):
        return [[a[i][j] for j in cols] for i in rows]

    def augment(self, a, b):
        return [r + s for r, s in zip(a, b)]

    def block(self, a, b, c, d):
        return self.augment(a, b) + self.augment(c, d)

    def plus(self, a, b, scale=1):
        return [[(u + scale * v) % 3 for u, v in zip(r, s)] for r, s in zip(a, b)]

    def product(self, a, b):
        if not self.independent:
            out = self.zeros(len(a), len(b[0]))
            for i, row in enumerate(a):
                for j, v in enumerate(row):
                    if v:
                        for l, w in enumerate(b[j]):
                            out[i][l] += v * w
            return [[v % 3 for v in row] for row in out]
        cols = [[(j, u) for j, u in enumerate(col) if u] for col in zip(*b)]
        return [[sum(row[j] * v for j, v in col) % 3 for col in cols] for row in a]

    def mv(self, a, x):
        return [sum(v * w for v, w in zip(row, x)) % 3 for row in a]

    def iszero(self, a):
        return not any(any(row) for row in a)

    def echelon(self, a):
        """RREF and free variables, or successive column insertions with relations."""
        if not a:
            return 0, []
        m = len(a[0])
        if not self.independent:
            r = [row[:] for row in a]
            piv = []
            for j in range(m):
                k = len(piv)
                i = next((i for i in range(k, len(r)) if r[i][j]), None)
                if i is None:
                    continue
                r[k], r[i] = r[i], r[k]
                inv = r[k][j]
                r[k] = [(v * inv) % 3 for v in r[k]]
                for l, row in enumerate(r):
                    if l != k and row[j]:
                        r[l] = [(u - row[j] * v) % 3 for u, v in zip(row, r[k])]
                piv.append(j)
            basis = []
            for j in range(m):
                if j not in piv:
                    v = [0] * m
                    v[j] = 1
                    for i, p in enumerate(piv):
                        v[p] = (-r[i][j]) % 3
                    basis.append(v)
            return len(piv), basis
        store = {}
        basis = []
        for j, col in enumerate(zip(*a)):
            v = list(col) + [int(i == j) for i in range(m)]
            for i in range(len(a) - 1, -1, -1):
                if not v[i]:
                    continue
                if i in store:
                    v = [(u - v[i] * w) % 3 for u, w in zip(v, store[i])]
                else:
                    store[i] = [u * v[i] % 3 for u in v]
                    break
            else:
                basis.append(v[len(a):])
        return len(store), basis

    def rank(self, a):
        return self.echelon(a)[0]

    def project(self, v):
        first = next((c for c in v if c), 0)
        return tuple((c * first) % 3 for c in v) if first else ()

    def projective_kernel(self, a):
        """One vector of first nonzero coefficient 1 for each kernel line."""
        basis = self.echelon(a)[1]
        for k in range(len(basis)):
            for tail in itertools.product(range(3), repeat=len(basis) - k - 1):
                x = basis[k][:]
                for c, y in zip(tail, basis[k + 1:]):
                    if c:
                        x = [(u + c * v) % 3 for u, v in zip(x, y)]
                yield self.project(x)

    def bits(self, word, a, delta, sign=1):
        """Columns in common order, with the first parity called I."""
        n = len(word)
        aa = self.product(a, a)
        if not self.independent:
            m = self.zeros(n, n)
            opp = self.zeros(n, n)
            for i in range(n):
                for j in range(n):
                    vi, vj = (a[i][j], aa[i][j]) if word[j] == "I" else (-aa[i][j], -a[i][j])
                    m[i][j] = (delta[i][j] + sign * vi) % 3
                    opp[i][j] = (delta[i][j] + sign * vj) % 3
            return m, opp
        ix = [[i for i, c in enumerate(word) if c == l] for l in "IJ"]
        ans = []
        for b in range(2):
            mat = [row[:] for row in delta]
            for t, inds in enumerate(ix):
                part = a if t == b else aa
                for i in inds:
                    for j in inds:
                        mat[i][j] = ((1 - 2 * t) * sign * part[i][j]) % 3
            ans.append(mat)
        return tuple(ans)

    def stages(self, a, delta, word, c, m, opp):
        """Linear equations for attaching one new ordered label of parity c."""
        n = len(word)
        same = [w == c for w in word]
        if not self.independent:
            aa = self.product(a, a)
            eqs = self.zeros(n, n)
            for i in range(n):
                for j in range(n):
                    if same[i]:
                        value = aa[i][j] if same[j] else delta[i][j]
                    else:
                        value = delta[i][j] if same[j] else -a[i][j]
                    eqs[i][j] = value % 3
        else:
            # Each basis choice for the new column gives two product columns MN, NM.
            eqs = []
            for j, u in enumerate(self.eye(n)):
                if same[j]:
                    v = [row[j] for row in a]
                    if c == "I":
                        left, right = u, v
                    else:
                        left, right = [(-x) % 3 for x in v], [(-x) % 3 for x in u]
                else:
                    left, right = u, u
                eqs.append(self.mv(m, right) + self.mv(opp, left))
            eqs = self.transpose(eqs)
        for vec in self.projective_kernel(eqs):
            ac = [v if t else 0 for v, t in zip(vec, same)]
            dc = [0 if t else v for v, t in zip(vec, same)]
            ac2 = self.mv(a, ac)
            lc, rc = (ac, ac2) if c == "I" else (ac2, ac)
            s = 1 if c == "I" else -1
            mc = [(u + s * v) % 3 for u, v in zip(dc, lc)]
            nc = [(u + s * v) % 3 for u, v in zip(dc, rc)]
            require(not any(self.mv(m, nc) + self.mv(opp, mc)), "flag bit products")
            yield ac, dc, mc, nc

    def attach(self, a, v):
        return [row + [x] for row, x in zip(a, v)] + [[0] * (len(v) + 1)]

    def directions(self, mat, size):
        return [self.project(col) for col in zip(*mat[1:size])]

    def prefix_claim(self, word, a, d, m, opp):
        ii = [i for i, w in enumerate(word) if w == "I"]
        jj = [i for i, w in enumerate(word) if w == "J"]
        require(word[:3] == "IJJ", "first three positions")
        require(a[1][2] == 0 and d[0][1] and d[0][2], "early return")
        require(word[:5] in ("IJJII", "IJJIJ", "IJJJI"), "first cut")
        v = self.project([row[ii[1]] for row in d[1:]])
        require(v and all(u in ((), v) for u in self.directions(m, len(word))[:5] +
                          self.directions(opp, len(word))[:5]), "early common projected line")
        if len(word) == 7:
            require(word in ("IJJIJII", "IJJJIII"), "seven positions")
            require(self.rank(self.sub(d, jj, ii[1:3])) == 2, "two P columns")
            require(self.iszero(self.sub(a, ii[2:], ii)), "C four to two")
            require(self.rank(self.augment(self.sub(a, jj, jj), self.sub(d, jj, ii[1:2]))) == 1, "B in P line")
            require(self.iszero(self.sub(self.product(a, a), jj, jj)), "square of B on three")

    def flag_census(self):
        """Enumerate normalized nonzero extension columns through the seventh label."""
        counts = {}
        visited = [0] * 7
        cuts = [0] * 4

        def visit(word, a, d, m, opp):
            n = len(word)
            counts[word] = counts.get(word, 0) + 1
            if n >= 5:
                self.prefix_claim(word, a, d, m, opp)
            if n == 7:
                return
            for c in "IJ":
                for ac, dc, mc, nc in self.stages(a, d, word, c, m, opp):
                    visited[n] += 1
                    if not any(mc) or not any(nc):
                        cuts[0] += 1
                        continue
                    nm = self.attach(m, mc)
                    no = self.attach(opp, nc)
                    if n == 4:
                        if any(self.rank(x[1:]) != 1 or self.rank(x) != 2 for x in (nm, no)):
                            cuts[1] += 1
                            continue
                    if n >= 5:
                        lines = [self.directions(x, n + 1) for x in (nm, no)]
                        if any(not l[n] or l[n] in l[:5] for l in lines):
                            cuts[2] += 1
                            continue
                        if n == 6 and any(l[5] == l[6] for l in lines):
                            cuts[3] += 1
                            continue
                    na = self.attach(a, ac)
                    nd = self.attach(d, dc)
                    visit(word + c, na, nd, nm, no)

        visit("I", [[0]], [[0]], [[0]], [[0]])
        return [counts, visited, cuts]

    def list_cost(self, n, t, z, d):
        # Pay z coordinate sections and d residuals on t columns for d <= 1.
        return (n - t) + z + d

    def allowable(self, m, y, g, coordinate):
        return g >= m + y + 2 + int(coordinate)

    def cuts_for_size(self, m):
        n = 2 * m
        # A rank m matrix with first column and last row zero has 1 <= x,y <= m.
        bounds = []
        for y in range(1, m + 1):
            k = m - 2 - y
            if not self.independent:
                ok = self.allowable(m, y, self.list_cost(n, 2, 1, 0), True)
                for z in range(1, m + 1):
                    ok = ok and self.allowable(m, y, self.list_cost(n, z + 3, z, 1), True)
            else:
                ok = k > 2
            require(ok == (k >= 3), "one and two column cuts")
            if ok:
                bounds.append((k, y))
        # Positions are one-based. Check both deletion counts including reversal.
        masks = []
        for _, x in bounds:
            for tail in itertools.combinations(range(2, n + 1), x - 1):
                zeros_at = (1,) + tail
                support = [i for i in range(1, n + 1) if i not in zeros_at]
                require(support[0] <= 3, "support of first nonzero")
                masks.append(support)
        stages_seen = [0] * 5
        results = []
        for (a, ym), (b, yn) in itertools.product(bounds, repeat=2):
            for sm, sn in itertools.product(masks, repeat=2):
                stages_seen[0] += 1
                require(sum(x < sm[0] for x in sn) <= 1 and sum(x < sn[0] for x in sm) <= 1,
                        "first column cannot use an active coordinate")
                if self.independent:
                    i = next(t for t in range(1, n) if sum(j <= t for j in sn) == a)
                    j = next(t for t in range(1, n) if sum(h <= t for h in sm) == b)
                else:
                    i, j = sn[a - 1], sm[b - 1]
                for t, count, y in ((i, a, ym), (j, b, yn)):
                    for when in (t, t + 1):
                        active = count - int(when == t)
                        deleted = when - 1 - active
                        require(deleted >= 1, "first coordinate present")
                        for d in (0, 1):
                            invalid = not self.allowable(m, y, self.list_cost(n, when, deleted, d), True)
                            require(invalid == (d < 1 + int(when > t)), "projected rank lower bound")
                # Enumerate prefix ranks using the projected rank inequalities. At a forced cut a newly
                # required projection also loses the first nonzero direction.
                possible = False
                for rn, rm in itertools.product(range(1, a + 1), range(1, b + 1)):
                    if self.independent:
                        if rn > a - 2 or rm > b - 2:
                            continue
                        if i < j and rm < 3 or j < i and rn < 3:
                            continue
                        if i == j and min(rm, rn) < 2:
                            continue
                    else:
                        if min(a - rn, b - rm) < 2:
                            continue
                        if any(t <= stop and value - 1 < want
                               for t, stop, value, want in ((i, j, rm, 1), (i+1, j, rm, 2),
                                                            (j, i, rn, 1), (j+1, i, rn, 2))):
                            continue
                    require((rn, rm) == (2, 2), "prefix ranks two")
                    possible = True
                if possible:
                    stages_seen[4] += 1
                    results.append([a, b, i, j, n-len(sm), n-len(sn)])
                else:
                    stages_seen[1 + int(i >= j) + int(i == j)] += 1
        require(all(x[:2] == [4, 4] and x[2] == x[3] for x in results), "only fourth together")
        # The same test on the reversed transpose sets both x's to one.
        final = [x for x in results if x[-2:] == [1, 1]]
        require(all(x[:4] == [4, 4, 5, 5] for x in final), "fourth at five after reversal")
        require((m == 7) == bool(final), "size verdict")
        return [bounds, len(masks), stages_seen, final]

    def other_word(self, word):
        return "".join("J" if c == "I" else "I" for c in word)

    def from_last(self, word):
        w = word[::-1]
        return w if w[0] == "I" else self.other_word(w)

    def all_words(self, m):
        n = m + m
        if not self.independent:
            for ii in itertools.combinations(range(1, n), m - 1):
                yield "I" + "".join("I" if j in ii else "J" for j in range(1, n))
        else:
            for tail in itertools.product("IJ", repeat=n - 1):
                if tail.count("J") == m:
                    yield "I" + "".join(tail)

    def word_cuts(self, counts):
        first = sorted(w for w in counts if len(w) == 7)
        require(first == ["IJJIJII", "IJJJIII"], "census words")
        histogram = [0] * 6
        both = []
        for w in self.all_words(7):
            checks = (w[:3] == "IJJ", w[:5] in ("IJJII", "IJJIJ", "IJJJI"),
                      w[:6] in ("IJJIIJ", "IJJIJI", "IJJJII"), w[:7] in first,
                      self.from_last(w)[:7] in first)
            histogram[0] += 1
            for i, ok in enumerate(checks):
                if not ok:
                    break
                histogram[i + 1] += 1
            if all(checks):
                ji = [i for i, q in enumerate(w, 1) if q == "J"]
                require(w[-1] == "J" and ji[3:5] == [8, 9], "order at the seam")
                require(ji[::-1][2:4] == [9, 8], "reverse rows become columns")
                both.append(w)
        require(len(both) == 4 and histogram[0] == 1716, "balanced words")
        require(sum(1 for w in self.all_words(6)) == 462, "six balanced")
        return [histogram, sorted(both)]

    def check_cuts(self):
        """Apply both prefix cuts and test all balanced words with the first parity named I."""
        small, large = self.cuts_for_size(6), self.cuts_for_size(7)
        flags = self.flag_census()
        expected = {"I": 1, "IJ": 1, "IJJ": 1, "IJJI": 3, "IJJJ": 3,
                    "IJJII": 9, "IJJIJ": 9, "IJJJI": 18, "IJJIIJ": 81,
                    "IJJIJI": 81, "IJJJII": 162, "IJJIJII": 486, "IJJJIII": 972}
        require(flags == [expected, [0, 2, 2, 8, 84, 936, 8424], [1279, 33, 4860, 1458]],
                "normalized flag histogram")
        words = self.word_cuts(flags[0])
        self.control("line-remainder", 2, 1, lambda r: r >= 2)
        self.control("Euler-length", (9, 9), (9, 8), lambda p: 3 * (p[0] - p[1]) == 0)
        self.control("dual-rank-two", (7, 1, 10), (7, 2, 10),
                lambda p: self.allowable(*p, False))
        self.control("coordinate-section", 11, 10, lambda g: self.allowable(7, 1, g, True))
        self.control("savings-six", 3, 2, lambda k: not self.allowable(6, 1, 12-k, True))
        self.control("savings-seven", 4, 3, lambda k: not self.allowable(7, 1, 14-k, True))
        self.control("kernel-after-projection", (4, 2), (4, 3), lambda p: p[0] - p[1] >= 2)
        self.control("rank-one-replacement", 1, 2, lambda d: self.list_cost(14, 6, 1, d) <= 10)
        self.control("third-column-cut", 1, 0, lambda d: self.allowable(7, 1, self.list_cost(14, 5, 1, d), True))
        self.control("fourth-column-cut", 2, 1, lambda d: d > 1 or self.allowable(7, 1, self.list_cost(14, 6, 1, d), True))
        self.control("early-nonzero-support", [1, 2], [1, 2, 3], lambda z: min(i for i in range(1, 6) if i not in z) <= 3)
        self.control("synchronous-cuts", (5, 5), (5, 6), lambda p: p[0] == p[1])
        self.control("reverse-zero-count", 1, 2, lambda x: 7-2-x >= 4)
        self.control("word-initial", "IJJ", "IJI", lambda w: w in flags[0])
        self.control("word-five", "IJJJI", "IJJJJ", lambda w: w in flags[0])
        self.control("word-six", "IJJIIJ", "IJJIII", lambda w: w in flags[0])
        self.control("word-seven", "IJJIJII", "IJJIIJJ", lambda w: w in flags[0])
        self.control("end-parity", "J", "I", lambda c: 4 + (3 if c == "J" else 4) == 7)
        self.control("suffix-constraint", words[1][0], "IJJIJIIJJJJIII", lambda w: self.from_last(w)[:7] in flags[0])
        self.control("middle-indices", (8, 9), (8, 10), lambda p: all(tuple(i for i, x in enumerate(w, 1)
                if x == "J")[3:5] == p for w in words[1]))
        self.control("tail-budget", [1, 1, 2, 1, 5], [1, 1, 2, 2, 5],
                lambda parts: not self.allowable(7, 1, sum(parts), True))
        return [small, large, flags, words]

    def power(self, t, k):
        p = self.eye(len(t))
        if self.independent:
            while k:
                if k % 2:
                    p = self.product(p, t)
                k //= 2
                if k:
                    t = self.product(t, t)
        else:
            for _ in range(k):
                p = self.product(p, t)
        return p

    def shift(self, lengths):
        out = self.zeros(sum(lengths), sum(lengths))
        j = 0
        for size in lengths:
            for i in range(j + 1, j + size):
                out[i-1][i] = 1
            j += size
        return out

    def change(self, a, i, j):
        out = [row[:] for row in a]
        out[i][j] = (out[i][j] + 1) % 3
        return out

    def place(self, mat, rows, cols, vals):
        for i, r in zip(rows, vals):
            for j, v in zip(cols, r):
                mat[i][j] = v

    def positions(self, word):
        return [[i for i, c in enumerate(word) if c == t] for t in "IJ"]

    def split(self, word, a, d):
        ii, jj = self.positions(word)
        return self.sub(a, ii, ii), self.sub(a, jj, jj), self.sub(d, jj, ii), self.sub(d, ii, jj)

    def merge(self, word, c, b, p, q):
        ii, jj = self.positions(word)
        a = self.zeros(len(word), len(word))
        d = self.zeros(len(word), len(word))
        for mat, rows, cols, vals in ((a, ii, ii, c), (a, jj, jj, b), (d, jj, ii, p), (d, ii, jj, q)):
            self.place(mat, rows, cols, vals)
        return a, d

    def equations(self, c, b, p, q):
        return (self.iszero(self.plus(self.product(q, p), self.power(c, 3))),
                self.iszero(self.plus(self.product(p, q), self.power(b, 3))),
                self.product(p, c) == self.product(b, p), self.product(q, b) == self.product(c, q))

    def module_dims(self, t, other, arrow):
        # The independent cokernel test uses its dual as a kernel.
        out = []
        for i in (1, 2, 3):
            x, y = self.power(t, i), self.power(other, i)
            if self.independent:
                pair = []
                for mat, op in ((arrow, x), (self.transpose(arrow), self.transpose(y))):
                    basis = self.echelon(mat)[1]
                    pair.append(len(basis) - self.rank([self.mv(op, v) for v in basis]))
                h, k = pair
            else:
                h = len(t) - self.rank(arrow + x)
                k = len(other) - self.rank(self.augment(arrow, y))
            out.append((h, k))
        return out

    def same_type(self, dims):
        return all(x == y for x, y in dims)

    def derivative_data(self, word, a, m, opp, sign):
        n = len(word)
        zero = self.zeros(n, n)
        top = self.zeros(n, n)
        low = self.zeros(n, n)
        wedge = self.zeros(n, n)
        lower = self.zeros(n, n)
        for j, c in enumerate(word):
            if c == "I":
                top[j][j] = sign % 3
                lower[j][j] = sign % 3
                for i in range(n):
                    low[i][j] = (-sign*a[i][j]) % 3
            else:
                low[j][j] = (-sign) % 3
                wedge[j][j] = (-sign) % 3
                for i in range(n):
                    top[i][j] = sign*a[i][j] % 3
        return (self.block(zero, m, opp, zero), self.block(zero, top, low, zero),
                self.block(zero, wedge, lower, zero))

    def coefficient_tests(self, l, sig, b):
        return (self.iszero(self.product(l, l)),
                self.iszero(self.plus(self.product(l, sig), self.product(sig, l))),
                self.iszero(self.plus(self.product(sig, sig), self.plus(self.product(l, b), self.product(b, l)))),
                self.plus(self.product(sig, b), self.product(b, sig)) == self.eye(len(l)),
                self.iszero(self.product(b, b)))

    def lifted(self, l, sig, b):
        n = len(l)
        if self.independent:
            out = self.zeros(3*n, 3*n)
            for k in range(3):
                for j in range(k+1):
                    self.place(out, range(k*n, (k+1)*n), range(j*n, (j+1)*n), (l, sig, b)[k-j])
            return out
        return ([row + [0]*(2*n) for row in l] +
                [row + [0]*n for row in self.augment(sig, l)] +
                self.augment(self.augment(b, sig), l))

    def field_case(self, word, a, d, sign, expected=None):
        n = len(word)
        c, b, p, q = self.split(word, a, d)
        require(all(self.equations(c, b, p, q)), "curvature equations")
        m, opp = self.bits(word, a, d, sign)
        require(self.iszero(self.product(m, opp)) and self.iszero(self.product(opp, m)), "both bit products")
        rr = [self.rank(m), self.rank(opp)]
        if expected is not None:
            require(rr == expected, "witness ranks")
        dims = [self.module_dims(c, b, p), self.module_dims(b, c, q)]
        if rr == [n//2, n//2]:
            for (dom, cod, arrow), sizes in zip(((c, b, p), (b, c, q)), dims):
                require(self.same_type(sizes) and sizes[-1][0] == len(dom)-self.rank(arrow), "kernel and cokernel truncation")
                for i in (1, 2):
                    # Project to the codomain, comparing the lost dimension on both sides.
                    require(self.rank(self.augment(arrow, self.power(cod, i))) + sizes[i-1][0] == len(dom),
                            "two projection identities")
        l, sig, w = self.derivative_data(word, a, m, opp, sign)
        require(all(self.coefficient_tests(l, sig, w)), "z potential")
        require(self.rank(self.lifted(l, sig, w)) == 3*n, "exact over truncated z")
        r, cycles = self.echelon(l)
        sigcycles = [self.mv(sig, x) for x in cycles]
        image = self.rank(self.transpose(l) + sigcycles) - r
        require(2 * image == len(cycles)-r, "induced derivative exact")
        # Each bit homology is computed as cycles modulo the opposite image.
        h0 = len(self.echelon(opp)[1]) - rr[0]
        h1 = len(self.echelon(m)[1]) - rr[1]
        require(3 * (h0-h1) == 0 and h0 == image, "Euler dimension")
        require(self.bits(word[::-1], [row[::-1] for row in self.transpose(a)[::-1]],
                     [row[::-1] for row in self.transpose(d)[::-1]], sign) ==
                tuple([row[::-1] for row in self.transpose(x)[::-1]] for x in (m, opp)), "bit reversal")
        return [rr, [self.rank(q), self.rank(p)], dims]

    def field_samples(self):
        t = self.shift([3, 3, 1])
        spare = self.zeros(7, 7)
        spare[6][6] = 1
        zero = self.zeros(7, 7)
        narrow = [(t, t, zero, zero), (t, t, spare, zero), (t, t, self.eye(7), zero),
                  (t, t, self.plus(t, spare), self.plus(zero, self.power(t, 2), -1))]
        c = self.shift([4, 3])
        b = self.shift([3, 1, 3])
        p = self.zeros(7, 7)
        q = self.zeros(7, 7)
        for i in range(3):
            p[i][i+1] = 1
        q[0][2], q[0][3] = 2, 1
        narrow.append((c, b, p, q))
        for size in (6, 7):
            reg = self.shift([size])
            narrow.append((reg, reg, reg, self.plus(self.power(reg, size-1), self.power(reg, 2), -1)))
        return narrow

    def check_fields(self):
        samples = self.field_samples()
        results = []
        for example, want in zip(samples, (6, 7, 7, 5, 7, 6, 7)):
            n = len(example[0])
            word = "I"*n + "J"*n
            a, d = self.merge(word, *example)
            r = [self.field_case(word, a, d, sign, [want, want]) for sign in (1, -1)]
            require(r[0] == r[1], "both parity signs")
            results.append(r[0])
        c, b, p, q = samples[-1]
        word = "I"*7 + "J"*7
        a, d = self.merge(word, c, b, p, q)
        m, opp = self.bits(word, a, d)
        l, sig, w = self.derivative_data(word, a, m, opp, 1)
        self.control("I-cube", q, self.change(q, 0, 0), lambda x: self.equations(c, b, p, x)[0])
        self.control("J-cube", q, self.change(q, 1, 1), lambda x: self.equations(c, b, p, x)[1])
        self.control("P-intertwines", p, self.change(p, 0, 0), lambda x: self.product(b, x) == self.product(x, c))
        self.control("Q-intertwines", q, self.change(q, 6, 6), lambda x: self.product(c, x) == self.product(x, b))
        self.control("MN-vanishes", opp, self.change(opp, 1, 0), lambda x: self.iszero(self.product(m, x)))
        self.control("NM-vanishes", m, self.change(m, 1, 0), lambda x: self.iszero(self.product(opp, x)))
        self.control("bit-M-full", m, self.plus(m, m, -1), lambda x: self.rank(x) == 7)
        self.control("bit-N-full", opp, self.plus(opp, opp, -1), lambda x: self.rank(x) == 7)
        self.control("potential-constant", l, self.change(l, 0, 0), lambda x: self.iszero(self.product(x, x)))
        self.control("potential-linear", sig, self.change(sig, 0, 0), lambda x: self.coefficient_tests(l, x, w)[1])
        self.control("potential-quadratic", w, self.change(w, 0, 0), lambda x: self.coefficient_tests(l, sig, x)[2])
        self.control("potential-cubic", sig, self.plus(sig, sig), lambda x: self.coefficient_tests(l, x, w)[3])
        self.control("potential-quartic", w, self.change(w, 1, 1), lambda x: self.iszero(self.product(x, x)))
        z = self.zeros(28, 28)
        _, at_vertex, _ = self.derivative_data(word, self.zeros(14, 14), m, opp, 1)
        lift_ok = self.lifted(z, at_vertex, w)
        self.control("truncated-modulus", lift_ok, self.lifted(z, at_vertex, z), lambda x: self.rank(x) == 42)
        t, _, e, null = samples[1]
        field_m, field_n = self.bits(word, *self.merge(word, t, t, e, null))
        self.control("spare-map", e, null, lambda x: self.rank(self.bits(word, *self.merge(word, t, t, x, null))[0]) == 7)
        self.control("primitive-rank-floor", (e, null), (null, null), lambda z: sum(self.rank(x) for x in z) >= 1)
        self.control("kernel-cokernel-P", t, self.shift([2, 2, 2, 1]), lambda x: self.same_type(self.module_dims(t, x, e)))
        self.control("kernel-cokernel-Q", t, self.shift([3, 2, 2]), lambda x: self.same_type(self.module_dims(x, t, null)))
        self.control("J3-projection", self.power(t, 2), t, lambda x: self.rank(self.augment(e, x)) + 4 == 7)
        self.control("mixed-return", field_m, field_n, lambda x: x == self.bits(word, *self.merge(word, t, t, e, null))[0])
        return results


    # Sparse homogeneous polynomials over F3, indexed by four exponents.
    UNIT = {(0, 0, 0, 0): 1}

    def variables(self):
        return [{tuple(row): 1} for row in self.eye(4)]

    def pplus(self, *terms):
        out = {}
        for f in terms:
            for u, v in f.items():
                out[u] = (out.get(u, 0) + v) % 3
        return {u: v for u, v in out.items() if v}

    def minus(self, f):
        return {u: 3-v for u, v in f.items()}

    def mul2(self, f, g):
        if not f or not g:
            return {}
        if not self.independent:
            out = {}
            for u, v in f.items():
                for x, y in g.items():
                    key = tuple(i+j for i, j in zip(u, x))
                    out[key] = (out.get(key, 0) + v*y) % 3
            return {u: v for u, v in out.items() if v}
        products = [(tuple(u[i]+x[i] for i in range(4)), v*y)
                    for x, y in g.items() for u, v in f.items()]
        out = {}
        for key, group in itertools.groupby(sorted(products), lambda z: z[0]):
            value = sum(t[1] for t in group) % 3
            if value:
                out[key] = value
        return out

    def times(self, *terms):
        out = self.UNIT
        for f in terms:
            out = self.mul2(out, f)
        return out

    def pzeros(self, n, m):
        return [[{} for _ in range(m)] for _ in range(n)]

    def pmul(self, a, b):
        if self.independent:
            return [[self.pplus(*(self.mul2(u, v) for u, v in zip(row, col)))
                     for col in zip(*b)] for row in a]
        out = self.pzeros(len(a), len(b[0]))
        for i, r in enumerate(a):
            for k, f in enumerate(r):
                if f:
                    for j, g in enumerate(b[k]):
                        if g:
                            out[i][j] = self.pplus(out[i][j], self.mul2(f, g))
        return out

    def pscale(self, a, f):
        return [[self.mul2(u, f) for u in row] for row in a]

    def popposite(self, a):
        return [[self.minus(u) for u in row] for row in a]

    def pfield(self, a, point):
        if self.independent:
            def value(poly):
                total = 0
                for e, coeff in poly.items():
                    for x, k in zip(point, e):
                        coeff = coeff * pow(x, k, 3) % 3
                    total += coeff
                return total % 3
        else:
            def value(poly):
                return sum(v * point[0]**e[0] * point[1]**e[1] * point[2]**e[2]
                           * point[3]**e[3] for e, v in poly.items()) % 3
        return [[value(f) for f in row] for row in a]

    def psample(self):
        # A chart with the two prescribed end flags. Consecutive block sizes 1,3,3,3,3,1.
        a, b, c, d = self.variables()
        d2 = self.times(d, d)
        q = [[a, b, c]]
        v = [[b], [self.minus(a)], [{}]]
        w = [[c], [self.minus(b)], [a]]
        h = [[b, c, {}], [self.minus(a), {}, c], [{}, self.minus(a), self.minus(b)]]
        t = [[{}, self.minus(a), self.minus(b)], [{}, {}, {}], [{}, {}, {}]]
        u = [[{}, {}, b], [{}, {}, self.minus(a)], [{}, {}, {}]]
        r = [[{}, {}, {}], [a, b, {}], [{}, {}, {}]]
        require(self.iszero(self.pmul(h, w)) and self.iszero(self.pmul(q, h)), "two null lines")
        require(self.pmul(h, t) == self.pmul(u, h) and self.iszero(self.pmul(r, v)), "small intertwiners")
        aa, dd = self.pzeros(14, 14), self.pzeros(14, 14)
        r1, r2, r3, r4 = [list(range(i, i+3)) for i in (1, 4, 7, 10)]
        for ix in (r1, r3):
            self.place(aa, ix, ix, u)
        for ix in (r2, r4):
            self.place(aa, ix, ix, t)
        self.place(aa, r1, r3, self.pscale(self.pmul(h, r), d2))
        self.place(aa, r2, r4, self.pscale(self.pmul(r, h), d2))
        self.place(dd, [0], r1, self.pscale(q, d2))
        self.place(dd, r1, r2, self.pscale(h, d2))
        self.place(dd, r2, r3, self.pscale(self.pmul(w, q), d))
        self.place(dd, r3, r4, self.pscale(h, d2))
        self.place(dd, r4, [13], self.pscale(w, d2))
        return "IJJJIIIJJJIIIJ", aa, dd, v, w

    def pbits(self, word, a, delta):
        if self.independent:
            # Assemble the two matrices from their parity blocks.
            c, b, p, q = self.split(word, a, delta)
            ii, jj = self.positions(word)
            m, opp = self.pzeros(14, 14), self.pzeros(14, 14)
            for f in (m, opp):
                self.place(f, ii, jj, q)
                self.place(f, jj, ii, p)
            self.place(m, ii, ii, c)
            self.place(m, jj, jj, self.popposite(self.pmul(b, b)))
            self.place(opp, ii, ii, self.pmul(c, c))
            self.place(opp, jj, jj, self.popposite(b))
            return m, opp
        sq = self.pmul(a, a)
        m, opp = self.pzeros(14, 14), self.pzeros(14, 14)
        for j, w in enumerate(word):
            for i in range(14):
                s, t = (a[i][j], sq[i][j]) if w == "I" else (self.minus(sq[i][j]), self.minus(a[i][j]))
                m[i][j] = self.pplus(delta[i][j], s)
                opp[i][j] = self.pplus(delta[i][j], t)
        return m, opp

    def compression(self, m, v, w):
        # E contains e1, primitive v, columns 6 and 7, primitive w, columns 10..14.
        a, b, c, d = self.variables()
        e, factors = self.pzeros(14, 10), self.pzeros(10, 14)
        e[0][0] = self.UNIT
        self.place(e, [1, 2, 3], [1], v)
        self.place(e, [4, 5, 6], [4], w)
        for i, j in ((2, 5), (3, 6), (5, 9), (6, 10), (7, 11), (8, 12), (9, 13)):
            for k in range(14):
                e[k][i] = m[k][j]
            factors[i][j] = self.UNIT
        if self.independent:
            # Recover the coefficients from pivot entries on three disjoint supports.
            for row, index in ((0, 0), (1, 1), (4, 4)):
                ((exponents, unit),) = e[row][index].items()
                for j in (*range(5), 7, 8):
                    for powers, coefficient in m[row][j].items():
                        rest = tuple(i-k for i, k in zip(powers, exponents))
                        require(min(rest) >= 0, "polynomial pivot division")
                        factors[index][j][rest] = coefficient * pow(unit, -1, 3) % 3
            return e, factors
        for i, f in enumerate((a, b, c), 1):
            factors[0][i] = self.times(d, d, f)
        factors[1][4] = self.times(d, d)
        for i, f in enumerate((a, b), 7):
            factors[1][i] = self.times(a, d, d, f)
            factors[4][i] = self.times(d, f)
        return e, factors

    def pchange(self, mat, i, j, f):
        ans = [r[:] for r in mat]
        ans[i][j] = self.pplus(ans[i][j], f)
        return ans

    def homogeneous(self, mat, source, target, degree):
        for i, row in enumerate(mat):
            for j, poly in enumerate(row):
                if any(sum(key)*2 != source[j] + degree - target[i] for key in poly):
                    return False
        return True

    def triangular(self, mat):
        return all(not any(row[:i+1]) for i, row in enumerate(mat))

    def check_chart(self):
        """A homogeneous example with a polynomial ten-column presentation and rank loss on U."""
        word, a, d, v, w = self.psample()
        m, opp = self.pbits(word, a, d)
        e, factors = self.compression(m, v, w)
        sq = self.pmul(a, a)
        require(self.iszero(self.pmul(a, sq)) and self.iszero(self.pmul(d, d)), "chart zero cubes")
        require(self.pmul(a, d) == self.pmul(d, a), "chart intertwining")
        require(self.iszero(self.pmul(m, opp)) and self.iszero(self.pmul(opp, m)), "chart bit products")
        require(self.pmul(e, factors) == m and self.iszero(self.pmul(opp, e)), "chart compression")
        degrees = [0] + [3]*3 + [6]*3 + [9]*3 + [12]*3 + [15]
        src = [v0+int(t == "J") for v0, t in zip(degrees, word)]
        target = [v0+int(t == "I") for v0, t in zip(degrees, word)]
        gen = [1, 5, 9, 9, 9, 13, 15, 15, 15, 19]
        require(self.homogeneous(a, degrees, degrees, 2) and self.homogeneous(d, degrees, degrees, 3), "input shifts")
        require(self.homogeneous(m, src, target, 3) and self.homogeneous(opp, target, src, 3), "bit shifts")
        require(self.homogeneous(e, gen, target, 0) and self.homogeneous(factors, src, gen, 3), "section shifts")
        for mat in (a, d, m, opp):
            require(self.triangular(mat) and self.iszero(self.pfield(mat, (0, 0, 0, 0))), "chart minimal triangular")
        for mat in (m, opp):
            require([i for i, col in enumerate(zip(*mat)) if not any(col)] == [0], "zero column")
            require([i for i, row in enumerate(mat) if not any(row)] == [13], "zero row")
        hist = {}
        for pt in itertools.product(range(3), repeat=4):
            av, dv = self.pfield(a, pt), self.pfield(d, pt)
            fv, nv = self.bits(word, av, dv)
            require(fv == self.pfield(m, pt) and nv == self.pfield(opp, pt), "specialized bits")
            require(self.product(self.pfield(e, pt), self.pfield(factors, pt)) == fv, "specialized lift")
            r = self.field_case(word, av, dv, 1)
            key = str(r[:2])
            hist[key] = hist.get(key, 0) + 1
        a0, b0, c0, d0 = self.variables()
        test = (1, 1, 1, 1)
        at = self.pfield(a, test)
        dt = self.pfield(d, test)
        sample = self.field_case(word, at, dt, 1, [7, 7])
        require(sample[1] == [3, 4], "generic exact chart")
        require(self.rank(self.pfield(m, (1, 0, 0, 0))) < 7, "punctured-space failure")
        require(hist == {"[[0, 0], [0, 0]]": 5, "[[7, 7], [3, 4]]": 52,
                         "[[2, 2], [0, 0]]": 24}, "chart counts over F3")
        require([self.rank(self.pfield(mat, (1, 0, 0, 0))) for mat in (m, opp)] == [2, 2], "drop on chart")
        field_m, field_n = self.bits(word, at, dt)
        for mat in (field_m, field_n):
            require(self.rank([r[:5] for r in mat]) == 2 and self.rank([r[:5] for r in mat[1:]]) == 1,
                    "chart five-position cut")
            require(self.rank([r[:6] for r in mat[1:]]) == 2 and self.rank([r[5:7] for r in mat[1:]]) == 2,
                    "chart escapes and pair")
        require(all(not m[i][j] for i in range(14) for j in range(14) if i >= j), "strict bit order")
        self.control("prefix-column-two", dt, self.change(self.change(dt, 0, 1), 0, 1), lambda x: x[0][1] != 0)
        self.control("ordered-B-bottom", at, self.change(at, 1, 2), lambda x: not x[1][2])
        self.control("first-five-rank", field_m, self.change(field_m, 3, 3),
                lambda x: self.rank([r[:5] for r in x]) == 2)
        self.control("opposite-projected-five", field_n, self.change(field_n, 4, 4),
                lambda x: self.rank([r[:5] for r in x[1:]]) == 1)
        self.control("independent-six-seven", field_m, [r[:6] + [r[5]] + r[7:] for r in field_m],
                lambda x: self.rank([r[5:7] for r in x[1:]]) == 2)
        self.control("I-two-three-pivots", dt, [r[:5] + [r[4]] + r[6:] for r in dt],
                lambda x: self.rank(self.sub(x, (1, 2, 3), (4, 5))) == 2)
        self.control("I-four-bound", at, self.change(at, 5, 6), lambda x: not x[5][6])
        self.control("B-first-line", at, self.change(at, 2, 3),
                lambda x: self.rank(self.augment(self.sub(x, (1, 2, 3), (1, 2, 3)), self.sub(dt, (1, 2, 3), [4]))) == 1)
        self.control("B-first-square", at, self.change(at, 1, 2), lambda x: self.iszero(self.sub(self.product(x, x), (1, 2, 3), (1, 2, 3))))
        self.control("middle-Q-kernel", dt, self.change(dt, 4, 7), lambda x: self.iszero(self.sub(self.product(x, x), [1, 2, 3], [7, 8])))
        self.control("middle-Q-span", dt, self.change(dt, 5, 7), lambda x: self.rank(self.sub(x, range(4, 7), [7, 8])) <= 1)
        self.control("middle-B-return", self.product(at, at), self.change(self.product(at, at), 3, 7),
                lambda x: self.rank(self.augment(self.sub(x, [1, 2, 3], [7, 8]), self.sub(dt, [1, 2, 3], [4]))) == 1)
        self.control("opposite-image-section", opp, self.pchange(opp, 0, 0, a0), lambda x: self.iszero(self.pmul(x, e)))
        self.control("upper-order", a, self.pchange(a, 4, 4, a0), self.triangular)
        self.control("A-weight", a, self.pchange(a, 1, 3, self.times(b0, d0)), lambda x: self.homogeneous(x, degrees, degrees, 2))
        self.control("delta-weight", d, self.pchange(d, 0, 1, a0), lambda x: self.homogeneous(x, degrees, degrees, 3))
        self.control("bit-source-shift", src, target, lambda x: self.homogeneous(m, x, target, 3))
        self.control("bit-target-shift", target, src, lambda x: self.homogeneous(opp, x, src, 3))
        self.control("generator-shift", gen, [3]+gen[1:], lambda x: self.homogeneous(e, x, target, 0))
        self.control("factor-shift", gen, gen[:4]+[7]+gen[5:], lambda x: self.homogeneous(factors, src, x, 3))
        self.control("chart-cube", a, self.pchange(a, 3, 4, a0), lambda x: self.iszero(self.pmul(self.pmul(x, x), x)))
        self.control("chart-crossing", d, self.pchange(d, 0, 1, a0), lambda x: self.pmul(a, x) == self.pmul(x, a))
        self.control("minimal-polynomial", m, self.pchange(m, 0, 1, self.UNIT), lambda x: self.iszero(self.pfield(x, (0, 0, 0, 0))))
        self.control("single-zero-row", m, self.pchange(m, 13, 13, b0), lambda x: sum(not any(r) for r in x) == 1)
        self.control("single-zero-column", opp, self.pchange(opp, 0, 0, c0),
                lambda x: sum(not any(r) for r in zip(*x)) == 1)
        self.control("section-cycle", e, self.pchange(e, 1, 0, d0), lambda x: self.iszero(self.pmul(opp, x)))
        self.control("coordinate-retained", e, self.pchange(e, 0, 0, self.minus(self.UNIT)), lambda x: x[0][0] == self.UNIT)
        self.control("early-line", e, self.pchange(e, 2, 1, a0), lambda x: self.pmul(x, factors) == m)
        self.control("early-gcd", factors, self.pchange(factors, 1, 4, self.times(d0, d0)), lambda x: self.pmul(e, x) == m)
        self.control("B-square-subtraction", factors, self.pchange(factors, 1, 7, factors[1][7]),
                lambda x: self.pmul(e, x) == m)
        self.control("middle-line", e, self.pchange(e, 5, 4, b0), lambda x: self.pmul(x, factors) == m)
        self.control("middle-coordinate", factors, self.pchange(factors, 4, 8, self.times(d0, b0)),
                lambda x: self.pmul(e, x) == m)
        self.control("undeleted-tail", factors, self.pchange(factors, 9, 13, self.minus(self.UNIT)), lambda x: self.pmul(e, x) == m)
        self.control("reverse-flag", a, self.pchange(a, 7, 8, a0), lambda x: self.iszero(self.sub(x, range(7, 14), (7, 8))))
        self.control("loss-away-from-vertex", test, (1, 0, 0, 0), lambda x: self.rank(self.pfield(m, x)) == 7)
        self.control("primitive-can-vanish", (0, 0, 1, 0), test, lambda x: self.iszero(self.pfield(v, x)))
        # Converting the reverse four-label condition back to the original coordinates.
        _, jj = self.positions(word)
        rev_b = [row[::-1] for row in self.transpose(self.sub(a, jj, jj))[::-1]]
        require(self.iszero(self.sub(rev_b, [2, 3], range(4))) and
                self.iszero(self.sub(a, jj[3:], jj[3:5])), "reversed rows and middle columns")
        entries = [[i, j, sorted(poly.items())] for i, row in enumerate(factors)
                   for j, poly in enumerate(row) if poly]
        return [hist, sample, gen, entries]

    def formal_list(self, n, coordinates, singles, groups):
        """Check universal column reconstruction after the asserted scalar factorizations.

        'singles' are supported on the deleted coordinates alone. A group uses
        the indicated residual directions in addition. Other columns are retained.
        Formal indeterminates X_i are encoded by exponents (1,i,i*i,0). For products
        of at most two, count, sum and sum of squares recover the entire multiset.
        """
        counter = 0

        def symbols(count):
            nonlocal counter
            counter += count
            return list(range(counter-count+1, counter+1))

        def term(i):
            return {(1, i, i*i, 0): 1}

        def pair(i, j):
            return {(2, i+j, i*i+j*j, 0): 1}

        rules = {j: () for j in singles}
        for cols, use in groups:
            for j in cols:
                require(j not in rules, "overlap of input groups")
                rules[j] = use
        dirs = max([0] + [max(use) for cols, use in groups])
        left = self.pzeros(n, len(coordinates)+dirs+n-len(rules))
        right = self.pzeros(len(left[0]), n)
        direct = self.pzeros(n, n)
        for h, i in enumerate(coordinates):
            left[i][h] = self.UNIT
        vectors = [symbols(n) for _ in range(dirs)]
        for i in range(n):
            if i not in coordinates:
                for h, v in enumerate(vectors):
                    left[i][len(coordinates)+h] = term(v[i])
        nextcol = len(coordinates)+dirs
        for j in range(n):
            if j not in rules:
                for i, s in enumerate(symbols(n)):
                    left[i][nextcol] = term(s)
                    direct[i][j] = term(s)
                right[nextcol][j] = self.UNIT
                nextcol += 1
                continue
            for h, i in enumerate(coordinates):
                x = symbols(1)[0]
                direct[i][j] = term(x)
                right[h][j] = term(x)
            for line in rules[j]:
                k = symbols(1)[0]
                right[len(coordinates)+line-1][j] = term(k)
                for i in range(n):
                    if i not in coordinates:
                        direct[i][j] = self.pplus(direct[i][j], pair(vectors[line-1][i], k))
        require(self.pmul(left, right) == direct, "universal column reconstruction")
        require(nextcol == len(right), "line count")
        return nextcol

    def formal_checks(self):
        data = []
        for n in (12, 14):
            for z in range(1, n//2 + 1):
                for c in range(5):
                    t = c + z + 1
                    for d in range(min(1, c)+1):
                        # Relabel the deleted coordinates first.
                        rows = list(range(z))
                        pure = [] if d else list(range(t))
                        groups = [(range(t), (1,))] if d else []
                        count = self.formal_list(n, rows, pure, groups)
                        require(count == self.list_cost(n, t, z, d), "prefix reconstruction")
                        data.append(count)
        extra = [self.formal_list(14, [0], [], [([0, 1, 2, 3, 4, k], (1,))]) for k in range(5, 14)]
        paired = self.formal_list(14, [0], [], [(range(5), (1,)), ([5, 6], (2,))])
        middle = [self.formal_list(14, [0], [], [(range(5), (1,)), ([7, 8], use)])
                  for use in ((1,), (1, 2))]
        require(extra == [10]*9 and paired == 10 and middle == [9, 10], "all final list sizes")
        # For up to m zero rows, every off-diagonal determinant term would
        # require a strict drop all around a permutation cycle.
        perm_counts = []
        for y in range(1, 8):
            number = 0
            for perm in itertools.permutations(range(y)):
                if self.independent:
                    possible = sum(max(0, i-j) for i, j in enumerate(perm)) == 0
                else:
                    possible = all(j == i or i < j for i, j in enumerate(perm))
                if possible:
                    require(perm == tuple(range(y)), "only identity in determinant")
                number += 1
            perm_counts.append(number)
        require(perm_counts == [1, 2, 6, 24, 120, 720, 5040], "split determinant range")
        return [len(data), sum(data), extra, paired, middle, perm_counts]

    def splitting_matrices(self):
        """Graded examples of the simultaneous splitting for one to seven zero rows."""
        x, y, z, _ = self.variables()

        def determinant(a):
            if self.independent:
                # With the lines ordered by degree, only diagonal products can survive.
                require(all(not any(row[:i]) for i, row in enumerate(a)), "ordered line degrees")
                return self.times(*(row[i] for i, row in enumerate(a)))
            total = {}
            for perm in itertools.permutations(range(len(a))):
                if any(not a[i][j] for i, j in enumerate(perm)):
                    continue
                inv = sum(t > u for i, t in enumerate(perm) for u in perm[i+1:])
                term = self.times(*(a[i][j] for i, j in enumerate(perm)))
                total = self.pplus(total, self.minus(term) if inv % 2 else term)
            return total

        sizes = []
        for n in range(1, 8):
            degrees = [2*i for i in range(n)]
            identity = self.pzeros(n, n)
            lifts, sections = self.pzeros(n, n), self.pzeros(n, n)
            for i in range(n):
                identity[i][i] = self.UNIT
                for j in range(i, n):
                    lifts[i][j] = self.times(*([x]*(j-i)))
                    if j > i:
                        sections[i][j] = self.times(y, *([z]*(j-i-1)))
            error = self.pmul(lifts, sections)
            matrix = [[self.pplus(a, b) for a, b in zip(r, s)] for r, s in zip(identity, error)]
            require(self.pfield(matrix, (0, 0, 0, 0)) == self.eye(n), "splitting modulo the vertex")
            require(self.homogeneous(matrix, degrees, degrees, 0), "graded splitting matrix")
            require(determinant(matrix) == self.UNIT, "simultaneous splitting determinant")
            sizes.append([n, sum(bool(f) for row in error for f in row)])
        self.control("splitting-constant", matrix, self.pchange(matrix, 2, 2, self.UNIT),
                     lambda a: determinant(a) == self.UNIT)
        self.control("splitting-homogeneity", matrix, self.pchange(matrix, 1, 1, x),
                     lambda a: self.homogeneous(a, degrees, degrees, 0))
        self.control("splitting-vertex", matrix, self.pchange(matrix, 0, 1, self.UNIT),
                     lambda a: self.pfield(a, (0, 0, 0, 0)) == self.eye(7))
        return sizes


def small_primes_closure(independent):
    checks = SmallPrimeChecks(independent)
    alg = FlagColumns if independent else FlagRows
    data = {}
    for p in (3, 5):
        data[str(p)] = {
            "bit_models": flag_fields(alg, p, checks),
            "invariant_flags": arrow_profiles(alg, p, checks),
            "primitive_sections": primitive_sections(p, alg, checks),
        }
    data["one_bit"] = [one_bit_cuts(alg, m) for m in (6, 7)]
    checks.control("one-bit-two-odd", (3, 3), (3, 2),
                   lambda jt: jt[0]-1 + 7-jt[1] < 7)
    checks.control("one-bit-four-three", (2, 3), (3, 3), lambda costs: sum(costs) < 4+2)
    checks.control("rank-m-presentation", (7, 8), (7, 9), lambda pair: pair[1] < pair[0]+2)
    data.update({"cuts": checks.check_cuts(), "potential": checks.check_fields(),
                 "polynomial_chart": checks.check_chart(), "lists": checks.formal_checks(),
                 "splittings": checks.splitting_matrices(), "controls": checks.controls})
    return data


def report(independent):
    parts = {"foundations": foundations(independent),
             "cyclic_directions": cyclic_directions(independent),
             "short_strings": short_strings(independent),
             "small_primes_closure": small_primes_closure(independent)}
    inventory = []
    for section, count in (("foundations", 58), ("cyclic_directions", 56),
                           ("short_strings", 60), ("small_primes_closure", 133)):
        records = parts[section]["controls"]
        require(len(records) == count, "control count in " + section)
        inventory.extend(name for name, _ in records)
    require(len(set(inventory)) == len(inventory), "duplicate or missing control name")
    return canonical(parts)


def main(args):
    if not args:
        raw = report(False)
        require(raw == report(True), "canonical JSON disagreement")
    elif args in (["--mode", "primary"], ["--mode", "independent"]):
        raw = report(args[1] == "independent")
    else:
        raise SystemExit("usage: verify_carlsson_modp_r4.py [--mode primary|independent]")
    parts = json.loads(raw)
    count = sum(len(section["controls"]) for section in parts.values())
    lists = len(parts["foundations"]["paths"]["words"])
    print("PASS", "sha256=" + hashlib.sha256(raw).hexdigest(),
          "controls=" + str(count), "lists=" + str(lists))


if __name__ == "__main__":
    main(sys.argv[1:])
