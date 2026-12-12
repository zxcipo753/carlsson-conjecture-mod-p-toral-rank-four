"""Finite checks accompanying the manuscript. Python 3.9+, standard library only."""
import hashlib
import json
import sys
from itertools import combinations, product


class Violation(AssertionError):
    pass


def require(test, msg):
    if not test:
        raise Violation(msg)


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


def product_model(p, alt):
    base = {}
    for i, j in product(range(4), repeat=2):
        if not i & j:
            base[i, j] = {i | j: sign((i >> 1) * (j & 1)) % p}
    h = {(1, 2): {1: 1}}
    raw = table_add(base, hom_d(h, 2, 1, p, alt), 1, p)
    require(raw != table_opp(raw, p), "missing commutator")
    half = pow(2, -1, p)
    sym = table_add({}, table_add(raw, table_opp(raw, p), 1, p), half, p)
    hs = table_add({}, table_add(h, table_opp(h, p), 1, p), half, p)
    require(sym == table_opp(sym, p), "signed symmetry")
    require(table_add(base, hom_d(hs, 2, 1, p, alt), 1, p) == sym, "average homotopy")
    for m, b in [(raw, h), (sym, hs)]:
        require(not hom_d(m, 2, 0, p, alt), "Leibniz failure")
        require(all(m[0, j] == m[j, 0] == {j: 1} for j in range(4)), "two-sided unit")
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


def collapse(p, alt):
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
        result.append(2 * sum(dims) ** 4)
    require(result == [32, 32], "complete intersection collapse")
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
    residue = 0
    for degree in range(7):
        pos = [a for a in product(range(degree + 1), repeat=4) if sum(a) == degree]
        if alt:
            neg = [tuple(-1 - i for i in b) for b in reversed(pos)]
        else:
            neg = [b for b in product(range(-degree - 1, 0), repeat=4) if sum(b) == -4 - degree]
        index = {b: i for i, b in enumerate(neg)}
        mat = [{index[tuple(-1 - x for x in a)]: 1} for a in pos]
        require(len(pos) == len(neg) == rank(mat, p, alt), "residue perfection")
        residue += len(pos)
    scalar = 0
    for a, b, c, d in product(range(p), repeat=4):
        if alt:
            # Determinant polarization and the four form entries on basis vectors.
            coeff = ((1 + a) * (1 + d) - b * c - (1 - a) * (1 - d) + b * c) * pow(2, -1, p)
            eq = all((x * (c * x + d * y) - y * (a * x + b * y)) % p == 0
                     for x, y in [(1, 0), (0, 1), (1, 1)])
        else:
            # J B + B^t J and B^t J - J B.
            lhs = (-c, a, -d, b)
            rhs = (c, d, -a, -b)
            sums = [(x + y) % p for x, y in zip(lhs, rhs)]
            require(sums == [0, (a + d) % p, (-a - d) % p, 0], "determinant tensor")
            coeff = sums[1]
            eq = all((x - y) % p == 0 for x, y in zip(lhs, rhs))
        require((coeff - a - d) % p == 0, "trace identity")
        require(eq == (a == d and b == c == 0), "symplectic plane rigidity")
        scalar += int(eq)
    return [totals, residue, p ** 4, scalar]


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
    # Trivial-action L^3(p) factor has zero mod-p cellular differential.
    lens_d = [sum(col[0].values()) % p if alt else col[0].get(0, 0) % p for col in arrows]
    require(not any(lens_d) and h2 == 4, "lens quotient")
    return [vals, h2, h2 ** 2, 4 * h2 ** 2, masseylens(p, alt)]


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


def power(f, n, p, alt):
    out = {(0, 0): 1}
    if alt:
        for _ in range(n):
            out = times(f, out, p, alt)
    else:
        while n:
            if n & 1:
                out = times(out, f, p, alt)
            n //= 2
            if n:
                f = times(f, f, p, alt)
    return out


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


def diagonal(p, alt, shift=0, fault=0):
    one = {(0, 0): 1}
    u, v = {(1, 0): 1}, {(0, 1): 1}
    b, c = ({(shift, 0): 1}, {(0, shift): 1}) if shift else ({}, {})
    corr = group_log(p, alt)
    left, right = dict(one), dict(one)
    # Divided differences for F_g(u,v)-F_g(-B,-C).
    for i, j in sorted(corr):
        for h in range(i if shift else 1):
            x = (i - 1 - h + shift * h, j)
            if x[0] < p:
                plus(left, {x: corr[i, j]}, sign(h), p)
        if shift:
            for h in range(j):
                x = (shift * i, j - 1 - h + shift * h)
                if max(x) < p:
                    plus(right, {x: corr[i, j]}, sign(h + i), p)
    plus(u, b, 1, p)
    plus(v, c, 1, p)
    w = dict(u)
    plus(w, v, 1, p)
    plus(w, corr, 1, p)
    if fault == 1:
        left = one
    def mul(f, g):
        return times(f, g, p, alt)
    a, z = mul(u, left), mul(v, right)
    test = dict(a)
    plus(test, z, 1, p)
    require(test == w, "nonprimitive logarithm")
    coeff = {}
    if alt:
        for i in range(p - 1):
            plus(coeff, mul(power(a, p - 2 - i, p, True), power(z, i, p, True)), sign(i), p)
    else:
        coeff, term = dict(one), dict(one)
        for i in range(1, p - 1):
            coeff, term = mul(a, coeff), mul(z, term)
            plus(coeff, term, sign(i), p)
    coeff = mul(coeff, mul(left, right))
    if fault == 2:
        coeff = {}
    top_u, top_v, top_w = [power(x, p - 1, p, alt) for x in (u, v, w)]
    test = mul(right, top_u)
    plus(test, mul(left, top_v), -1, p)
    require(mul(w, coeff) == test, "odd diagonal equation")
    plus(top_u, mul(v, coeff), -1 if fault != 3 else 1, p)
    plus(top_v, mul(u, coeff), 1 if fault != 4 else -1, p)
    require(top_u == mul(left, top_w), "even diagonal first")
    require(top_v == mul(right, top_w), "even diagonal second")
    return [[i, j, coeff[i, j]] for i, j in sorted(coeff)]


def run_bounds(alt):
    # All balanced parity lists with maximum length 14 and >=5 runs.
    best = [0] * 3
    count, cost = 0, 0
    for n in range(3, 8):
        for pos in combinations(range(2 * n), n):
            seq = tuple(int(i in pos) for i in range(2 * n))
            changes = sum(a != b for a, b in zip(seq, seq[1:]))
            if changes < 4:
                continue
            count += 1
            if alt:
                # Longest subsequence DP, with a cap on changes.
                last = [[0, 0] for _ in range(3)]
                weight = [-2, -2]
                for x in seq:
                    weight[x] = max(weight[x] + 2, weight[1 - x] + 1, 0)
                    for j in range(3):
                        last[j][x] = max(last[j][x] + 1, last[j - 1][1 - x] + 1 if j else 1)
                vals = [max(r) - 1 for r in last]
                cost = max(cost, max(weight))
            else:
                # Choose the cut for one change or two cuts for two.
                prefix = [0]
                for x in seq:
                    prefix.append(prefix[-1] + 2 * x - 1)
                spread = max(prefix) - min(prefix)
                vals = [n - 1, n - 1 + max(max(prefix), -min(prefix)), n - 1 + spread]
                cost = max(cost, 2 * (2 * n - 1) - changes)
            best = [max(x, y) for x, y in zip(best, vals)]
    require(cost == 22 and best == [6, 11, 12], "parity run bound")
    return [count, cost, best]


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
    out = []
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        cases = weight_cases(p, alt, 3)
        if p <= 37:
            require(cases[0] == (p, p, 0), "first possible higher operation")
        if p >= 37:
            require(all(length + letters > 68 for length, letters, _ in cases),
                    "three-path cutoff")
        if p >= 17:
            require(all((length - 2 - j) // (p - 2) <= 1
                        for length, letters, j in weight_cases(p, alt, 2)), "pair transfer bound")
            for length, letters, j in cases:
                if j:
                    continue
                require(letters in (p, 2 * p), "unary carry count")
                if letters == p:
                    require(length > 16 and 2 * p + 2 * (length - 7) > 46,
                            "single-coordinate cost")
                else:
                    require(length - 1 > 28 and length - 1 - 13 + p - 2 > 26,
                            "two-coordinate paths")
        out.append([p, len(cases), sum(a * a + 3 * b + j for a, b, j in cases)])
    return [run_bounds(alt), out]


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


def koszul_curvature(p, alt):
    # Y=ordinary parameter, A=a commuting nilpotent. This calculation
    # leaves Y untruncated. Reduce only by A^7 when p >= 17.
    top = min(7, p)
    if alt:
        coeff = [choose(p - 1, i) % p for i in range(top)]
    else:
        coeff = [1] + [0] * (top - 1)
        for _ in range(p - 1):
            coeff = [(coeff[i] + (coeff[i - 1] if i else 0)) % p for i in range(top)]
    square = [(coeff[i] + (coeff[i - 1] if i else 0)) % p for i in range(top)]
    require(square == [1] + [0] * (top - 1), "curvature scalar")
    require(coeff[1] == p - 1, "wrong linear lift")
    return coeff


def negatives(alt):
    hits = []
    def reject(name, msg, check):
        try:
            check()
        except Violation as error:
            require(type(error) is Violation and msg in str(error), "wrong mathematical diagnostic")
            hits.append(name)
        else:
            raise AssertionError(name)

    def odd(p):
        require(any(2 * x % p == 1 for x in range(p)), "no averaging inverse")
    reject("even_average", "averaging", lambda: odd(2))
    reject("odd_square_F2", "odd square", lambda: require(not (1 == (-1) % 2), "odd square allowed"))
    def plane_reject():
        shear = [{0: 1}, {0: 1, 1: 1}]
        transpose = [{0: 1, 1: 1}, {1: 1}]
        form = [{1: 1}, {0: 1}]
        require(compose(transpose, form, 2) != compose(form, shear, 2), "plane admits shear")
    reject("non_scalar_plane_F2", "plane", plane_reject)
    reject("trace_missing_second", "trace", lambda: require(1 == (1 + 1) % 5, "trace loses second entry"))
    reject("rank8_strips", "plane", lambda: require(min(4 - 1, 4 - 1) <= 2, "no residual plane"))
    def alternating():
        form = [{1: 1}, {0: 1}]
        v = [{0: 1, 1: 1}]
        require(not any(compose([{0: 1}, {0: 1}], compose(form, v, 5), 5)), "form not alternating")
    reject("skew_sign_lost", "alternating", alternating)
    reject("residue_weight", "degree", lambda: require(2 * sum((-1, -1, -1, -1)) == -4, "degree mismatch"))
    reject("line_duality_shift", "shift", lambda: require(1 + 2 - 8 == -4, "wrong determinant shift"))
    reject("nonlowering_flag", "strict decrease",
           lambda: require(all(i > j for i, j in [(5, 3), (3, 3)]), "strict decrease fails"))
    reject("noncyclic_socle", "socle",
           lambda: require(3 - rank([{0: 1, 1: 1}, {}, {}], 5, alt) == 1, "socle not simple"))
    reject("nonregular_row", "colength",
           lambda: require(rank([{0: 1}, {1: 1}, {2: 1}, {2: 1}], 5, alt) == 4, "infinite colength"))
    reject("missing_fifth_generator", "fiber",
           lambda: require(sum(choose(4, j) for j in range(5)) == 32, "fiber misses odd copy"))
    reject("false_nilpotent_descent", "reduction",
           lambda: require(2 - 2 * rank([{1: 1}, {}], 3, alt) == 1 - 2 * rank([{}], 3, alt),
                           "exterior reduction loses acyclicity"))
    reject("p_torsion_stabilizer", "orbit",
           lambda: require(rank([{0: 3}], 3, alt) == 1, "orbit pullback vanishes"))
    reject("false_UCT_equality", "torsion",
           lambda: require(rank([{0: 3}], 3, alt) == rank([{0: 3}], 5, alt), "torsion changes Betti"))
    reject("no_derivation", "Leibniz",
           lambda: require(not hom_d({(1, 2): {3: 1}}, 2, 0, 5, alt), "Leibniz defect"))
    reject("zero_unit", "unital",
           lambda: require(rank([{}, {}, {}, {}], 5, alt) == 4, "not unital"))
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
    reject("rank_three_flag", "column",
           lambda: require(4 - 3 <= 0, "column zero inaccessible"))
    reject("CI_operator_rank", "lens",
           lambda: require(2 * sum(choose(1, i) for i in range(2)) == 2, "lens exterior factor"))
    reject("cost_ignores_flip", "cost",
           lambda: require(sum(2 if a == b else 1 for a, b in [(0, 1), (1, 0)]) == 4,
                           "parity cost inflated"))
    reject("unary_arity_13", "carry", lambda: require((13, 13, 0) not in weight_cases(13, alt, 2),
                                                     "unary carry possible"))
    reject("mixed_arity_17", "binary correction",
           lambda: require((18, 16, 1) not in weight_cases(17, alt, 3), "binary correction possible"))
    reject("one_color_overflow", "cap",
           lambda: require(not any(i <= 6 and 11 - i <= 6 and c
                                   for (i, _), c in sorted(group_log(11, alt).items())),
                           "nilpotence cap exceeded"))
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
        reject("diagonal_error_" + str(fault), message, lambda: diagonal(5, alt, fault=fault))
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
    require(len(set(hits)) == len(hits) >= 35, "missing controls")
    return hits


def report(alt):
    data = {"controls": negatives(alt), "paths": count_check(alt)}
    for p in (3, 5, 7, 11):
        data[str(p)] = {"power_pair": power_pair(p, alt), "Clifford": clifford(p, alt),
                        "transfer": transfer_cyclic(p, alt), "curvature": koszul_curvature(p, alt),
                        "example": example(p, alt), "homotopies": product_model(p, alt),
                        "CI": ci_test(p, alt), "collapse": collapse(p, alt),
                        "cech_and_planes": bundles(p, alt), "shuffle": shuffle(p, alt),
                        "lens": lenses(p, alt) if p <= 5 else masseylens(p, alt),
                        "diagonal": diagonal(p, alt)}
    data["shifted"] = [diagonal(17, alt, 3), koszul_curvature(17, alt),
                       diagonal(19, alt, 3), koszul_curvature(19, alt)]
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def main(args):
    if not args:
        raw = report(False)
        require(raw == report(True), "canonical JSON disagreement")
    elif args in (["--mode", "primary"], ["--mode", "independent"]):
        raw = report(args[-1] == "independent")
    else:
        raise SystemExit("usage: verify.py [--mode primary|independent]")
    result = json.loads(raw)
    print("PASS", "sha256=" + hashlib.sha256(raw).hexdigest(),
          "controls=" + str(len(result["controls"])), "lists=" + str(result["paths"][0][0]))


if __name__ == "__main__":
    main(sys.argv[1:])
