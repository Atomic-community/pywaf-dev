"""General fast provider for ch_{a,n} = h_a^{*n} at a-adic points, INTEGER scale a.

Parameterizes ch_n_dyadic_values.py from a=2 to general integer a, using the
verified structure (CH_ENERGY_CONSTANTS.md sec 5.1/5.2):
  * recursion  ch_{a,n}(x) = (a/2) int_{-N}^{N} beta_{n,2}(u - a x) ch(u) du,  N = n/(a-1),
    with beta_{n,2} the SAME degree-(n-1) B-spline (knots {-n+2j}, support [-n,n]);
  * moments via the Bernoulli closed form with 4^m-1 -> a^{2m}-1;
  * self-nodes tau = (n-2j)/(a-1), interior, the coupled-recurrence / energy-constant carriers.

CRITICAL: distinguish the literal `n` (= kernel beta support / knots, scale-INDEPENDENT)
from the ch support bound `N = n/(a-1)` (= integration limits, edges).  They coincide only
at a=2.  The refinement constant a/2 multiplies val_terms and ker_terms (=1 at a=2).

Scope: every integer a >= 2 and n >= 1. When self-nodes lie off the a-adic
grid, a global rational moment system and projection onto independent a-adic
reference values replace the fixed-point recurrence. Values are exact affine
combinations of 1 and finitely many terminal constants; numerical values of
those constants are supplied by the controlled evaluator in dyadic.py.
"""
from functools import lru_cache
from math import comb, factorial

import flint

fmpq = flint.fmpq
fmpq_poly = flint.fmpq_poly
Q0 = fmpq(0)
WX = fmpq_poly([0, 1])  # the polynomial variable w


# ---- Vec = dict {tag: fmpq} ; tags: "1" or ("v",j) or ("b",i,d) ----
def vadd(a, b):
    out = dict(a)
    for t, c in b.items():
        out[t] = out.get(t, Q0) + c
        if out[t] == 0:
            del out[t]
    return out


def vscale(s, a):
    return {} if s == 0 else {t: s * c for t, c in a.items()}


def vsub(a, b):
    return vadd(a, vscale(fmpq(-1), b))


@lru_cache(maxsize=None)
def _bernoulli(N):
    B = [fmpq(0)] * (N + 1)
    B[0] = fmpq(1)
    for m in range(1, N + 1):
        B[m] = -sum(comb(m + 1, k) * B[k] for k in range(m)) / (m + 1)
    return B


def _peval(p, x):  # fmpq_poly evaluated at fmpq x
    return sum((p[i] * x ** i for i in range(p.degree() + 1)), Q0)


def _inv_fmpq(A):
    """Exact inverse of a square list-of-lists matrix of fmpq, via flint fmpq_mat."""
    r = len(A)
    Mi = flint.fmpq_mat([[A[i][j] for j in range(r)] for i in range(r)]).inv()
    return [[Mi[i, j] for j in range(r)] for i in range(r)]


class ChN:
    def __init__(self, n, a=2):
        assert a >= 2 and int(a) == a, "integer scale a>=2"
        self.n = n
        self.a = fmpq(a)
        self.ai = int(a)
        self.N = fmpq(n, a - 1)            # ch support bound (NOT the kernel bound n)
        self._kc = {}
        self._ivmemo = {}
        self._rdmemo = {}
        # moments M_{2m}(ch_{a,n}) via Bernoulli + exp-of-series (all fmpq), grown on demand
        self._Mmax = 0
        self._M = {0: fmpq(1)}
        self._ensure_M(6 * n + 12)
        # beta_{n,2} pieces (SCALE-INDEPENDENT) as fmpq coeff lists in s (ascending)
        self.BP = []
        fac = factorial(n - 1)
        for i in range(n):
            lo, hi = -n + 2 * i, -n + 2 * (i + 1)
            mid = fmpq(lo + hi, 2)
            poly = fmpq_poly([0])
            for j in range(n + 1):
                if mid / 2 + fmpq(n, 2) - j > 0:
                    base = fmpq_poly([fmpq(n, 2) - j, fmpq(1, 2)])  # s/2 + n/2 - j
                    poly += fmpq((-1) ** j * comb(n, j), fac) * (base ** (n - 1))
            self.BP.append((lo, hi, [poly[t] for t in range(poly.degree() + 1)]))
        # RECURRENCE NODES S (carry the partial-moment sequences X[(i,d)]):
        if a == 2:
            # a=2: fixed-point self-nodes tau=(n-2j)/(a-1), 0<=tau<N, self-referential.
            # The other integer nodes are RATIONAL combos via reproduction (node table).
            cands = sorted({fmpq(n - 2 * j, a - 1) for j in range(n + 1)})
            self.S = [t for t in cands if Q0 <= t < self.N and t in set(self._bps(t))]
            assert len(self.S) == n // 2, (n, a, self.S)
            self._leapfrog = False
        else:
            # integer a>2: the a-adic grid never reaches the half-integer fixed points, so
            # the reduction lands on the INTEGER nodes in [0,N).
            knots = {fmpq(-n + 2 * j) for j in range(n + 1)}
            allint = [fmpq(j) for j in range(int(self.N) + 1) if fmpq(j) < self.N]
            fixed = [t for t in allint if (-(self.a - 1) * t) in knots]
            self.S = allint
            # LEAPFROG when some integer node is not a fixed point (e.g. a=3 odd n: cycle 0<->1).
            # Then the step-n forward march is singular (parity obstruction, sec 5.3); instead the
            # partial-moment refinement system is solved globally over Q.  Its free dimension F is
            # finite but > floor(n/2); the VALUE field, however, is exactly Q^{floor(n/2)+1}
            # (the extra moment freedoms cancel in values) -- proven by exact Q-rank.  So values
            # are obtained by reducing over Q and PROJECTING onto floor(n/2) reference values.
            self._leapfrog = len(fixed) != len(allint)
        self.r = len(self.S)
        self.Sset = set(self.S)
        if self._leapfrog:
            self._build_leapfrog(6 * n + 10)
        else:
            self._build()

    def M(self, k):
        if k > 2 * self._Mmax:
            self._ensure_M(k)
        return self._M[k]

    def _ensure_M(self, deg):
        mmax = deg // 2 + 2
        if self._Mmax >= mmax:
            return
        n = self.n
        B = _bernoulli(2 * mmax)
        Lch = [Q0] * (mmax + 1)
        for m in range(1, mmax + 1):
            lsc = fmpq((-1) ** m) * B[2 * m] * fmpq(2) ** (2 * m - 1) / (factorial(2 * m) * m)
            Lch[m] = n * lsc / (self.a ** (2 * m) - 1)   # 4^m-1 -> a^{2m}-1
        e = [Q0] * (mmax + 1)
        e[0] = fmpq(1)
        for m in range(1, mmax + 1):
            e[m] = sum(j * Lch[j] * e[m - j] for j in range(1, m + 1)) / m
        M = {0: fmpq(1)}
        for m in range(mmax + 1):
            M[2 * m] = fmpq((-1) ** m) * factorial(2 * m) * e[m]
        for k in range(2 * mmax + 1):
            M.setdefault(k, Q0)
        self._M, self._Mmax = M, mmax

    def _bps(self, tau):
        n, a, N = self.n, self.a, self.N
        knots = [fmpq(-n + 2 * i) for i in range(n + 1)]
        cands = {-N, N}
        for kn in knots:
            cands.add(a * tau + kn)        # upper I-limit tau:  a*tau + knot
            cands.add(-a * N + kn)         # lower I-limit -N:  a*(-N) + knot
        return sorted(c for c in cands if -N <= c <= N)

    def _beta_index(self, sval):
        for idx, (lo, hi, _) in enumerate(self.BP):
            if fmpq(lo) <= sval <= fmpq(hi):
                return idx
        return None

    def ker_terms(self, k, tau):
        tau = fmpq(tau)
        key = (k, tau)
        if key in self._kc:
            return self._kc[key]
        n, a, N = self.n, self.a, self.N
        knots = [fmpq(-n + 2 * i) for i in range(n + 1)]
        bps = self._bps(tau)
        terms = {}
        for va, vb in zip(bps[:-1], bps[1:]):
            vmid = (va + vb) / 2
            if vmid > a * tau + n or vmid < -N:     # a*tau+n: kernel bound n; -N: support
                continue
            ulo = (WX - n) / a                       # x_lo = (u - n)/a
            uhi = (WX + n) / a if vmid < a * tau - n else fmpq_poly([tau])  # min(tau, (u+n)/a)
            cutpolys = [ulo, uhi] + [(WX - kn) / a for kn in knots]
            lof, hif = _peval(ulo, vmid), _peval(uhi, vmid)
            cutpolys.sort(key=lambda p: _peval(p, vmid))
            sel = []
            for p in cutpolys:
                pv = _peval(p, vmid)
                if lof <= pv <= hif and (not sel or _peval(sel[-1], vmid) != pv):
                    sel.append(p)
            Kp = fmpq_poly([0])
            for ua, ub in zip(sel[:-1], sel[1:]):
                umid = _peval((ua + ub) / 2, vmid)
                bi = self._beta_index(vmid - a * umid)   # s = u - a x
                if bi is None:
                    continue
                Kp += self._int_piece(k, self.BP[bi][2], ua, ub)
            if Kp == fmpq_poly([0]):
                continue
            for d in range(Kp.degree() + 1):
                cf = Kp[d]
                if cf != 0:
                    terms[(d, vb)] = terms.get((d, vb), Q0) + cf
                    terms[(d, va)] = terms.get((d, va), Q0) - cf
        half = a / 2                                   # refinement constant a/2 (=1 at a=2)
        out = {kk: half * v for kk, v in terms.items() if v != 0}
        self._kc[key] = out
        return out

    def _int_piece(self, k, bc, ua, ub):
        """int_{ua}^{ub} x^k * (sum_m bc[m] (w - a x)^m) dx  as fmpq_poly in w."""
        a = self.a
        res = fmpq_poly([0])
        for m, cm in enumerate(bc):
            if cm == 0:
                continue
            for i in range(m + 1):
                coef = cm * comb(m, i) * (-a) ** i / (k + i + 1)
                p = k + i + 1
                res += fmpq_poly([coef]) * (WX ** (m - i)) * (ub ** p - ua ** p)
        return res

    def val_terms(self, x):
        x = fmpq(x)
        n, a, N = self.n, self.a, self.N
        terms = {}
        for lo, hi, bc in self.BP:
            aa = max(-N, a * x + lo)
            bb = min(N, a * x + hi)
            if aa >= bb:
                continue
            shift = fmpq_poly([-a * x, 1])           # u - a x
            poly = fmpq_poly([0])
            for m, cm in enumerate(bc):
                if cm != 0:
                    poly += fmpq_poly([cm]) * (shift ** m)
            for d in range(poly.degree() + 1):
                cf = poly[d]
                if cf != 0:
                    terms[(d, bb)] = terms.get((d, bb), Q0) + cf
                    terms[(d, aa)] = terms.get((d, aa), Q0) - cf
        half = a / 2
        return {kk: half * v for kk, v in terms.items() if v != 0}

    # ---- node value as a Vec over the build basis -----------------------------
    def _nodeval(self, d, node, X):
        t = fmpq(node)
        if t == -self.N:
            return {}
        if t == self.N:
            return {"1": self.M(d)} if self.M(d) != 0 else {}
        if t in self.Sset:
            return X[(self.S.index(t), d)]
        if -t in self.Sset:
            base = vsub({"1": self.M(d)} if self.M(d) != 0 else {}, X[(self.S.index(-t), d)])
            return vscale(fmpq((-1) ** d), base)
        raise KeyError(t)

    def _build(self):
        n, r, S = self.n, self.r, self.S
        DEG = max(2 * r * n + n + 2, 5 * n + 4)
        X = {}
        for i in range(r):
            for d in range(n):
                X[(i, d)] = {("b", i, d): fmpq(1)}
        for k in range(0, DEG - n):
            Amat = [[Q0] * r for _ in range(r)]
            rhs = [None] * r
            for i, si in enumerate(S):
                acc = {}
                for (d, node), cf in self.ker_terms(k, si).items():
                    t = fmpq(node)
                    if d == k + n:
                        if t in self.Sset:
                            Amat[i][S.index(t)] += cf
                        elif -t in self.Sset:
                            Amat[i][S.index(-t)] += -cf * fmpq((-1) ** d)
                            acc = vadd(acc, {"1": cf * fmpq((-1) ** d) * self.M(d)})
                        elif t == self.N:
                            acc = vadd(acc, {"1": cf * self.M(d)})
                    else:
                        acc = vadd(acc, vscale(cf, self._nodeval(d, node, X)))
                rhs[i] = vsub(X[(i, k)], acc)
            xtop = self._solve_small(Amat, rhs)
            for j in range(r):
                X[(j, k + n)] = xtop[j]
        # base equations
        basetags = [("b", i, d) for i in range(r) for d in range(n)]
        node_tbl = self._node_targets()
        eqs = []
        for j in range(n):
            vf = {}
            for (d, node), cf in self.val_terms(j).items():
                vf = vadd(vf, vscale(cf, self._nodeval(d, node, X)))
            eqs.append((vf, node_tbl[j]))
        for m in range(0, r * n):
            red = {}
            for (d, node), cf in self.ker_terms(2 * m, 0).items():
                red = vadd(red, vscale(cf, self._nodeval(d, node, X)))
            eqs.append((red, {"1": self.M(2 * m) / 2}))
        sol = self._solve_base(eqs, basetags)
        self.X = {}
        for key, vec in X.items():
            out = {}
            for t, c in vec.items():
                out = vadd(out, {"1": c} if t == "1" else vscale(c, sol[t]))
            self.X[key] = out
        self._xdeg = max(d for (_, d) in self.X)

    def _extend_to(self, D):
        """CASCADE: grow self-node partial-moment sequences X[(i,k)] to degree D."""
        n, r, S = self.n, self.r, self.S
        while self._xdeg < D:
            kk = self._xdeg + 1 - n
            Amat = [[Q0] * r for _ in range(r)]
            rhs = [None] * r
            for i, si in enumerate(S):
                acc = {}
                for (d, node), cf in self.ker_terms(kk, fmpq(si)).items():
                    t = fmpq(node)
                    if d == kk + n:
                        if t in self.Sset:
                            Amat[i][S.index(t)] += cf
                        elif -t in self.Sset:
                            Amat[i][S.index(-t)] += -cf * fmpq((-1) ** d)
                            acc = vadd(acc, {"1": cf * fmpq((-1) ** d) * self.M(d)})
                        elif t == self.N:
                            acc = vadd(acc, {"1": cf * self.M(d)})
                    else:
                        acc = vadd(acc, vscale(cf, self._Ival(d, node)))
                rhs[i] = vsub(self.X[(i, kk)], acc)
            xtop = self._solve_small(Amat, rhs)
            for j in range(r):
                self.X[(j, kk + n)] = xtop[j]
            self._xdeg += 1

    def _solve_small(self, A, rhs):
        r = self.r
        if r == 1:
            return [vscale(1 / A[0][0], rhs[0])]
        if r == 2:
            det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
            inv = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
            return [vadd(vscale(inv[i][0], rhs[0]), vscale(inv[i][1], rhs[1])) for i in range(2)]
        M = [row[:] for row in A]
        b = [dict(x) for x in rhs]
        for col in range(r):
            piv = next(rr for rr in range(col, r) if M[rr][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            b[col], b[piv] = b[piv], b[col]
            pv = M[col][col]
            M[col] = [x / pv for x in M[col]]
            b[col] = vscale(1 / pv, b[col])
            for rr in range(r):
                if rr != col and M[rr][col] != 0:
                    f = M[rr][col]
                    M[rr] = [M[rr][cc] - f * M[col][cc] for cc in range(r)]
                    b[rr] = vsub(b[rr], vscale(f, b[col]))
        return b

    def _solve_base(self, eqs, basetags):
        import sympy as sp
        vtags = ["1"] + [("v", j) for j in range(self.r)]
        bs = sp.symbols(f"B0:{len(basetags)}")
        bmap = {tg: bs[i] for i, tg in enumerate(basetags)}
        sol_comp = {}
        for comp in vtags:
            system = []
            for row, rhsv in eqs:
                lhs = sum(sp.Rational(int(c.p), int(c.q)) * bmap[t] for t, c in row.items() if t in bmap)
                const = row.get("1", Q0)
                rc = rhsv.get(comp, Q0) - (const if comp == "1" else Q0)
                system.append(lhs - sp.Rational(int(rc.p), int(rc.q)))
            s = list(sp.linsolve(system, list(bs)))
            assert s, f"base inconsistent ({comp})"
            gf = {b: 0 for b in bs}
            sol_comp[comp] = [sp.Rational(e.subs(gf)) for e in s[0]]
        out = {}
        for i, tg in enumerate(basetags):
            vec = {}
            for comp in vtags:
                val = sol_comp[comp][i]
                if val != 0:
                    vec[comp] = fmpq(int(val.p), int(val.q))
            out[tg] = vec
        return out

    def _node_targets(self):
        n, r = self.n, self.r
        if self.a == 2:
            import sympy as sp
            V = sp.symbols(f"v0:{max(1, r)}")
            jmax = (n - 1) // 2
            Vall = sp.symbols(f"V0:{n}")
            eqs = []
            for jj in range(jmax + 1):
                mu = sp.Rational(int(self.M(2 * jj).p), int(self.M(2 * jj).q))
                lhs = (Vall[0] if jj == 0 else 0) + 2 * sum(sp.Integer(mm) ** (2 * jj) * Vall[mm] for mm in range(1, n))
                eqs.append(lhs - mu)
            dep = list(Vall[r:])
            solset = list(sp.linsolve(eqs, dep))[0]
            sub_dep = dict(zip(dep, solset))
            sub_free = {Vall[j]: V[j] for j in range(r)}
            tbl = {}
            for j in range(n):
                ex = V[j] if j < r else sp.expand(sub_dep[Vall[j]].subs(sub_free))
                vec = {}
                const = ex.subs({vv: 0 for vv in V})
                if const != 0:
                    vec["1"] = fmpq(int(sp.Rational(const).p), int(sp.Rational(const).q))
                for jj in range(r):
                    co = ex.coeff(V[jj])
                    if co != 0:
                        vec[("v", jj)] = fmpq(int(sp.Rational(co).p), int(sp.Rational(co).q))
                tbl[j] = vec
            return tbl
        # integer a > 2: recurrence nodes S = integer nodes in [0,N); each is a basis symbol
        # (some outer ones are secretly rational), nodes >= N vanish (edge / outside support).
        tbl = {}
        for j in range(n):
            t = fmpq(j)
            if t in self.Sset:
                tbl[j] = {("v", self.S.index(t)): fmpq(1)}
            elif t >= self.N:
                tbl[j] = {}
            else:
                raise NotImplementedError(f"integer node {j} not in S (a={self.ai}, n={n})")
        return tbl

    def _Ival(self, d, node):
        node = fmpq(node)
        key = (d, node)
        if key in self._ivmemo:
            return self._ivmemo[key]
        out = self._Ival_c(d, node)
        self._ivmemo[key] = out
        return out

    def _Ival_c(self, d, node):
        t = fmpq(node)
        if t == -self.N:
            return {}
        if t == self.N:
            return {"1": self.M(d)} if self.M(d) != 0 else {}
        if t in self.Sset:
            return self.X[(self.S.index(t), d)]
        if -t in self.Sset:
            return vscale(fmpq((-1) ** d),
                          vsub({"1": self.M(d)} if self.M(d) != 0 else {}, self.X[(self.S.index(-t), d)]))
        acc = {}
        for (dd, nd), cf in self.ker_terms(d, t).items():
            acc = vadd(acc, vscale(cf, self._Ival(dd, nd)))
        return acc

    def _reduce(self, d, node):
        node = fmpq(node)
        # terminal: an a-adic integer node inside support, OR a support edge +-N (which may be
        # half-integer for the leapfrog case), reduces directly via _Ival.
        if node == self.N or node == -self.N or (node.q == 1 and -self.N <= node <= self.N):
            return self._Ival(d, node)
        key = (d, node)
        if key in self._rdmemo:
            return self._rdmemo[key]
        acc = {}
        for (dd, nd), cf in self.ker_terms(d, node).items():
            acc = vadd(acc, vscale(cf, self._reduce(dd, nd)))
        self._rdmemo[key] = acc
        return acc

    def _raw_reduce(self, x):
        acc = {}
        for (d, node), cf in self.val_terms(x).items():
            acc = vadd(acc, vscale(cf, self._reduce(d, node)))
        return acc

    # ---- LEAPFROG case (integer a, (a-1) does not divide n): global moment solve + project ----
    def _build_leapfrog(self, D):
        """Solve the exact refinement moment system over Q to degree D (free dim F finite), then
        set up the projection of values onto floor(n/2) reference values (the VALUE field is
        exactly Q^{floor(n/2)+1} -- the extra moment freedoms cancel in values; proven by Q-rank)."""
        S, rr, N = self.S, self.r, self.N
        ci = S.index(fmpq(0))
        self._ensure_M(2 * D + 6)
        # FAST exact solve via flint fmpq_mat.rref (no sympy): build the rational system
        # Au = b over Q, RREF, then express pivot vars via the free vars (= moment freedoms).
        varlist = [(i, d) for i in range(rr) for d in range(D + 1)]
        vidx = {v: c for c, v in enumerate(varlist)}
        V = len(varlist)
        aug = []                                       # rows of length V+1 (augmented)
        for i, si in enumerate(S):
            for k in range(0, D - self.n + 1):
                row = [Q0] * (V + 1)
                row[vidx[(i, k)]] += fmpq(1)           # +U[(i,k)]
                for (d, node), cf in self.ker_terms(k, si).items():
                    t = fmpq(node)
                    if t == -N:
                        continue
                    elif t == N:                       # cf*M(d) -> RHS
                        row[V] += cf * self.M(d)
                    elif t in self.Sset:               # -cf*U[(S.index(t),d)]
                        row[vidx[(S.index(t), d)]] -= cf
                    elif -t in self.Sset:              # +cf*(-1)^d*U[..] ; cf*(-1)^d*M(d) -> RHS
                        sgn = fmpq((-1) ** d)
                        row[vidx[(S.index(-t), d)]] += cf * sgn
                        row[V] += cf * sgn * self.M(d)
                aug.append(row)
        for d in range(0, D + 1, 2):                   # center even-moment boundary conditions
            row = [Q0] * (V + 1)
            row[vidx[(ci, d)]] = fmpq(1)
            row[V] = self.M(d) / 2
            aug.append(row)
        R, _ = flint.fmpq_mat(aug).rref()
        nrows = len(aug)
        pivot_col = {}
        for r in range(nrows):
            pc = next((c for c in range(V + 1) if R[r, c] != 0), None)
            if pc is None:
                continue
            if pc == V:
                raise RuntimeError("leapfrog moment system inconsistent")
            pivot_col[pc] = r
        pivots = set(pivot_col)
        free_cols = [c for c in range(V) if c not in pivots]
        fmap = {c: j for j, c in enumerate(free_cols)}
        self.X = {}
        for c, (i, d) in enumerate(varlist):
            vec = {}
            if c in pivots:
                r = pivot_col[c]
                if R[r, V] != 0:
                    vec["1"] = R[r, V]                 # u_pivot = b - sum free coeffs * u_free
                for fc in free_cols:
                    co = R[r, fc]
                    if co != 0:
                        vec[("f", fmap[fc])] = -co
            else:
                vec[("f", fmap[c])] = fmpq(1)
            self.X[(i, d)] = vec
        self._momD = D
        self._ivmemo = {}; self._rdmemo = {}
        self._setup_projection()

    def _setup_projection(self):
        """Find a maximal set of a-adic reference points whose value f-parts are Q-INDEPENDENT.
        The value-field dimension R is detected DYNAMICALLY (exact Q-rank of value vectors,
        stabilised across probe depth) -- it is NOT always floor(n/2): for general a some of the
        floor(n/2) transcendental self-nodes are OFF the a-adic grid and unreachable (e.g. a=4
        n=3 -> R=0, all 4-adic values rational).  Precompute the R x R rational inverse so any
        value's f-part is expressed in the reference span."""
        ai, N = self.ai, self.N
        refpts, FC, cref = [], [], []
        piv, ech = [], []                            # echelon over chosen f-parts

        def try_add(t):
            if not (Q0 <= t <= N):
                return
            vec = self._raw_reduce(t)
            f = {tag[1]: c for tag, c in vec.items() if tag != "1"}
            red = dict(f)
            for (fi, ph) in piv:
                if red.get(ph, Q0) != 0:
                    fac = red[ph] / ech[fi][ph]
                    red = {k: red.get(k, Q0) - fac * ech[fi].get(k, Q0) for k in set(red) | set(ech[fi])}
                    red = {k: v for k, v in red.items() if v != 0}
            if red:                                  # independent -> new reference
                ph = next(iter(red))
                piv.append((len(FC), ph)); ech.append(red)
                refpts.append(t); FC.append(f); cref.append(vec.get("1", Q0))

        ranks = []
        for depth in range(0, 6):                    # probe deeper until the rank stabilises
            if depth == 0:
                try_add(fmpq(0))
            else:
                denom = ai ** depth
                for p in range(1, denom * int(N) + 1):
                    try_add(fmpq(p, denom))
            ranks.append(len(FC))
            if depth >= 2 and ranks[-1] == ranks[-2]:  # two consecutive depths add nothing new
                break
        R = len(FC)
        self._Rval = R
        self._refpts, self._FC, self._cref = refpts, FC, cref
        if R == 0:
            self._pivrows, self._invsub, self._allf = [], [], []
            return
        self._pivrows = [ph for (_, ph) in piv]
        A = [[FC[i].get(pr, Q0) for i in range(R)] for pr in self._pivrows]  # R x R
        self._invsub = _inv_fmpq(A)
        self._allf = sorted(set().union(*[set(fc) for fc in FC]))

    def _project(self, vec):
        R = self._Rval
        if R == 0:
            return {"1": vec["1"]} if vec.get("1", Q0) != 0 else {}
        fxp = [vec.get(("f", pr), Q0) for pr in self._pivrows]
        beta = [sum((self._invsub[i][k] * fxp[k] for k in range(R)), Q0) for i in range(R)]
        for fj in self._allf:                        # exact consistency (rank guarantees it)
            lhs = sum((beta[i] * self._FC[i].get(fj, Q0) for i in range(R)), Q0)
            assert lhs == vec.get(("f", fj), Q0), f"projection inconsistent (f{fj}); raise build degree"
        # also no stray f outside _allf
        for tag, c in vec.items():
            if tag != "1" and tag[1] not in self._allf and c != 0:
                raise AssertionError("value reached f beyond reference span; raise build degree")
        out = {}
        c1 = vec.get("1", Q0)
        for i in range(R):
            if beta[i] != 0:
                out[("v", i)] = beta[i]
            c1 = c1 - beta[i] * self._cref[i]
        if c1 != 0:
            out["1"] = c1
        return out

    def value(self, x):
        x = fmpq(x)
        if x < 0:
            x = -x
        q = int(x.q)
        m = 0
        while q % self.ai == 0:
            q //= self.ai
            m += 1
        need = (m + 2) * self.n + 4
        if self._leapfrog:
            if self._momD < need + 2 * self.n:       # keep referenced moments below the cutoff
                self._build_leapfrog(need + 3 * self.n)
            return self._project(self._raw_reduce(x))
        self._extend_to(need)
        return self._raw_reduce(x)


def verify(n, a=2, dps=30):
    """Build ChN(n,a) and check a-adic values against a high-precision h_a-cascade."""
    if a == 2:
        from ch_n_dyadic_values import verify as verify_dyadic

        verify_dyadic(n)
        return

    import time
    from mpmath import mp, mpf, sin, cos, pi
    mp.dps = dps
    t0 = time.time()
    C = ChN(n, a)
    N = mpf(n) / (a - 1)
    print(f"a={a} n={n}: r={C.r} N={C.N} self-nodes={[str(s) for s in C.S]}  build={time.time()-t0:.2f}s")

    def _sinc(z):
        return mpf(1) if z == 0 else sin(z) / z

    def hahat(tt, npd=200):
        out = mpf(1); ss = mpf(a)
        for _ in range(npd):
            out *= _sinc(tt / ss); ss *= a
        return out
    K = 6000
    ph = [hahat(pi * kk / N) ** n for kk in range(1, K + 1)]

    def chref(x):
        x = mpf(x); s = mpf(1)
        for kk in range(1, K + 1):
            s += 2 * ph[kk - 1] * cos(pi * kk * x / N)
        return s / (2 * N)
    # basis: fixed-point case -> ch_n(0..r-1); leapfrog case -> ch_n(reference points)
    if getattr(C, "_leapfrog", False):
        vns = [chref(mpf(int(t.p)) / mpf(int(t.q))) for t in C._refpts]
    else:
        vns = [chref(mpf(j)) for j in range(C.r)]

    def evalv(vec):
        tot = mpf(0)
        for t, c in vec.items():
            cc = mpf(int(c.p)) / mpf(int(c.q))
            tot += cc * (mpf(1) if t == "1" else vns[int(t[1])])
        return tot
    bad = 0
    t0 = time.time()
    # a-adic test points p/a^m (m=1..3) within support, in lowest terms (denominator a power of a)
    pts = []
    seen = set()
    for mm in range(1, 4):
        denom = a ** mm
        for p in range(1, int(fmpq(denom) * C.N) + 1):   # floor(a^m * N), works for N<1 too
            fr = fmpq(p, denom)
            if fr > C.N or fr in seen:
                continue
            qq = int(fr.q)
            while qq % a == 0:
                qq //= a
            if qq == 1:                              # genuinely a-adic
                seen.add(fr)
                pts.append((int(fr.p), int(fr.q)))
    for (p, q) in pts:
        vec = C.value(fmpq(p, q))
        num = evalv(vec)
        ref = chref(mpf(p) / q)
        tags = {t if t == "1" else t[0] for t in vec}
        ok = tags <= {"1", "v"} and abs(num - ref) < mpf(10) ** (-(dps - 8))
        bad += (not ok)
        print(f"  ch_{a},{n}({p}/{q}): err={float(abs(num-ref)):.1e} {'OK' if ok else 'FAIL'}")
    assert bad == 0, f"{bad} failures"
    print(f"all checks passed  (values {time.time()-t0:.2f}s)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        verify(int(sys.argv[1]), int(sys.argv[2]))
    else:
        print("=== a=2 regression ===")
        for nn in [2, 3, 4, 5, 6]:
            verify(nn, 2)
        print("\n=== a=3 (even n: fixed-point self-nodes; odd n: leapfrog moment-solve+projection) ===")
        for nn in [2, 3, 4, 5, 6]:
            verify(nn, 3)
