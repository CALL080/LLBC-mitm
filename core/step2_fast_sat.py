#!/usr/bin/env python3
"""
Step 2 (Fast SAT): Exact bit-level DDT differential trail search for LLBC-128-256 (5,19)
using CaDiCaL 1.9.5 with upward/binary weight search (compact seqcounter).
"""
import sys
import time
import json
import threading
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from llbc_core import S1, S2, rotl64, apply_sbox64, mixword

def compute_ddt(sbox):
    ddt = np.zeros((16, 16), dtype=int)
    for x in range(16):
        for dx in range(16):
            dy = sbox[x] ^ sbox[x ^ dx]
            ddt[dx, dy] += 1
    return ddt

def build_sbox_cnf_clauses(sbox):
    ddt = compute_ddt(sbox)
    allowed10 = set()
    for dx in range(16):
        for dy in range(16):
            c = int(ddt[dx, dy])
            if c > 0:
                w = {16: 0, 8: 1, 4: 2, 2: 3}[c]
                q = {0: 0, 2: 1, 3: 3}[w]
                allowed10.add(dx | (dy << 4) | (q << 8))

    forbidden = set(range(1024)) - allowed10
    clauses10 = []
    uncovered = set(forbidden)

    base_clauses = [[-10, 9]]
    for k in range(4, 9):
        base_clauses.append([1, 2, 3, 4, -(k + 1)])
    for k in range(4):
        base_clauses.append([5, 6, 7, 8, -(k + 1)])
    for k in range(4):
        base_clauses.append([-(k + 1), 9])

    def covers_mask(clause, x):
        for lit in clause:
            var = abs(lit) - 1
            bit = (x >> var) & 1
            if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                return False
        return True

    for cl in base_clauses:
        clauses10.append(cl)
        uncovered = {x for x in uncovered if not covers_mask(cl, x)}

    while uncovered:
        x = next(iter(uncovered))
        lits = [-(i + 1) if ((x >> i) & 1) else (i + 1) for i in range(10)]
        for idx in range(10):
            cand = lits[:idx] + [None] + lits[idx+1:]
            cl = [l for l in cand if l is not None]
            if not any(covers_mask(cl, a) for a in allowed10):
                lits[idx] = None
        cl = [l for l in lits if l is not None]
        clauses10.append(cl)
        uncovered = {u for u in uncovered if not covers_mask(cl, u)}

    return clauses10

S1_CNF = build_sbox_cnf_clauses(S1)
S2_CNF = build_sbox_cnf_clauses(S2)

class SATDiffModel:
    def __init__(self, rounds, order="fig", force_dR0_zero=True, force_dLend_zero=True):
        self.rounds = rounds
        self.order = order
        self.b1, self.b2 = 5, 19
        self.vpool = 0
        self.clauses = []

        self.dL = [[self.new_var() for _ in range(64)] for _ in range(rounds + 1)]
        self.dR = [[self.new_var() for _ in range(64)] for _ in range(rounds + 1)]

        if force_dR0_zero:
            for i in range(64):
                self.clauses.append([-self.dR[0][i]])
            self.clauses.append(list(self.dL[0]))
        else:
            self.clauses.append(list(self.dL[0]) + list(self.dR[0]))

        if force_dLend_zero:
            for i in range(64):
                self.clauses.append([-self.dL[rounds][i]])
            self.clauses.append(list(self.dR[rounds]))

        self.weight_lits = []
        self.y1_all = []
        self.y2_all = []
        for t in range(rounds):
            for i in range(64):
                self.add_eq(self.dR[t + 1][i], self.dL[t][i])

            y1 = [self.new_var() for _ in range(64)]
            y2 = [self.new_var() for _ in range(64)]
            self.y1_all.append(y1)
            self.y2_all.append(y2)

            for nib in range(16):
                q1_a = self.new_var()
                q1_b = self.new_var()
                q1_c = self.new_var()
                self.add_eq(q1_a, q1_b)
                in1 = [self.dL[t][(4 * nib + k - self.b1) % 64] for k in range(4)]
                out1 = [y1[4 * nib + k] for k in range(4)]
                vmap = in1 + out1 + [q1_a, q1_c]
                for cl in S1_CNF:
                    self.clauses.append([vmap[abs(l) - 1] if l > 0 else -vmap[abs(l) - 1] for l in cl])
                self.weight_lits.extend([q1_a, q1_b, q1_c])

                q2_a = self.new_var()
                q2_b = self.new_var()
                q2_c = self.new_var()
                self.add_eq(q2_a, q2_b)
                in2 = [self.dL[t][(4 * nib + k - self.b2) % 64] for k in range(4)]
                out2 = [y2[4 * nib + k] for k in range(4)]
                vmap = in2 + out2 + [q2_a, q2_c]
                for cl in S2_CNF:
                    self.clauses.append([vmap[abs(l) - 1] if l > 0 else -vmap[abs(l) - 1] for l in cl])
                self.weight_lits.extend([q2_a, q2_b, q2_c])

            ml = y2 if order == "fig" else y1
            mr = y1 if order == "fig" else y2

            for i in range(64):
                terms = [
                    self.dL[t + 1][i],
                    self.dR[t][i],
                    ml[(i - 29) % 64],
                    ml[(i - 43) % 64],
                    ml[(i - 48) % 64],
                    mr[i],
                    mr[(i - 24) % 64],
                    mr[(i - 43) % 64],
                    mr[(i - 48) % 64],
                ]
                self.add_xor_zero(terms)

    def new_var(self):
        self.vpool += 1
        return self.vpool

    def add_eq(self, a, b):
        self.clauses.append([-a, b])
        self.clauses.append([a, -b])

    def add_xor3(self, a, b, c):
        self.clauses.append([-a, -b, -c])
        self.clauses.append([-a,  b,  c])
        self.clauses.append([ a, -b,  c])
        self.clauses.append([ a,  b, -c])

    def add_xor4(self, a, b, c, d):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    for s4 in (-1, 1):
                        if (s1 < 0) ^ (s2 < 0) ^ (s3 < 0) ^ (s4 < 0):
                            self.clauses.append([s1*a, s2*b, s3*c, s4*d])

    def add_xor_zero(self, terms):
        cur = list(terms)
        while len(cur) > 4:
            aux = self.new_var()
            self.add_xor4(cur[0], cur[1], cur[2], aux)
            cur = [aux] + cur[3:]
        if len(cur) == 4:
            self.add_xor4(*cur)
        elif len(cur) == 3:
            self.add_xor3(*cur)
        elif len(cur) == 2:
            self.add_eq(*cur)

    def solve_bound(self, bound, timeout=5.0):
        cnf = CardEnc.atmost(lits=self.weight_lits, bound=bound, top_id=self.vpool, encoding=EncType.seqcounter)
        with Solver(name="cadical195", bootstrap_with=self.clauses + cnf.clauses) as s:
            timer = threading.Timer(timeout, s.interrupt)
            timer.start()
            try:
                sat = s.solve_limited(expect_interrupt=True)
            finally:
                timer.cancel()
            if sat is True:
                model = set(s.get_model())
                trail = []
                for t in range(self.rounds + 1):
                    lv = sum(((1 << i) if self.dL[t][i] in model else 0) for i in range(64))
                    rv = sum(((1 << i) if self.dR[t][i] in model else 0) for i in range(64))
                    trail.append((lv, rv))
                y_pairs = []
                for t in range(self.rounds):
                    yv1 = sum(((1 << i) if self.y1_all[t][i] in model else 0) for i in range(64))
                    yv2 = sum(((1 << i) if self.y2_all[t][i] in model else 0) for i in range(64))
                    y_pairs.append((yv1, yv2))
                w = sum(1 for l in self.weight_lits if l in model)
                return "SAT", w, trail, y_pairs
            elif sat is False:
                return "UNSAT", None, None, None
            else:
                return "TIMEOUT", None, None, None

def verify_trail_ddt(trail, y_pairs, order):
    ddt1 = compute_ddt(S1)
    ddt2 = compute_ddt(S2)
    b1, b2 = 5, 19
    total_w = 0
    for t in range(len(trail) - 1):
        dL, dR = trail[t]
        dLn, dRn = trail[t + 1]
        y1, y2 = y_pairs[t]
        assert dRn == dL
        in1 = rotl64(dL, b1)
        in2 = rotl64(dL, b2)
        for nib in range(16):
            c1 = int(ddt1[(in1 >> (4*nib)) & 0xF, (y1 >> (4*nib)) & 0xF])
            c2 = int(ddt2[(in2 >> (4*nib)) & 0xF, (y2 >> (4*nib)) & 0xF])
            assert c1 > 0 and c2 > 0
            total_w += {16: 0, 8: 1, 4: 2, 2: 3}[c1] + {16: 0, 8: 1, 4: 2, 2: 3}[c2]
        ml, mr = (y2, y1) if order == "fig" else (y1, y2)
        assert dLn == (dR ^ mixword(ml, mr, b1, b2))
    return total_w

def search_rounds(rounds, order, force_dR0_zero, force_dLend_zero, candidate_bounds, timeout=6.0):
    m = SATDiffModel(rounds, order, force_dR0_zero, force_dLend_zero)
    best = None
    lb = 0
    for b in candidate_bounds:
        st, w, tr, yp = m.solve_bound(b, timeout=timeout)
        if st == "SAT":
            w_chk = verify_trail_ddt(tr, yp, order)
            assert w_chk == w
            best = (w, tr, yp)
            # Binary search between lb+1 and w-1
            lo, hi = lb + 1, w - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                st2, w2, tr2, yp2 = m.solve_bound(mid, timeout=timeout)
                if st2 == "SAT":
                    assert verify_trail_ddt(tr2, yp2, order) == w2
                    best = (w2, tr2, yp2)
                    hi = w2 - 1
                elif st2 == "UNSAT":
                    lb = max(lb, mid)
                    lo = mid + 1
                else:
                    # Timeout at mid -> try higher mid
                    lo = mid + 1
            status = "OPT" if lb == best[0] - 1 else f"FEAS(LB>={lb+1})"
            return status, best[0], best[1], best[2]
        elif st == "UNSAT":
            lb = max(lb, b)
        else:
            # Timeout at b, try larger b
            continue
    return "NONE", None, None, None

if __name__ == "__main__":
    results = {}
    # Test pinned (dR0=0, dL_end=0) for r=3..10
    print("=== Pinned (dR_0=0, dL_rm=0) SAT Differential Search: LLBC-128-256 (5,19) ===", flush=True)
    for order in ("fig", "code"):
        results[order] = {}
        for r in range(3, 11):
            t0 = time.time()
            # Smart candidate bounds based on round count
            if r <= 4:
                cands = [16, 28, 40, 60]
                tlim = 5.0
            elif r <= 6:
                cands = [40, 60, 80, 100, 120]
                tlim = 6.0
            else:
                cands = [64, 84, 104, 124]
                tlim = 8.0
            st, w, tr, yp = search_rounds(r, order, True, True, cands, timeout=tlim)
            dt = time.time() - t0
            if w is not None:
                dL0, dR0 = tr[0]
                dLe, dRe = tr[-1]
                print(f"  [{order:4s}] {r:2d}R: {st:14s} p={w:3d} [{dt:5.1f}s] in=({dL0:016x},{dR0:016x}) out=({dLe:016x},{dRe:016x})", flush=True)
                results[order][str(r)] = {
                    "status": st, "p": w,
                    "trail": [(f"{a:016x}", f"{b:016x}") for a, b in tr],
                    "y_pairs": [(f"{a:016x}", f"{b:016x}") for a, b in yp],
                }
            else:
                print(f"  [{order:4s}] {r:2d}R: {st:14s} [{dt:5.1f}s]", flush=True)
                results[order][str(r)] = {"status": st, "p": None}

    with open("sat_trails_pinned_256.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved sat_trails_pinned_256.json", flush=True)
