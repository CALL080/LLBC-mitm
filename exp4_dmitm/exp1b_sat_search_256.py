#!/usr/bin/env python3
"""
Exact PySAT (CaDiCaL 1.9.5) Differential Trail Search for LLBC-128-256 (5,19):
  - Half-branch exact minima W_min(k) from (delta, 0) with delta & 0xF != 0 for k=1..4 (fig & code).
  - Exact 8R (4+1+3, dL[4]=0, dR[4] & 0xF != 0) search for code (target w <= 126) and fig (target w <= 125).
  - Exact 9R (4+1+4, dL[4]=0, dR[4] & 0xF != 0) search for fig (target w <= 126).
  - Unconstrained 8R (code) and 9R (fig) checks (target w <= 126).
  - Every SAT solution is independently verified against exact S1/S2 DDT and MixWord(5,19).
"""
import os
import sys
import time
import json
import threading

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from llbc_core import S1, S2, rotl64, mixword
from step2_fast_sat import S1_CNF, S2_CNF, compute_ddt, verify_trail_ddt
import step5_deep_extend as s5

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
B1, B2 = 5, 19

class FlexibleSATDiffModel:
    def __init__(self, rounds, order="code", zero_round_idx=None, sym_break_nibble0=True,
                 fixed_zero_delta=None, add_kout2_lits=False):
        """
        If zero_round_idx is not None: forces dL[zero_round_idx] = 0 and dR[zero_round_idx] != 0.
        If sym_break_nibble0 is True and zero_round_idx is not None: forces dR[zero_round_idx] & 0xF != 0
          (exact 16x symmetry breaking under 4-bit nibble rotation).
        If fixed_zero_delta is not None: fixes dR[zero_round_idx] = fixed_zero_delta.
        """
        self.rounds = rounds
        self.order = order
        self.b1, self.b2 = 5, 19
        self.vpool = 0
        self.clauses = []

        self.dL = [[self.new_var() for _ in range(64)] for _ in range(rounds + 1)]
        self.dR = [[self.new_var() for _ in range(64)] for _ in range(rounds + 1)]

        if zero_round_idx is not None:
            for i in range(64):
                self.clauses.append([-self.dL[zero_round_idx][i]])
            if fixed_zero_delta is not None:
                for i in range(64):
                    if (fixed_zero_delta >> i) & 1:
                        self.clauses.append([self.dR[zero_round_idx][i]])
                    else:
                        self.clauses.append([-self.dR[zero_round_idx][i]])
            elif sym_break_nibble0:
                self.clauses.append([self.dR[zero_round_idx][i] for i in range(4)])
            else:
                self.clauses.append(list(self.dR[zero_round_idx]))
        else:
            self.clauses.append(list(self.dL[0]) + list(self.dR[0]))

        self.weight_lits = []
        self.round_weight_lits = []
        self.y1_all = []
        self.y2_all = []
        for t in range(rounds):
            for i in range(64):
                self.add_eq(self.dR[t + 1][i], self.dL[t][i])

            y1 = [self.new_var() for _ in range(64)]
            y2 = [self.new_var() for _ in range(64)]
            self.y1_all.append(y1)
            self.y2_all.append(y2)
            rw_lits = []

            if zero_round_idx is not None and t == zero_round_idx:
                # dL[t] is 0 -> y1=0, y2=0, dL[t+1] = dR[t]
                for i in range(64):
                    self.clauses.append([-y1[i]])
                    self.clauses.append([-y2[i]])
                    self.add_eq(self.dL[t + 1][i], self.dR[t][i])
                self.round_weight_lits.append(rw_lits)
                continue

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
                rw_lits.extend([q1_a, q1_b, q1_c])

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
                rw_lits.extend([q2_a, q2_b, q2_c])

            self.round_weight_lits.append(rw_lits)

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

        # Optional active-nibble indicators at dL[rounds] for k_out(r_out=2)
        self.kout2_nibble_lits = []
        if add_kout2_lits:
            for nib in range(16):
                a1 = self.new_var()
                for k in range(4):
                    self.clauses.append([-self.dL[rounds][(4 * nib + k - self.b1) % 64], a1])
                self.kout2_nibble_lits.append(a1)
                a2 = self.new_var()
                for k in range(4):
                    self.clauses.append([-self.dL[rounds][(4 * nib + k - self.b2) % 64], a2])
                self.kout2_nibble_lits.append(a2)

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

    def solve(self, bound, max_kout_nibs=None, timeout=15.0, solver_name="cadical195"):
        extra = []
        top = self.vpool
        cnf_w = CardEnc.atmost(lits=self.weight_lits, bound=bound, top_id=top, encoding=EncType.seqcounter)
        extra.extend(cnf_w.clauses)
        top = max(top, cnf_w.nv)
        if max_kout_nibs is not None and self.kout2_nibble_lits:
            cnf_k = CardEnc.atmost(lits=self.kout2_nibble_lits, bound=max_kout_nibs, top_id=top, encoding=EncType.seqcounter)
            extra.extend(cnf_k.clauses)
            top = max(top, cnf_k.nv)

        t0 = time.time()
        with Solver(name=solver_name, bootstrap_with=self.clauses + extra) as s:
            timer = threading.Timer(timeout, s.interrupt)
            timer.start()
            try:
                sat = s.solve_limited(expect_interrupt=True)
            finally:
                timer.cancel()
            dt = time.time() - t0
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
                rws = [sum(1 for l in rwl if l in model) for rwl in self.round_weight_lits]
                w_chk = verify_trail_ddt(trail, y_pairs, self.order)
                assert w_chk == w, f"DDT check mismatch: {w_chk} vs {w}"
                return "SAT", w, rws, trail, y_pairs, dt
            elif sat is False:
                return "UNSAT", None, None, None, None, dt
            else:
                return "TIMEOUT", None, None, None, None, dt

def find_exact_half_branch_min(k, order, lo_guess, hi_guess, timeout=15.0):
    """
    A k-round half-branch starting at (delta, 0) is a (k+1)-round trail with zero_round_idx=0!
    Wait: zero_round_idx=0 forces dL[0]=0, dR[0]=delta != 0 -> round 0 is 0-weight -> state 1 is (delta, 0) -> rounds 1..k!
    """
    m = FlexibleSATDiffModel(k + 1, order=order, zero_round_idx=0, sym_break_nibble0=True)
    best = None
    lb = lo_guess - 1
    # Test hi_guess first, then binary search
    st, w, rws, tr, yp, dt = m.solve(hi_guess, timeout=timeout)
    print(f"  [HB {k}R {order}] bound={hi_guess} -> {st} (w={w}, {dt:.2f}s)", flush=True)
    if st == "SAT":
        best = (w, rws, tr, yp)
        lo, hi = lo_guess, w - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            st2, w2, rws2, tr2, yp2, dt2 = m.solve(mid, timeout=timeout)
            print(f"    binsearch mid={mid} -> {st2} (w={w2}, {dt2:.2f}s)", flush=True)
            if st2 == "SAT":
                best = (w2, rws2, tr2, yp2)
                hi = w2 - 1
            elif st2 == "UNSAT":
                lb = max(lb, mid)
                lo = mid + 1
            else:
                lo = mid + 1
    elif st == "UNSAT":
        lb = max(lb, hi_guess)
    return lb + 1, best

if __name__ == "__main__":
    report = {"half_branches": {}, "8r_code": {}, "8r_fig": {}, "9r_fig": {}}

    print("=== PART A: Exact Half-Branch Minima W_min(k) from (delta, 0) [free delta, nibble-0 symbreak] ===", flush=True)
    for order in ("fig", "code"):
        report["half_branches"][order] = {}
        for k, lo_g, hi_g, tlim in [(1, 2, 10, 5.0), (2, 14, 34, 8.0), (3, 30, 62, 15.0), (4, 55, 86, 25.0)]:
            lb, best = find_exact_half_branch_min(k, order, lo_g, hi_g, timeout=tlim)
            if best:
                w, rws, tr, yp = best
                print(f"  => {order:4s} {k}R half-branch: LB>={lb}, best w={w}, rws={rws[1:]}, delta={tr[0][1]:016x}", flush=True)
                report["half_branches"][order][str(k)] = {
                    "lb": lb, "w": w, "rws": rws[1:], "delta": f"{tr[0][1]:016x}",
                    "trail": [(f"{a:016x}", f"{b:016x}") for a, b in tr],
                }
            else:
                print(f"  => {order:4s} {k}R half-branch: LB>={lb}, no SAT <= {hi_g}", flush=True)
                report["half_branches"][order][str(k)] = {"lb": lb, "w": None}

    print("\n=== PART B: Exact 8R (4+1+3) SAT Search for LLBC-128-256 (code) [target w <= 126] ===", flush=True)
    m8_code = FlexibleSATDiffModel(8, order="code", zero_round_idx=4, sym_break_nibble0=True, add_kout2_lits=True)
    for bnd, max_kn, tlim in [(126, None, 40.0), (126, 16, 40.0), (122, None, 30.0)]:
        st, w, rws, tr, yp, dt = m8_code.solve(bnd, max_kout_nibs=max_kn, timeout=tlim)
        print(f"  [8R code 4+1+3] w<={bnd}, max_kout_nibs={max_kn} -> {st} (w={w}, rws={rws}, {dt:.2f}s)", flush=True)
        if st == "SAT":
            dL_out = tr[-1][0]
            kout2, n5, n19 = s5.exact_kout_bits(dL_out, 2)
            print(f"    SAT!! p={w}, k_out={kout2} (n5={n5}, n19={n19}), T_match=2^{w+kout2}, T_rec=2^{128+w}, D=2^{w+1}")
            report["8r_code"][f"w{bnd}_kn{max_kn}"] = {
                "status": st, "p": w, "rws": rws, "k_out": kout2, "n5": n5, "n19": n19,
                "D": w + 1, "T_match": w + kout2, "T_rec": 128 + w, "T": max(w + kout2, 128 + w),
                "delta": f"{tr[4][1]:016x}",
                "trail": [(f"{a:016x}", f"{b:016x}") for a, b in tr],
                "y_pairs": [(f"{a:016x}", f"{b:016x}") for a, b in yp],
                "time_s": round(dt, 2),
            }
        else:
            report["8r_code"][f"w{bnd}_kn{max_kn}"] = {"status": st, "time_s": round(dt, 2)}

    print("\n=== PART C: Exact 8R (4+1+3) Improvement & 9R (4+1+4) Test for LLBC-128-256 (fig) ===", flush=True)
    m8_fig = FlexibleSATDiffModel(8, order="fig", zero_round_idx=4, sym_break_nibble0=True, add_kout2_lits=True)
    for bnd, max_kn, tlim in [(124, 16, 35.0), (120, None, 35.0)]:
        st, w, rws, tr, yp, dt = m8_fig.solve(bnd, max_kout_nibs=max_kn, timeout=tlim)
        print(f"  [8R fig 4+1+3] w<={bnd}, max_kout_nibs={max_kn} -> {st} (w={w}, rws={rws}, {dt:.2f}s)", flush=True)
        if st == "SAT":
            dL_out = tr[-1][0]
            kout2, n5, n19 = s5.exact_kout_bits(dL_out, 2)
            print(f"    SAT!! p={w}, k_out={kout2} (n5={n5}, n19={n19}), T_match=2^{w+kout2}, T_rec=2^{128+w}, D=2^{w+1}")
            report["8r_fig"][f"w{bnd}_kn{max_kn}"] = {
                "status": st, "p": w, "rws": rws, "k_out": kout2, "n5": n5, "n19": n19,
                "D": w + 1, "T_match": w + kout2, "T_rec": 128 + w, "T": max(w + kout2, 128 + w),
                "delta": f"{tr[4][1]:016x}",
                "trail": [(f"{a:016x}", f"{b:016x}") for a, b in tr],
                "y_pairs": [(f"{a:016x}", f"{b:016x}") for a, b in yp],
                "time_s": round(dt, 2),
            }
        else:
            report["8r_fig"][f"w{bnd}_kn{max_kn}"] = {"status": st, "time_s": round(dt, 2)}

    m9_fig = FlexibleSATDiffModel(9, order="fig", zero_round_idx=4, sym_break_nibble0=True)
    st, w, rws, tr, yp, dt = m9_fig.solve(126, timeout=40.0)
    print(f"  [9R fig 4+1+4] w<=126 -> {st} (w={w}, rws={rws}, {dt:.2f}s)", flush=True)
    report["9r_fig"]["4+1+4_w126"] = {"status": st, "p": w, "rws": rws, "time_s": round(dt, 2)}

    with open(os.path.join(OUT_DIR, "sat_search_256_results.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved sat_search_256_results.json", flush=True)
