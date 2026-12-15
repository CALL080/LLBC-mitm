#!/usr/bin/env python3
"""
Task 1b & 2a: Multiprocessing-guarded Exact PySAT (CaDiCaL 1.9.5) Differential Search
for LLBC-128-256 (5,19) in both 'code' and 'fig' orders.

Tests:
  1. Exact 2R & 3R half-branch minima from (delta, 0) with COMPLETELY FREE delta (delta & 0xF != 0).
     (No 1-nibble restriction! Checks if multi-nibble cancellation unlocks lower-weight trails!)
  2. Exact 4R half-branch test (bound <= 63 for 9R fig 4+1+4 feasibility; plus fixed-delta 4R SAT on top deltas).
  3. Direct 8R (4+1+3) middle-out SAT for 'code' (w <= 126) and 'fig' (w <= 124) with hard wall-clock timeouts.
"""
import os
import sys
import time
import json
import multiprocessing as mp

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from step2_fast_sat import S1_CNF, S2_CNF, verify_trail_ddt
import step5_deep_extend as s5

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
B1, B2 = 5, 19

def build_cnf(rounds, order, zero_round_idx=0, sym_break_nibble0=True, fixed_delta=None, bound=None):
    vpool = [0]
    clauses = []
    def new_var():
        vpool[0] += 1
        return vpool[0]
    def add_eq(a, b):
        clauses.append([-a, b]); clauses.append([a, -b])
    def add_xor3(a, b, c):
        clauses.append([-a, -b, -c]); clauses.append([-a, b, c])
        clauses.append([a, -b, c]); clauses.append([a, b, -c])
    def add_xor4(a, b, c, d):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    for s4 in (-1, 1):
                        if (s1 < 0) ^ (s2 < 0) ^ (s3 < 0) ^ (s4 < 0):
                            clauses.append([s1*a, s2*b, s3*c, s4*d])
    def add_xor_zero(terms):
        cur = list(terms)
        while len(cur) > 4:
            aux = new_var()
            add_xor4(cur[0], cur[1], cur[2], aux)
            cur = [aux] + cur[3:]
        if len(cur) == 4: add_xor4(*cur)
        elif len(cur) == 3: add_xor3(*cur)
        elif len(cur) == 2: add_eq(*cur)

    dL = [[new_var() for _ in range(64)] for _ in range(rounds + 1)]
    dR = [[new_var() for _ in range(64)] for _ in range(rounds + 1)]

    if zero_round_idx is not None:
        for i in range(64):
            clauses.append([-dL[zero_round_idx][i]])
        if fixed_delta is not None:
            for i in range(64):
                clauses.append([dR[zero_round_idx][i]] if ((fixed_delta >> i) & 1) else [-dR[zero_round_idx][i]])
        elif sym_break_nibble0:
            clauses.append([dR[zero_round_idx][i] for i in range(4)])
        else:
            clauses.append(list(dR[zero_round_idx]))
    else:
        clauses.append(list(dL[0]) + list(dR[0]))

    weight_lits = []
    round_weight_lits = []
    y1_all, y2_all = [], []
    for t in range(rounds):
        for i in range(64):
            add_eq(dR[t + 1][i], dL[t][i])
        y1 = [new_var() for _ in range(64)]
        y2 = [new_var() for _ in range(64)]
        y1_all.append(y1); y2_all.append(y2)
        rw_lits = []
        if zero_round_idx is not None and t == zero_round_idx:
            for i in range(64):
                clauses.append([-y1[i]]); clauses.append([-y2[i]])
                add_eq(dL[t + 1][i], dR[t][i])
            round_weight_lits.append(rw_lits)
            continue
        for nib in range(16):
            q1_a, q1_b, q1_c = new_var(), new_var(), new_var()
            add_eq(q1_a, q1_b)
            in1 = [dL[t][(4*nib + k - B1) % 64] for k in range(4)]
            out1 = [y1[4*nib + k] for k in range(4)]
            vmap = in1 + out1 + [q1_a, q1_c]
            for cl in S1_CNF:
                clauses.append([vmap[abs(l)-1] if l > 0 else -vmap[abs(l)-1] for l in cl])
            weight_lits.extend([q1_a, q1_b, q1_c]); rw_lits.extend([q1_a, q1_b, q1_c])

            q2_a, q2_b, q2_c = new_var(), new_var(), new_var()
            add_eq(q2_a, q2_b)
            in2 = [dL[t][(4*nib + k - B2) % 64] for k in range(4)]
            out2 = [y2[4*nib + k] for k in range(4)]
            vmap = in2 + out2 + [q2_a, q2_c]
            for cl in S2_CNF:
                clauses.append([vmap[abs(l)-1] if l > 0 else -vmap[abs(l)-1] for l in cl])
            weight_lits.extend([q2_a, q2_b, q2_c]); rw_lits.extend([q2_a, q2_b, q2_c])
        round_weight_lits.append(rw_lits)
        ml, mr = (y2, y1) if order == "fig" else (y1, y2)
        for i in range(64):
            terms = [
                dL[t+1][i], dR[t][i],
                ml[(i-29)%64], ml[(i-43)%64], ml[(i-48)%64],
                mr[i], mr[(i-24)%64], mr[(i - 29)%64], mr[(i-48)%64],
            ]
            add_xor_zero(terms)

    if bound is not None:
        cnf_w = CardEnc.atmost(lits=weight_lits, bound=bound, top_id=vpool[0], encoding=EncType.kmtotalizer)
        clauses.extend(cnf_w.clauses)
    return clauses, dL, dR, y1_all, y2_all, weight_lits, round_weight_lits

def _worker(args, q):
    rounds, order, zero_round_idx, sym_break, fixed_delta, bound, solver_name = args
    t0 = time.time()
    clauses, dL, dR, y1_all, y2_all, weight_lits, rw_lits = build_cnf(
        rounds, order, zero_round_idx, sym_break, fixed_delta, bound
    )
    t_build = time.time() - t0
    with Solver(name=solver_name, bootstrap_with=clauses) as s:
        sat = s.solve()
        dt = time.time() - t0
        if sat:
            model = set(s.get_model())
            trail = [(sum((1<<i) for i in range(64) if dL[t][i] in model),
                      sum((1<<i) for i in range(64) if dR[t][i] in model)) for t in range(rounds+1)]
            yp = [(sum((1<<i) for i in range(64) if y1_all[t][i] in model),
                   sum((1<<i) for i in range(64) if y2_all[t][i] in model)) for t in range(rounds)]
            w = sum(1 for l in weight_lits if l in model)
            rws = [sum(1 for l in rwl if l in model) for rwl in rw_lits]
            w_chk = verify_trail_ddt(trail, yp, order)
            assert w_chk == w
            q.put(("SAT", w, rws, trail, yp, dt, t_build))
        else:
            q.put(("UNSAT", None, None, None, None, dt, t_build))

def run_sat_guarded(rounds, order, zero_round_idx, bound, timeout=20.0, fixed_delta=None, solver_name="cadical195"):
    q = mp.Queue()
    p = mp.Process(target=_worker, args=((rounds, order, zero_round_idx, True, fixed_delta, bound, solver_name), q))
    t0 = time.time()
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(2.0)
        return "TIMEOUT", None, None, None, None, time.time() - t0, 0.0
    if not q.empty():
        return q.get()
    return "ERROR", None, None, None, None, time.time() - t0, 0.0

if __name__ == "__main__":
    results = {"free_half_branch": {}, "fixed_delta_4r": {}, "full_8r_9r": {}}

    print("=== 1. Exact Half-Branch SAT (Free delta, nibble-0 symbreak) ===", flush=True)
    for order in ("fig", "code"):
        results["free_half_branch"][order] = {}
        # 2R half-branch = 3 rounds with zero_round_idx=0
        # 3R half-branch = 4 rounds with zero_round_idx=0
        for k, test_bounds, tlim in [
            (2, [20, 22, 24, 26, 28, 30], 12.0),
            (3, [44, 47, 50, 53, 56], 20.0),
        ]:
            res_k = []
            for b in test_bounds:
                st, w, rws, tr, yp, dt, tb = run_sat_guarded(k + 1, order, 0, b, timeout=tlim)
                print(f"  [{order:4s} {k}R-HB] b<={b:2d}: {st:7s} w={w} rws={rws[1:] if rws else None} delta={f'{tr[0][1]:016x}' if tr else None} [{dt:.2f}s, build={tb:.2f}s]", flush=True)
                res_k.append({"bound": b, "status": st, "w": w, "rws": rws[1:] if rws else None,
                              "delta": f"{tr[0][1]:016x}" if tr else None, "time_s": round(dt, 2)})
                if st == "SAT":
                    # Try w-1 to check optimality!
                    st2, w2, rws2, tr2, yp2, dt2, tb2 = run_sat_guarded(k + 1, order, 0, w - 1, timeout=tlim)
                    print(f"    check OPT b<={w-1:2d}: {st2:7s} w={w2} [{dt2:.2f}s]", flush=True)
                    res_k.append({"bound": w - 1, "status": st2, "w": w2, "rws": rws2[1:] if rws2 else None,
                                  "delta": f"{tr2[0][1]:016x}" if tr2 else None, "time_s": round(dt2, 2)})
                    break
            results["free_half_branch"][order][str(k)] = res_k

    print("\n=== 2. Fixed-Delta Exact 3R & 4R SAT for Top 'code' Deltas (target w4+w3 <= 126) ===", flush=True)
    # Test top code deltas: 0x8, 0x40, 0x10, 0x4, 0x2, 0x1, 0x6
    for delta in [0x8, 0x40, 0x10, 0x4, 0x2, 0x6]:
        # 3R exact
        st3, w3, rws3, tr3, yp3, dt3, _ = run_sat_guarded(4, "code", 0, 56, timeout=15.0, fixed_delta=delta)
        # 4R exact target: if w3 is ~52, we need w4 <= 74 for w8 <= 126!
        b4 = 74 if w3 is None else min(85, 126 - w3)
        st4, w4, rws4, tr4, yp4, dt4, _ = run_sat_guarded(5, "code", 0, b4, timeout=20.0, fixed_delta=delta)
        print(f"  [code delta={delta:02x}] 3R(<=56): {st3} w3={w3} ({dt3:.1f}s) | 4R(<={b4}): {st4} w4={w4} ({dt4:.1f}s)", flush=True)
        results["fixed_delta_4r"][f"code_{delta:02x}"] = {
            "3r": {"status": st3, "w": w3, "rws": rws3[1:] if rws3 else None, "time_s": round(dt3, 2)},
            "4r": {"bound": b4, "status": st4, "w": w4, "rws": rws4[1:] if rws4 else None, "time_s": round(dt4, 2)},
        }

    print("\n=== 3. Exact 4R Half-Branch Test for 9R 'fig' Feasibility (need w4 <= 63 for 4+1+4 <= 126) ===", flush=True)
    for b4 in [63, 70]:
        st, w, rws, tr, yp, dt, tb = run_sat_guarded(5, "fig", 0, b4, timeout=30.0)
        print(f"  [fig 4R-HB free delta] b<={b4}: {st:7s} w={w} rws={rws[1:] if rws else None} [{dt:.2f}s]", flush=True)
        results["full_8r_9r"][f"fig_4r_hb_b{b4}"] = {"status": st, "w": w, "rws": rws[1:] if rws else None, "time_s": round(dt, 2)}

    # Also fixed-delta 4R fig for delta=0x6 (the best 11R fig delta!) to see if w4 < 78 exists!
    for b4 in [63, 72, 76]:
        st, w, rws, tr, yp, dt, tb = run_sat_guarded(5, "fig", 0, b4, timeout=25.0, fixed_delta=0x6)
        print(f"  [fig 4R-HB delta=0x6] b<={b4}: {st:7s} w={w} rws={rws[1:] if rws else None} [{dt:.2f}s]", flush=True)
        results["full_8r_9r"][f"fig_4r_d6_b{b4}"] = {"status": st, "w": w, "rws": rws[1:] if rws else None, "time_s": round(dt, 2)}
        if st == "SAT":
            break

    with open(os.path.join(OUT_DIR, "sat_exact_bounds.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved sat_exact_bounds.json", flush=True)
