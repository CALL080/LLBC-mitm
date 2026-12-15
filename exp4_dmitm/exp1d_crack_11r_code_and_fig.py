#!/usr/bin/env python3
"""
Task 1d: Two-Stage Fixed-(delta, mw0) Exact PySAT Search for:
  1. 11R LLBC-128-256 (code) [target 8R core p <= 126 and p + k_out < 256]
  2. Improved 11R LLBC-128-256 (fig) [beat p = 126!] and 9R fig core check [p <= 126?]

Key speedup: Enumerate top Round-0 outputs mw0 from (delta, 0), then solve the remaining
2R (for 3R total) and 3R (for 4R total) EXACTLY with CaDiCaL 1.9.5! Because Round 0 is fixed,
Round 1's input (mw0) is completely constant, reducing the 4R SAT problem to just 2 free rounds!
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
from llbc_core import S1, S2, rotl64, mixword
from step2_fast_sat import S1_CNF, S2_CNF, verify_trail_ddt
import step5_deep_extend as s5

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
B1, B2 = 5, 19

def build_cnf_from_state(rem_rounds, order, init_dL, init_dR, bound, max_kout_nibs=None):
    vpool = [0]
    clauses = []
    def new_var():
        vpool[0] += 1; return vpool[0]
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

    dL = [[new_var() for _ in range(64)] for _ in range(rem_rounds + 1)]
    dR = [[new_var() for _ in range(64)] for _ in range(rem_rounds + 1)]
    for i in range(64):
        clauses.append([dL[0][i]] if ((init_dL >> i) & 1) else [-dL[0][i]])
        clauses.append([dR[0][i]] if ((init_dR >> i) & 1) else [-dR[0][i]])

    weight_lits = []
    rw_lits = []
    y1_all, y2_all = [], []
    for t in range(rem_rounds):
        for i in range(64):
            add_eq(dR[t + 1][i], dL[t][i])
        y1 = [new_var() for _ in range(64)]
        y2 = [new_var() for _ in range(64)]
        y1_all.append(y1); y2_all.append(y2)
        rw = []
        for nib in range(16):
            q1_a, q1_b, q1_c = new_var(), new_var(), new_var()
            add_eq(q1_a, q1_b)
            in1 = [dL[t][(4*nib + k - B1) % 64] for k in range(4)]
            out1 = [y1[4*nib + k] for k in range(4)]
            vmap = in1 + out1 + [q1_a, q1_c]
            for cl in S1_CNF:
                clauses.append([vmap[abs(l)-1] if l > 0 else -vmap[abs(l)-1] for l in cl])
            weight_lits.extend([q1_a, q1_b, q1_c]); rw.extend([q1_a, q1_b, q1_c])

            q2_a, q2_b, q2_c = new_var(), new_var(), new_var()
            add_eq(q2_a, q2_b)
            in2 = [dL[t][(4*nib + k - B2) % 64] for k in range(4)]
            out2 = [y2[4*nib + k] for k in range(4)]
            vmap = in2 + out2 + [q2_a, q2_c]
            for cl in S2_CNF:
                clauses.append([vmap[abs(l)-1] if l > 0 else -vmap[abs(l)-1] for l in cl])
            weight_lits.extend([q2_a, q2_b, q2_c]); rw.extend([q2_a, q2_b, q2_c])
        rw_lits.append(rw)
        ml, mr = (y2, y1) if order == "fig" else (y1, y2)
        for i in range(64):
            terms = [
                dL[t+1][i], dR[t][i],
                ml[(i-29)%64], ml[(i-43)%64], ml[(i-48)%64],
                mr[i], mr[(i-24)%64], mr[(i - 29)%64], mr[(i-48)%64],
            ]
            add_xor_zero(terms)

    top = vpool[0]
    cnf_w = CardEnc.atmost(lits=weight_lits, bound=bound, top_id=top, encoding=EncType.kmtotalizer)
    clauses.extend(cnf_w.clauses)
    top = max(top, cnf_w.nv)

    if max_kout_nibs is not None:
        kn_lits = []
        for nib in range(16):
            a1 = new_var()
            for k in range(4):
                clauses.append([-dL[rem_rounds][(4*nib + k - B1) % 64], a1])
            kn_lits.append(a1)
            a2 = new_var()
            for k in range(4):
                clauses.append([-dL[rem_rounds][(4*nib + k - B2) % 64], a2])
            kn_lits.append(a2)
        cnf_k = CardEnc.atmost(lits=kn_lits, bound=max_kout_nibs, top_id=top, encoding=EncType.kmtotalizer)
        clauses.extend(cnf_k.clauses)

    return clauses, dL, dR, y1_all, y2_all, weight_lits, rw_lits

def _worker(args, q):
    rem_rounds, order, init_dL, init_dR, bound, max_kout_nibs = args
    t0 = time.time()
    clauses, dL, dR, y1_all, y2_all, weight_lits, rw_lits = build_cnf_from_state(
        rem_rounds, order, init_dL, init_dR, bound, max_kout_nibs
    )
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        sat = s.solve()
        dt = time.time() - t0
        if sat:
            model = set(s.get_model())
            trail = [(sum((1<<i) for i in range(64) if dL[t][i] in model),
                      sum((1<<i) for i in range(64) if dR[t][i] in model)) for t in range(rem_rounds+1)]
            yp = [(sum((1<<i) for i in range(64) if y1_all[t][i] in model),
                   sum((1<<i) for i in range(64) if y2_all[t][i] in model)) for t in range(rem_rounds)]
            w = sum(1 for l in weight_lits if l in model)
            rws = [sum(1 for l in rwl if l in model) for rwl in rw_lits]
            assert verify_trail_ddt(trail, yp, order) == w
            q.put(("SAT", w, rws, trail, yp, dt))
        else:
            q.put(("UNSAT", None, None, None, None, dt))

def solve_from_state(rem_rounds, order, init_dL, init_dR, bound, max_kout_nibs=None, timeout=10.0):
    q = mp.Queue()
    p = mp.Process(target=_worker, args=((rem_rounds, order, init_dL, init_dR, bound, max_kout_nibs), q))
    t0 = time.time()
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(1.0)
        return "TIMEOUT", None, None, None, None, time.time() - t0
    if not q.empty():
        return q.get()
    return "ERROR", None, None, None, None, time.time() - t0

def search_order(order, deltas, target_w3, target_w4, tlim3=6.0, tlim4=12.0):
    print(f"\n================ TWO-STAGE SAT SEARCH: {order} ================", flush=True)
    best_by_delta = {}
    best_8r = None
    best_11r = None

    for delta in deltas:
        t1 = s5.enum_all_1round(delta, order)[:4]
        best_hb3 = None
        best_hb4 = None
        for idx0, (w0, w1_min, mw0, y1_0, y2_0) in enumerate(t1):
            # 1) Solve 2 more rounds (3R total) with bound = target_w3 - w0
            b3 = (best_hb3["w"] - 1 - w0) if best_hb3 else (target_w3 - w0)
            if b3 >= w1_min:
                st, w_rem, rws, tr, yp, dt = solve_from_state(2, order, mw0, delta, b3, timeout=tlim3)
                if st == "SAT":
                    tot3 = w0 + w_rem
                    dL_out = tr[-1][0]
                    kout2, n5, n19 = s5.exact_kout_bits(dL_out, 2)
                    hb3 = {
                        "w": tot3, "weights": [w0] + rws,
                        "states": [(delta, 0)] + tr, "yp": [(y1_0, y2_0)] + yp,
                        "k_out": kout2, "n5": n5, "n19": n19,
                    }
                    print(f"  [{order} d={delta:02x} #{idx0}] 3R SAT! w3={tot3} rws={hb3['weights']} k_out={kout2} (n5={n5},n19={n19}) [{dt:.2f}s]", flush=True)
                    if best_hb3 is None or (tot3, kout2) < (best_hb3["w"], best_hb3["k_out"]):
                        best_hb3 = hb3
                    # Also try optimizing k_out <= 128 (n5+n19 <= 16) at same/nearby weight!
                    if kout2 > 128:
                        st_k, w_rk, rws_k, tr_k, yp_k, dt_k = solve_from_state(2, order, mw0, delta, target_w3 - w0, max_kout_nibs=16, timeout=tlim3)
                        if st_k == "SAT":
                            tot3k = w0 + w_rk
                            kout2k, n5k, n19k = s5.exact_kout_bits(tr_k[-1][0], 2)
                            print(f"    -> k_out<=128 SAT! w3={tot3k} rws={[w0]+rws_k} k_out={kout2k} [{dt_k:.2f}s]", flush=True)
                            hb3k = {
                                "w": tot3k, "weights": [w0] + rws_k,
                                "states": [(delta, 0)] + tr_k, "yp": [(y1_0, y2_0)] + yp_k,
                                "k_out": kout2k, "n5": n5k, "n19": n19k,
                            }
                            if tot3k + kout2k < best_hb3["w"] + best_hb3["k_out"]:
                                best_hb3 = hb3k

            # 2) Solve 3 more rounds (4R total) with bound = target_w4 - w0
            b4 = (best_hb4["w"] - 1 - w0) if best_hb4 else (target_w4 - w0)
            if b4 >= w1_min:
                st4, w_rem4, rws4, tr4, yp4, dt4 = solve_from_state(3, order, mw0, delta, b4, timeout=tlim4)
                if st4 == "SAT":
                    tot4 = w0 + w_rem4
                    hb4 = {
                        "w": tot4, "weights": [w0] + rws4,
                        "states": [(delta, 0)] + tr4, "yp": [(y1_0, y2_0)] + yp4,
                    }
                    print(f"  [{order} d={delta:02x} #{idx0}] 4R SAT! w4={tot4} rws={hb4['weights']} [{dt4:.2f}s]", flush=True)
                    if best_hb4 is None or tot4 < best_hb4["w"]:
                        best_hb4 = hb4

        if best_hb3 and best_hb4:
            p8 = best_hb4["w"] + best_hb3["w"]
            kout2 = best_hb3["k_out"]
            T_match = p8 + kout2
            T_rec = 128 + p8
            T_exp = max(T_match, T_rec)
            print(f"  ==> [{order} d={delta:02x}] 8R CORE: p8={p8} (w4={best_hb4['w']} + w3={best_hb3['w']}), k_out={kout2}, D=2^{p8+1}, T=2^{T_exp}", flush=True)
            cand = {
                "R": 11, "order": order, "config": "1_PP + 8 + 2", "p": p8,
                "k_in": 0, "k_out": kout2, "n5": best_hb3["n5"], "n19": best_hb3["n19"],
                "D": p8 + 1, "T": T_exp, "T_match": T_match, "T_rec": T_rec, "M": 64,
                "delta": f"{delta:016x}",
                "weights": list(reversed(best_hb4["weights"])) + [0] + list(best_hb3["weights"]),
                "b_states": [(f"{x:016x}", f"{y:016x}") for x, y in best_hb4["states"]],
                "f_states": [(f"{x:016x}", f"{y:016x}") for x, y in best_hb3["states"]],
                "b_yp": [(f"{x:016x}", f"{y:016x}") for x, y in best_hb4["yp"]],
                "f_yp": [(f"{x:016x}", f"{y:016x}") for x, y in best_hb3["yp"]],
            }
            best_by_delta[f"{delta:016x}"] = cand
            if best_8r is None or p8 < best_8r["p"]:
                best_8r = cand
            if p8 <= 126 and T_exp < 256:
                if best_11r is None or (T_exp, p8) < (best_11r["T"], best_11r["p"]):
                    best_11r = cand

    return best_8r, best_11r, best_by_delta

if __name__ == "__main__":
    t0 = time.time()
    # 1. code: top deltas from heuristic + SAT 2R (0x4, 0x8, 0x40, 0x10, 0x2, 0x1)
    b8_code, b11_code, map_code = search_order(
        "code", [0x8, 0x4, 0x40, 0x10, 0x2, 0x1], target_w3=56, target_w4=86, tlim3=5.0, tlim4=12.0
    )
    # 2. fig: top deltas including multi-nibble 0x48 from SAT 2R!
    b8_fig, b11_fig, map_fig = search_order(
        "fig", [0x6, 0x2, 0x48, 0x4], target_w3=48, target_w4=76, tlim3=5.0, tlim4=12.0
    )

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "code": {"best_8r": b8_code, "best_11r": b11_code, "by_delta": map_code},
        "fig": {"best_8r": b8_fig, "best_11r": b11_fig, "by_delta": map_fig},
    }
    out_path = os.path.join(OUT_DIR, "sat_two_stage_11r.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s. Saved {out_path}", flush=True)
