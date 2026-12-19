"""Compare independent LLBC implementations (published MixWord) on deterministic synthetic vectors and verify specs."""
import json
import random
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "core"), str(root / "cleanroom_audit")]
import cleanroom_llbc as c
import llbc_core as a
import verify_all_256 as b


def main():
    if not __debug__:
        raise ValueError("Assertions required")
    rng = random.Random(20261215)
    count = 0
    for i, j in [(3, 19), (5, 19), (7, 20), (17, 56), (3, 14), (7, 45)]:
        for k in range(128):
            x, y = divmod(1 << k, 1 << 64)
            assert a.mixword(x, y, i, j) == c.mixword(x, y, i, j)
            count += 1
    res = {"basis_checks": count, "samples": {}, "rank": {}, "spec_cores": {}}
    for name, H, linear in [("128", None, False)] + b.make_H_completions():
        if linear:
            res["rank"][name] = c.gf2_rank([H(1 << i) for i in range(128)])
        m, n = (128, 25) if H else (64, 20)
        keys = [0] + [1 << i for i in range(2 * m)] + [rng.getrandbits(2 * m) for _ in range(12)]
        for key in keys:
            x, y = divmod(key, 1 << m)
            L, R = (rng.getrandbits(64), rng.getrandbits(64)) if key else (0, 0)
            if H:
                r, rc, ks = c.key_schedule_256(x, y, n, name)
                assert (r, ks) == b.key_schedule_256(x, y, n, H)
            else:
                r, rc, ks = c.key_schedule_128(x, y, n)
                assert ks == a.key_schedule_128(x, y, n)
            assert rc == [a.round_constant(0x85A308D3 if H else 0x243F6A88, t) for t in range(n)]
            for o in ("fig", "code"):
                val = c.encrypt_r(L, R, r, rc, 5 if H else 3, 19, o)
                assert val == (b.enc_256_subkeys(L, R, r, o) if H else a.encrypt_128(L, R, x, y, n, o)), (name, key, o)
                if key == 0:
                    res["samples"][name + "_" + o] = {"zero_vector": "%016x%016x" % val, "checked": len(keys)}

    d = json.loads((root / "specs" / "best_dmitm_256.json").read_text(encoding="utf-8"))
    for key_label, o, t in [
        ("fig10_min_weight", "fig", d["fig"]["10"]),
        ("fig10_collapse_free", "fig", d["fig"]["10_collapse_free"]),
        ("code10_collapse_free", "code", d["code"]["10"]),
        ("fig11_rejected", "fig", json.loads((root / "specs" / "best_11r_fig.json").read_text(encoding="utf-8"))),
    ]:
        st, yp, w = b.reconstruct_and_verify_core(t, o)
        assert sum(w) == t["p"], (key_label, sum(w), t["p"])
        res["spec_cores"][key_label] = {
            "status": "DDT and propagation OK",
            "p": t["p"],
            "weights": w,
            "fits_codebook": t["p"] + 1 <= 128,
        }

    print(json.dumps(res, indent=2))
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "spec_checks.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
