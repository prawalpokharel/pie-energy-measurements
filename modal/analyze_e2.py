"""Summarise an E2 result JSON: per-cell means over rounds, and arm ratios.

  python analyze_e2.py ../results/raw/e2_full_L4.json
"""

import json
import statistics as st
import sys
from collections import defaultdict


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(m, s, nd=4):
    if m is None:
        return "-"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def main(path):
    d = json.load(open(path))
    print(f"{d['mode']} run, build {d['build']}, {d.get('gpu_name')}, driver {d.get('driver')}")
    print(f"settings {d['settings']}")
    print(f"bare idle {d.get('bare_idle', {}).get('w')} W, server idle {d.get('server_idle', {}).get('w')} W "
          f"per minute {d.get('server_idle', {}).get('per_minute_polled_w')}")
    if d.get("errors"):
        print(f"ERRORS ({len(d['errors'])}):")
        for e in d["errors"]:
            print("  ", e["cell"], e["error"][:300])

    print("\nChecks")
    for key, rows in (d.get("checks") or {}).items():
        if key.startswith("E2b"):
            if rows and "repeat_eq" in rows[0]:
                print(f"  {key}: repeat-identical "
                      f"{ {a: sum(r['repeat_eq'][a] for r in rows) for a in ('bench', 'cb0', 'cb4')} } "
                      f"of {len(rows)}, cb0/cb4 diverge at {[r['cb0_vs_cb4_diverge_at'] for r in rows]}")
            print(f"  {key}: cb0==cb4 {sum(r['cb0_eq_cb4'] for r in rows)}/{len(rows)}, "
                  f"bench==cb0 {sum(r['bench_eq_cb0'] for r in rows)}/{len(rows)}, "
                  f"prompt tokens bench/cb {[(r['prompt_tokens_bench'], r['prompt_tokens_cb']) for r in rows][:4]}, "
                  f"bench/cb0 shared prefix {[r['prefix_bench_cb0'] for r in rows]}, "
                  f"cb4 acceptance {[round(r['cb4_acceptance'], 2) for r in rows]}")
        else:
            print(f"  {key}: leaves equal {sum(r['leaves_equal'] for r in rows)}/{len(rows)}, "
                  f"root tokens {[r['root_tokens'] for r in rows]}, prefill share/noshare "
                  f"{[(r['prefill_share'], r['prefill_noshare']) for r in rows][:2]}, "
                  f"leaf prefixes {[r['leaf_prefixes'] for r in rows]}")

    groups = defaultdict(list)
    for c in d["cells"]:
        groups[(c["exp"], c["workload"], c["concurrency"], c["arm"])].append(c)

    print("\nCells (mean ± sd over rounds)")
    print(f"{'cell':34s} {'n':>2s} {'idle W':>7s} {'load W':>7s} {'tok/s':>8s} "
          f"{'J/tok':>18s} {'net J/tok':>18s} {'net J/req':>16s} {'acc':>5s} {'clk min':>7s}")
    summary = {}
    for key in sorted(groups):
        cs = groups[key]
        L = [c["load"] for c in cs]
        jt = ms([x["j_per_token"] for x in L])
        nt = ms([x["net_j_per_token"] for x in L])
        nr = ms([x["net_j_per_request"] for x in L])
        summary[key] = {"net_j_per_token": nt, "net_j_per_request": nr, "j_per_token": jt,
                        "tokens_per_s": ms([x["tokens_per_s"] for x in L])}
        acc = ms([x.get("mean_acceptance") for x in L])[0]
        print(f"{' '.join(map(str, key)):34s} {len(cs):2d} "
              f"{st.mean(c['idle']['w'] for c in cs):7.1f} {st.mean(x['w'] for x in L):7.1f} "
              f"{st.mean(x['tokens_per_s'] for x in L):8.1f} {fmt(*jt, 5):>18s} {fmt(*nt, 5):>18s} "
              f"{fmt(*nr, 3):>16s} {('-' if acc is None else f'{acc:.2f}'):>5s} "
              f"{min(x.get('sm_clock_mhz_min_max', [0])[0] for x in L):7d}")

    def ratio(a, b, field):
        if a not in summary or b not in summary:
            return None
        x, y = summary[a][field][0], summary[b][field][0]
        return None if not x or not y else x / y

    roots = d["settings"].get("roots", ["short", "long"])

    print("\nH1: saving per request (no share minus share, J above idle) against prefill avoided")
    print("  (the no-share arm also runs 5 more prefill passes, and on models with page reuse the")
    print("   avoided tokens were mostly cached, so do not read the slope as a cost per token)")
    checks = d.get("checks") or {}
    for conc in (1, 16):
        xs, ys = [], []
        for size in roots:
            a, b = ("E2a", size, conc, "share"), ("E2a", size, conc, "noshare")
            rows = checks.get(f"E2a_{size}")
            if a not in summary or b not in summary or not rows:
                continue
            avoided = st.mean(r["prefill_noshare"] - r["prefill_share"] for r in rows)
            saving = summary[b]["net_j_per_request"][0] - summary[a]["net_j_per_request"][0]
            xs.append(avoided)
            ys.append(saving)
            print(f"  c{conc:<2d} {size:5s} avoided {avoided:7.0f} tokens, saving {saving:7.3f} J/request, "
                  f"{1000 * saving / avoided:6.3f} mJ per avoided token")
        if len(xs) >= 3:
            mx, my = st.mean(xs), st.mean(ys)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
            icpt = my - slope * mx
            ss_res = sum((y - (icpt + slope * x)) ** 2 for x, y in zip(xs, ys))
            ss_tot = sum((y - my) ** 2 for y in ys)
            print(f"  c{conc:<2d} fit: saving = {icpt:.3f} J + {1000 * slope:.3f} mJ x tokens avoided, "
                  f"R^2 {1 - ss_res / ss_tot:.4f}, residuals "
                  f"{[round(y - (icpt + slope * x), 3) for x, y in zip(xs, ys)]}")

    print("\nH3: does average power differ between arms? (gross energy ratio against time ratio)")
    for wl in ("copy", "story"):
        for conc in (1, 16):
            keys = [("E2b", wl, conc, a) for a in ("bench", "cb0", "cb4")]
            if not all(k in groups for k in keys):
                continue
            w = {k[3]: st.mean(c["load"]["w"] for c in groups[k]) for k in keys}
            print(f"  E2b {wl:5s} c{conc:<2d} mean load W: " + ", ".join(f"{a} {v:.0f}" for a, v in w.items()))
            for a, b in (("cb4", "bench"), ("cb0", "bench"), ("cb4", "cb0")):
                ka, kb = ("E2b", wl, conc, a), ("E2b", wl, conc, b)
                e = summary[ka]["j_per_token"][0] / summary[kb]["j_per_token"][0]
                t = summary[kb]["tokens_per_s"][0] / summary[ka]["tokens_per_s"][0]
                print(f"      {a}/{b}: energy {e:.3f}, time {t:.3f}, power {e / t:.3f}")
    for size in roots:
        for conc in (1, 16):
            ka, kb = ("E2a", size, conc, "share"), ("E2a", size, conc, "noshare")
            if ka in summary and kb in summary:
                e = summary[ka]["j_per_token"][0] / summary[kb]["j_per_token"][0]
                t = summary[kb]["tokens_per_s"][0] / summary[ka]["tokens_per_s"][0]
                wa = st.mean(c["load"]["w"] for c in groups[ka])
                wb = st.mean(c["load"]["w"] for c in groups[kb])
                print(f"  E2a {size:5s} c{conc:<2d} share/noshare: energy {e:.3f}, time {t:.3f}, "
                      f"power {e / t:.3f} ({wa:.0f} W vs {wb:.0f} W)")

    print("\nRatios of mean net energy (below 1 means the first arm uses less)")
    for size in roots:
        for conc in (1, 16):
            r = ratio(("E2a", size, conc, "share"), ("E2a", size, conc, "noshare"), "net_j_per_request")
            if r:
                print(f"  E2a {size:5s} c{conc:<2d} share/noshare per request {r:.3f}")
    for wl in ("copy", "story"):
        for conc in (1, 16):
            for a, b in (("cb4", "cb0"), ("cb4", "bench"), ("cb0", "bench")):
                r = ratio(("E2b", wl, conc, a), ("E2b", wl, conc, b), "net_j_per_token")
                if r:
                    print(f"  E2b {wl:5s} c{conc:<2d} {a}/{b} per token {r:.3f}")

    # Paired ratios: both arms from the same round, so the same GPU instance.
    print("\nPaired ratios per round (net energy; mean ± sd over rounds, instance per round)")
    by_round = {(c["round"], c["exp"], c["workload"], c["concurrency"], c["arm"]): c for c in d["cells"]}
    pairs = [("E2a", s, cc, "share", "noshare", "net_j_per_request") for s in roots for cc in (1, 16)]
    pairs += [("E2b", w, cc, a, b, "net_j_per_token") for w in ("copy", "story") for cc in (1, 16)
              for a, b in (("cb4", "bench"), ("cb0", "bench"), ("cb4", "cb0"))]
    for exp, wl, cc, a, b, field in pairs:
        rs, tags = [], []
        for r in range(3):
            ca, cb = by_round.get((r, exp, wl, cc, a)), by_round.get((r, exp, wl, cc, b))
            if ca and cb:
                rs.append(ca["load"][field] / cb["load"][field])
                ia, ib = ca.get("instance", "-"), cb.get("instance", "-")
                tags.append(ia if ia == ib else f"{ia}/{ib} MIXED")
        if rs:
            m, s = ms(rs)
            print(f"  {exp} {wl:5s} c{cc:<2d} {a}/{b}: {m:.3f} ± {s:.3f}  rounds {[round(x, 3) for x in rs]} {tags}")
    if d.get("instances"):
        for tag, info in d["instances"].items():
            print(f"  instance {tag}: bare idle {info['bare_idle'].get('w')} W, "
                  f"server idle {info['server_idle'].get('w')} W, cells {info['n_cells']}")

    # Same cell measured on two H100 instances (replica attempt against main data).
    if d.get("replica_cells"):
        print("\nInstance replication (same round and cell on two instances; replica / main)")
        field_of = {"E2a": "net_j_per_request", "E2b": "net_j_per_token"}
        main_by = {(c["round"], c["exp"], c["workload"], c["concurrency"], c["arm"]): c for c in d["cells"]}
        rep_by = {(c["round"], c["exp"], c["workload"], c["concurrency"], c["arm"]): c for c in d["replica_cells"]}
        rel = []
        for k in sorted(rep_by):
            if k in main_by:
                f = field_of[k[1]]
                rel.append((rep_by[k]["load"][f] / main_by[k]["load"][f], k,
                            rep_by[k]["instance"], main_by[k]["instance"]))
        dev = [abs(r - 1) for r, *_ in rel]
        print(f"  {len(rel)} cells, mean |diff| {100 * st.mean(dev):.2f}%, median {100 * st.median(dev):.2f}%, "
              f"max {100 * max(dev):.2f}% at {max(rel, key=lambda x: abs(x[0] - 1))[1]}")
        print(f"  pairs by instance: { {(a, b) for *_, a, b in rel} }")
        for r, k, *_ in sorted(rel, key=lambda x: -abs(x[0] - 1))[:5]:
            print(f"    {k}: {r:.4f}")
        # Arm ratios within one round on the replica against the same ratio on the main data.
        print("  arm ratios, replica vs main (same round):")
        for exp, wl, cc, a, b, field in pairs:
            for r in range(3):
                ka, kb = (r, exp, wl, cc, a), (r, exp, wl, cc, b)
                if ka in rep_by and kb in rep_by and ka in main_by and kb in main_by:
                    x = rep_by[ka]["load"][field] / rep_by[kb]["load"][field]
                    y = main_by[ka]["load"][field] / main_by[kb]["load"][field]
                    print(f"    r{r} {exp} {wl:5s} c{cc:<2d} {a}/{b}: replica {x:.3f} "
                          f"({rep_by[ka]['instance']}), main {y:.3f} ({main_by[ka]['instance']}/{main_by[kb]['instance']})")

    # Output identity between arms in the measured runs (first work unit of each cell).
    print("\nMeasured-run output identity (first unit, round 0)")
    first = {(c["exp"], c["workload"], c["concurrency"], c["arm"]): c["first_unit_tokens"]
             for c in d["cells"] if c["round"] == 0}
    for (exp, wl, conc, arm), toks in sorted(first.items()):
        base_arm = {"E2a": "noshare", "E2b": "cb0"}[exp]
        if arm == base_arm:
            continue
        other = first.get((exp, wl, conc, base_arm))
        if other is None:
            continue
        eq = sum(a == b for a, b in zip(toks, other))
        print(f"  {exp} {wl:5s} c{conc:<2d} {arm} vs {base_arm}: {eq}/{len(toks)} requests identical")


if __name__ == "__main__":
    main(sys.argv[1])
