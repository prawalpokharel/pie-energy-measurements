"""Merge the H100 result files into one.

Instance A is the first run, which stopped after 32 cells. The resume ran
twice: B was preempted after 36 cells, and Modal retried it on C, which
finished 37 cells before it stopped too. The main data is A plus the more complete resume attempt (C). The
other attempt (B) is kept as `replica_cells` to show how much the same cell
moves between two H100 instances.

  python merge_h100.py OUT.json A=PARTIAL.json C=RESUME2.json --replica B=RESUME1.json
"""

import json
import sys


def load(spec):
    tag, path = spec.split("=", 1)
    return tag, path, json.load(open(path))


def info(d, path):
    return {"file": path, "gpu_name": d.get("gpu_name"), "bare_idle": d.get("bare_idle"),
            "server_idle": d.get("server_idle"), "n_cells": len(d["cells"]), "checks": d.get("checks")}


def main(argv):
    out_path, rest = argv[0], argv[1:]
    replica = []
    if "--replica" in rest:
        i = rest.index("--replica")
        replica, rest = [load(s) for s in rest[i + 1:]], rest[:i]
    main_parts = [load(s) for s in rest]
    base = main_parts[0][2]
    for _, _, d in main_parts + replica:
        assert d["build"] == base["build"] and d["model"] == base["model"]

    seen, cells = set(), []
    for tag, _, d in main_parts:
        for c in d["cells"]:
            key = (c["round"], c["exp"], c["workload"], c["arm"], c["concurrency"])
            assert key not in seen, key
            seen.add(key)
            cells.append({**c, "instance": tag})
    rep_cells = [{**c, "instance": tag} for tag, _, d in replica for c in d["cells"]]

    out = {**base, "mode": "full (merged " + "+".join(t for t, _, _ in main_parts) + ")",
           "cells": cells, "replica_cells": rep_cells,
           "errors": [e for _, _, d in main_parts + replica for e in d["errors"]],
           "instances": {tag: info(d, p) for tag, p, d in main_parts + replica},
           "replica_instances": [t for t, _, _ in replica]}
    out.pop("serve_log_tail", None)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"merged {len(cells)} cells, {len(rep_cells)} replica cells -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
