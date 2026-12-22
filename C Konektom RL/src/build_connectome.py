"""Build a bounded, real FlyWire motor-related subgraph from official Codex CSVs.

Not a biological simulation or a trained parking controller. It prepares the
observed neuronal connectivity as a trainable graph topology.
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

MOTOR_TYPES = ("DNa01", "DNa02", "DNp09", "MDN")
KNOWN_SIGNS = {"ACH": 1, "GABA": -1, "GLUT": -1}


def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def find_motor_cells(data_dir):
    types_file = data_dir / "consolidated_cell_types.csv.gz"
    if not types_file.exists():
        raise FileNotFoundError(f"Missing: {types_file}")
    by_type = defaultdict(list)
    for row in read_rows(types_file):
        t = (row.get("primary_type") or "").strip().lower()
        for target in MOTOR_TYPES:
            if t == target.lower():
                by_type[target].append(str(row["root_id"]).strip())
    if any(not by_type[t] for t in MOTOR_TYPES):
        missing = [t for t in MOTOR_TYPES if not by_type[t]]
        raise ValueError(
            "Some motor types were not found in consolidated_cell_types.csv.gz: "
            + ", ".join(missing)
            + ". Check dataset version/cell-type naming; do not substitute similar names."
        )
    return by_type


def scan_incoming(data_file, posts, excluded, min_syn):
    """Aggregate selected incoming connections over all neuropils."""
    counts = defaultdict(int)
    for row in read_rows(data_file):
        pre, post = row["pre_root_id"], row["post_root_id"]
        if post in posts and pre not in excluded and pre != post:
            counts[(pre, post)] += int(row["syn_count"])
    return {key: strength for key, strength in counts.items() if strength >= min_syn}


def assemble_graph(data_dir, max_neurons=256, one_per_seed=12, min_syn=5):
    if max_neurons < 16:
        raise ValueError("--max-neurons should be at least 16")
    by_type = find_motor_cells(data_dir)
    seeds = {n for group in by_type.values() for n in group}
    if len(seeds) >= max_neurons:
        raise ValueError(f"Motor seeds ({len(seeds)}) do not fit node cap ({max_neurons}).")
    conn_file = data_dir / "connections.csv.gz"
    if not conn_file.exists():
        raise FileNotFoundError(f"Missing: {conn_file}")
    print("Motor types:", {k: len(v) for k, v in by_type.items()})
    print("Pass 1/3: selecting strong one-hop presynaptic partners")
    direct = scan_incoming(conn_file, seeds, seeds, min_syn)
    # Fairly include upstream partners of every motor output.
    ranked = defaultdict(list)
    for (pre, post), strength in direct.items():
        ranked[post].append((strength, pre))
    one_hop = set()
    for post in sorted(seeds):
        one_hop.update(pre for strength, pre in sorted(ranked[post], reverse=True)[:one_per_seed])
    one_hop -= seeds
    # If the cap was exceeded, choose most strongly connected partners globally.
    cap = max_neurons - len(seeds)
    if len(one_hop) > cap:
        strength = Counter()
        for (pre, _post), n in direct.items():
            if pre in one_hop:
                strength[pre] += n
        one_hop = set(n for n, _ in strength.most_common(cap))
    print(f"  motor seeds={len(seeds)}, one-hop={len(one_hop)}")
    print("Pass 2/3: selecting strong two-hop presynaptic partners")
    two_incoming = scan_incoming(conn_file, one_hop, one_hop | seeds, min_syn)
    two_scores = Counter()
    for (pre, _post), n in two_incoming.items():
        two_scores[pre] += n
    cap = max_neurons - len(seeds) - len(one_hop)
    second_hop = set(node for node, score in two_scores.most_common(cap))
    selected = seeds | one_hop | second_hop
    print(f"  two-hop={len(second_hop)}, selected total={len(selected)}")
    print("Pass 3/3: extracting actual directed connections among selected cells")
    # One cell-pair can appear multiple times (one row per neuropil).
    # Aggregate each pair and use the neurotransmitter with most synapses.
    pairs = defaultdict(lambda: {"syn": 0, "nt": Counter()})
    for row in read_rows(conn_file):
        pre, post = row["pre_root_id"], row["post_root_id"]
        if pre in selected and post in selected and pre != post:
            n = int(row["syn_count"])
            pairs[(pre, post)]["syn"] += n
            pairs[(pre, post)]["nt"][(row.get("nt_type") or "").upper().strip()] += n
    ids = sorted(selected)
    id_to_index = {id_: idx for idx, id_ in enumerate(ids)}
    edges = []
    missing_nt = 0
    for (pre, post), record in pairs.items():
        if record["syn"] < min_syn:
            continue
        nt = record["nt"].most_common(1)[0][0]
        if nt not in KNOWN_SIGNS:
            missing_nt += 1
            continue  # avoid pretending that DA/SER/OCT have unambiguous signs
        edges.append({"pre": id_to_index[pre], "post": id_to_index[post],
                      "synapses": record["syn"], "nt": nt, "sign": KNOWN_SIGNS[nt]})
    edges.sort(key=lambda e: (e["pre"], e["post"]))
    side = {}
    for row in read_rows(data_dir / "classification.csv.gz"):
        if row["root_id"] in selected:
            side[row["root_id"]] = (row.get("side") or "").strip().lower()
    cell_to_type = {cell: t for t, cells in by_type.items() for cell in cells}
    nodes = [
        {"id": id_, "role": cell_to_type.get(id_, "other"), "side": side.get(id_, "")}
        for id_ in ids
    ]
    out = {"source": "FlyWire Codex FAFB v783 static export",
           "selection": {"direction": "upstream", "hops": 2,
                         "max_neurons": max_neurons, "one_per_seed": one_per_seed,
                         "min_synapses_per_pair": min_syn,
                         "pruned_to_limit": True},
           "nodes": nodes, "edges": edges}
    print("Node count:", len(nodes), "edge count:", len(edges))
    print("Skipped edges with ambiguous/unrecognized NT:", missing_nt)
    print("Synapse signs:", dict(Counter(e["sign"] for e in edges)))
    print("Motor laterality:", dict(Counter((n["role"], n["side"]) for n in nodes if n["role"] != "other")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="directory with three original .csv.gz files")
    ap.add_argument("--out", default="output/connectome.json", type=Path)
    ap.add_argument("--max-neurons", type=int, default=256)
    ap.add_argument("--one-per-seed", type=int, default=12)
    ap.add_argument("--min-synapses", type=int, default=5)
    args = ap.parse_args()
    out = assemble_graph(args.data, args.max_neurons, args.one_per_seed, args.min_synapses)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
