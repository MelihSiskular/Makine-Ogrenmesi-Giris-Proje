"""Degree-preserving random graph control via directed edge swaps.

Same N/E, each node's in/out degrees, and same signed edge strengths on outgoing
edges. Randomizes topology while avoiding duplicate directed edges/self-loops.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def randomize(graph, seed=42, attempts_multiplier=20):
    edges = [dict(edge) for edge in graph["edges"]]
    rng = np.random.default_rng(seed)
    used = {(e["pre"], e["post"]) for e in edges}
    if len(used) != len(edges):
        raise ValueError("Duplicate edges supplied: aggregate identical pairs first")
    swaps = 0
    ecount=len(edges)
    for _ in range(attempts_multiplier*ecount):
        i,j = rng.choice(ecount,size=2,replace=False)
        a,b=edges[i]["pre"],edges[i]["post"]
        c,d=edges[j]["pre"],edges[j]["post"]
        new1,new2=(a,d),(c,b)
        if a==c or b==d or a==d or c==b or new1 in used or new2 in used:
            continue
        used.remove((a,b));used.remove((c,d))
        used.add(new1);used.add(new2)
        edges[i]["post"]=d
        edges[j]["post"]=b
        swaps+=1
    randomized = {"source": "RANDOM CONTROL (not biological)",
                  "selection": {"seed":seed, "same_nodes":True, "same_edges":True,
                                "degree_preserving":True,"accepted_swaps":swaps,
                                "randomization_attempts": attempts_multiplier*ecount},
                  "nodes": graph["nodes"], "edges":edges}
    return randomized


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", required=True, type=Path)
    p.add_argument("--out", default="output/random_control.json", type=Path)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    graph = json.loads(a.graph.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rand=randomize(graph,a.seed)
    a.out.write_text(json.dumps(rand, indent=2), encoding="utf-8")
    print(f"Control graph: {len(graph['nodes'])} nodes / {len(graph['edges'])} edges; {rand['selection']['accepted_swaps']} swaps -> {a.out}")

if __name__ == '__main__':
    main()
