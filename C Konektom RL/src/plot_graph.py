"""Illustrate graph topology. Labels and title reflect biological vs test data."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx


def plot_graph(path, out):
    graph = json.loads(path.read_text(encoding="utf-8"))
    g = nx.DiGraph()
    for i, node in enumerate(graph["nodes"]):
        g.add_node(i, role=node["role"])
    for ed in graph["edges"]:
        g.add_edge(ed["pre"], ed["post"], syn=ed["synapses"], sign=ed["sign"])
    # Only strongest visible edges to avoid making a dense indecipherable plot.
    strongest = sorted(g.edges(data=True), key=lambda e: e[2]["syn"], reverse=True)[:300]
    keep = {x for a,b,_ in strongest for x in (a,b)}
    keep |= {n for n, d in g.nodes(data=True) if d["role"] != "other"}
    shown = g.subgraph(keep)
    pos = nx.spring_layout(shown, seed=7, iterations=80)
    colors = ["#e7a13c" if shown.nodes[n]["role"] != "other" else "#75a9bc" for n in shown.nodes]
    plt.figure(figsize=(11,7))
    nx.draw_networkx_nodes(shown,pos,node_size=50,node_color=colors,alpha=.95)
    nx.draw_networkx_edges(shown,pos,arrows=False,edge_color="#a1abb1",width=.55,alpha=.45)
    labels = {n:d["role"] for n,d in shown.nodes(data=True) if d["role"] != "other"}
    nx.draw_networkx_labels(shown,pos,labels=labels,font_size=8,font_weight="bold")
    title = "TEST / SYNTHETIC" if "TEST" in graph["source"] else graph["source"]
    plt.title(f"{title}\nN={g.number_of_nodes()}, E={g.number_of_edges()} | shown: strongest 300 edges", fontsize=12)
    plt.axis('off'); plt.tight_layout()
    out.parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(out,dpi=160,bbox_inches="tight")
    print("Saved",out)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--graph",required=True,type=Path)
    p.add_argument("--out",default="output/graph.png",type=Path)
    a=p.parse_args();plot_graph(a.graph,a.out)
