"""Select a navigable Graphify view for Obsidian without copying every symbol.

The complete graph remains at graphify-out/graph.json. This generated slice
contains top-level code nodes and the core operational classes only.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "graphify-out" / "graph.json"
TARGET = ROOT / "graphify-out" / "obsidian-graph.json"
CORE_CLASSES = {
    "TrainingPipeline",
    "TrainingPipelineV2",
    "InferenceEngine",
    "OperationalPipeline",
    "SpatialProcessingEngine",
    "GeometryMetricsEngine",
    "PolygonQualityEngine",
    "ExportEngine",
    "ReportingEngine",
    "PredictionVectorizerV2",
}


def main() -> None:
    graph = json.loads(SOURCE.read_text(encoding="utf-8"))
    nodes = [
        node for node in graph["nodes"]
        if node.get("file_type") == "code"
        and (node.get("source_location") == "L1" or node.get("label") in CORE_CLASSES)
    ]
    ids = {node["id"] for node in nodes}
    edge_key = "edges" if "edges" in graph else "links"
    edges = [
        edge for edge in graph[edge_key]
        if edge.get("source") in ids and edge.get("target") in ids
    ]
    subset = {**graph, "nodes": nodes, edge_key: edges, "hyperedges": []}
    TARGET.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{TARGET}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    main()
