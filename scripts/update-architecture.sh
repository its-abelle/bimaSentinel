#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."

export GRAPHIFY_NO_AUTO_REFRESH=1
graphify_version=graphifyy==0.9.129
architecture_workdir=$(mktemp -d)
trap 'rm -rf -- "$architecture_workdir"' EXIT
uv tool run --from "$graphify_version" graphify extract . --code-only --out "$architecture_workdir"

uv tool run --from "$graphify_version" python - "$architecture_workdir" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

from graphify.cluster import label_communities_by_hub
from networkx import node_link_graph

output = Path(sys.argv[1]) / "graphify-out"
graph = node_link_graph(json.loads((output / "graph.json").read_text()), edges="links")
communities = defaultdict(list)
for node, data in graph.nodes(data=True):
    communities[data["community"]].append(node)
labels = label_communities_by_hub(graph, dict(communities))
(output / ".graphify_labels.json").write_text(json.dumps(labels), encoding="utf-8")
PY

uv tool run --from "$graphify_version" graphify cluster-only . \
    --graph "$architecture_workdir/graphify-out/graph.json" --no-label

mkdir -p graphify-out
for artifact in graph.json graph.html GRAPH_REPORT.md; do
    cp -- "$architecture_workdir/graphify-out/$artifact" "graphify-out/$artifact"
done

.venv/bin/python - <<'PY'
from pathlib import Path

from graph import main as workflow

def mermaid(compiled):
    diagram = compiled.get_graph().draw_mermaid(with_styles=False).rstrip()
    return f"```mermaid\n{diagram}\n```\n"


domain_graphs = {
    "Vehicle": workflow.compiled_vehicle_intelligence,
    "Policy": workflow.compiled_policy_intelligence,
    "Customer history": workflow.compiled_customer_history,
    "Documents": workflow.compiled_document_intelligence,
    "Police report": workflow.compiled_police_report_verification,
    "Damage": workflow.compiled_damage_assessment,
    "Fraud": workflow.compiled_fraud_investigation,
}
sections = [
    "# Investigation workflow\n\n"
    "Generated from the compiled LangGraph workflow in `graph/main.py`. "
    "Risk assessment waits for all seven domain checks. Damage and fraud wait for vehicle intelligence.\n",
    mermaid(workflow.compiled_main),
    "## Domain agent workflows\n",
]
for label, compiled in domain_graphs.items():
    sections.append(f"<details>\n<summary>{label}</summary>\n\n{mermaid(compiled)}\n</details>\n")
Path("docs/investigation-workflow.md").write_text("\n".join(sections), encoding="utf-8")
PY
