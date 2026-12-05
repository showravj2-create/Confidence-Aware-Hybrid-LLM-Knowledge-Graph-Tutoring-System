"""Local, dependency-free KG verifier adapted from the BEA_2026 repository.

This reads the authors' Data/props CSVs and preState.jsonl; no Neo4j or LLM API
is required. It reproduces the repository's parent-set forward-chaining idea.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any

Derivation = Tuple[Tuple[str, ...], str]


def parse_cell(cell: str) -> Tuple[str, Tuple[str, ...], str]:
    """Parse one proposition CSV cell: expression;parents;rule."""
    parts = cell.split(";", 2)
    if len(parts) != 3:
        raise ValueError(f"Malformed proposition cell: {cell!r}")
    expression, parents_text, rule = (part.strip() for part in parts)
    if rule == "Given" or parents_text == "0":
        return expression, tuple(), "Given"
    # The original repository stores multiple parent expressions separated by '.'.
    parents = tuple(p.strip() for p in parents_text.split(".") if p.strip())
    return expression, parents, rule


def load_problem_graph(props_dir: Path) -> Dict[str, Dict[str, List[Derivation]]]:
    """Return {problem_id: {expression: [(parents, rule), ...]}}."""
    graphs: Dict[str, Dict[str, List[Derivation]]] = {}
    for csv_path in sorted(props_dir.glob("prop_*.csv")):
        problem_id = csv_path.stem.removeprefix("prop_")
        graph: Dict[str, List[Derivation]] = {}
        with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            for row in reader:
                for cell in row:
                    if not cell.strip():
                        continue
                    expression, parents, rule = parse_cell(cell)
                    if rule != "Given":
                        derivation = (parents, rule)
                        if derivation not in graph.setdefault(expression, []):
                            graph[expression].append(derivation)
                    else:
                        graph.setdefault(expression, [])
        graphs[problem_id] = graph
    return graphs


def closure_and_depths(graph: Dict[str, List[Derivation]], known: List[str]):
    """Forward-chain all expressions derivable from known statements."""
    discovered: Set[str] = set(known)
    depth: Dict[str, int] = {expr: 0 for expr in known}
    first_parent_route: Dict[str, Tuple[Tuple[str, ...], str]] = {}
    queue = deque(known)

    while queue:
        _current = queue.popleft()
        # Iterate expressions in CSV insertion order, matching the original KG traversal style.
        for expression, routes in graph.items():
            if expression in discovered:
                continue
            for parents, rule in routes:
                if parents and all(parent in discovered for parent in parents):
                    discovered.add(expression)
                    depth[expression] = 1 + max(depth.get(parent, 0) for parent in parents)
                    first_parent_route[expression] = (parents, rule)
                    queue.append(expression)
                    break
    return discovered, depth, first_parent_route


def shortest_path_first_step(graph: Dict[str, List[Derivation]], known: List[str], target: str):
    """Return the first new expression on a shortest derivation path to target.

    This mirrors the repository's breadth-first traversal at expression level.
    """
    discovered, depth, route = closure_and_depths(graph, known)
    if target not in discovered or target in known:
        return None, depth.get(target)

    # Reconstruct the chosen derivation tree backwards, then return its first new node.
    ordered: List[str] = []
    visited: Set[str] = set()

    def visit(expr: str):
        if expr in visited:
            return
        visited.add(expr)
        parents, _rule = route.get(expr, (tuple(), ""))
        for parent in parents:
            if parent not in known:
                visit(parent)
        ordered.append(expr)

    visit(target)
    new_steps = [expr for expr in ordered if expr not in known]
    return (new_steps[0] if new_steps else None), depth.get(target)


def classify_candidate(graph: Dict[str, List[Derivation]], known: List[str], target: str, candidate: str):
    candidate = candidate.strip()
    preferred_step, target_depth = shortest_path_first_step(graph, known, target)
    discovered, depths, _ = closure_and_depths(graph, known)
    known_set = set(known)
    already_known = candidate in known_set
    valid = candidate in discovered and not already_known

    # Some source records already contain sAssertion in Intermediates.
    # These are not incorrect derivations; they are duplicate/already-known
    # candidates and must be kept separate from genuinely unsupported steps.
    if already_known:
        label = "already-known (not a new step)"
    elif candidate == preferred_step:
        label = "optimal (local BFS path)"
    elif valid:
        label = "valid-alternative"
    else:
        label = "incorrect"

    return {
        "classification": label,
        "candidate": candidate,
        "preferred_next_step": preferred_step,
        "candidate_derivable": valid,
        "candidate_already_known": already_known,
        "candidate_depth": depths.get(candidate),
        "target_depth": target_depth,
    }


def load_prestate(path: Path):
    records = []
    skipped = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("//") or line.startswith("#"):
                skipped += 1
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: skipped malformed line {line_number}")
                skipped += 1
    return records, skipped


def main():
    parser = argparse.ArgumentParser(description="Run the BEA 2026 local KG verifier")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Path to the extracted BEA_2026-main repository")
    parser.add_argument("--limit", type=int, default=12, help="Number of preState records to display")
    parser.add_argument("--id", type=int, help="Verify one preState record by its id")
    parser.add_argument("--candidate", type=str, help="Override the record's sAssertion")
    parser.add_argument("--all", action="store_true", help="Evaluate all records and save CSV results")
    args = parser.parse_args()

    repo = args.repo.resolve()
    graphs = load_problem_graph(repo / "Data" / "props")
    records, skipped = load_prestate(repo / "Data" / "cleaned_data" / "preState.jsonl")
    print(f"Loaded {len(graphs)} problem graphs and {len(records)} proof states ({skipped} non-data lines skipped).")

    selected = records
    if args.id is not None:
        selected = [record for record in records if int(record.get("id", -1)) == args.id]
        if not selected:
            raise SystemExit(f"No preState record found with id={args.id}")
    elif not args.all:
        selected = records[:args.limit]

    results: List[Dict[str, Any]] = []
    for record in selected:
        problem_id = str(record["currentProblem"])
        graph = graphs[problem_id]
        known = list(record.get("Givens", [])) + list(record.get("Intermediates", {}).get("Expressions", []))
        candidate = args.candidate if args.candidate is not None and args.id is not None else record.get("sAssertion", "")
        result = classify_candidate(graph, known, record.get("Conclusion", ""), candidate)
        result.update({"id": record.get("id"), "problem": problem_id, "conclusion": record.get("Conclusion")})
        results.append(result)
        print("\n" + "-" * 72)
        print(f"Record {record.get('id')} | Problem {problem_id} | Conclusion: {record.get('Conclusion')}")
        print(f"Known statements: {len(known)} | Candidate: {candidate}")
        print(f"Preferred next step: {result['preferred_next_step']}")
        print(f"Classification: {result['classification']}")

    if args.all:
        out_path = repo / "local_verifier" / "baseline_verification.csv"
        fieldnames = ["id", "problem", "conclusion", "candidate", "preferred_next_step",
                      "classification", "candidate_derivable", "candidate_already_known",
                      "candidate_depth", "target_depth"]
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved {len(results)} results to: {out_path}")


if __name__ == "__main__":
    main()
