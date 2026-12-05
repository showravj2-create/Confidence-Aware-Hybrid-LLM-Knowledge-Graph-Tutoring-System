"""Run a small Gemini-only baseline on BEA 2026 proof-state records.

Usage (PowerShell):
  $env:GEMINI_API_KEY = Read-Host "Gemini API key"
  python .\\local_verifier\\run_gemini_baseline.py --limit 10

This script does NOT send the KG label or preferred step to Gemini.
The local KG labels are provisional until validated against the authors' implementation.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from google import genai
from local_kg_verifier import load_prestate, load_problem_graph, classify_candidate

MODEL_DEFAULT = "gemini-3.8-flash"


def make_prompt(record: dict) -> str:
    givens = record.get("Givens", [])
    intermediates = record.get("Intermediates", {}) or {}
    expressions = intermediates.get("Expressions", [])
    rules = intermediates.get("Rules", [])
    known = [f"Given: {x}" for x in givens]
    for i, expression in enumerate(expressions):
        rule = rules[i] if i < len(rules) else "rule not specified"
        known.append(f"Derived: {expression} ({rule})")
    known_text = "\n".join(known) if known else "None listed"
    return f"""You are evaluating one student's proposed next step in a propositional-logic proof.
Classify the candidate using ONLY the proof information below.

Problem: {record.get('currentProblem')}
Known statements:
{known_text}
Conclusion to prove: {record.get('Conclusion')}
Student's proposed next step: {record.get('sAssertion')}

Choose exactly one label:
- optimal: a logically valid next step that is on a shortest/preferred route toward the conclusion.
- valid_alternative: logically valid and derivable from the current known statements, but not the preferred next step.
- incorrect: not logically justified from the current known statements under standard propositional inference rules.
- already_known: the candidate is already among the known statements, so it adds no new information.
- uncertain: the information is insufficient for a reliable decision.

Do not assume that a step is incorrect merely because it is not the shortest route. Do not invent missing premises.
Return ONLY valid JSON with these keys:
{{"label":"optimal|valid_alternative|incorrect|already_known|uncertain", "confidence":0, "reason":"brief explanation"}}
Confidence must be an integer from 0 to 100 representing your confidence in the label."""


def parse_json(text: str) -> dict:
    text = (text or "").strip()
    # Handle an occasional fenced JSON response.
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError(f"Model did not return JSON: {text[:500]}")
        value = json.loads(match.group(0))
    label = str(value.get("label", "uncertain")).strip().lower()
    allowed = {"optimal", "valid_alternative", "incorrect", "already_known", "uncertain"}
    if label not in allowed:
        label = "uncertain"
    try:
        confidence = max(0, min(100, int(value.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0
    return {"label": label, "confidence": confidence,
            "reason": str(value.get("reason", ""))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--start", type=int, default=0, help="Zero-based starting record offset")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between requests")
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set. Set it in this PowerShell session first.")

    repo = args.repo.resolve()
    records, skipped = load_prestate(repo / "Data" / "cleaned_data" / "preState.jsonl")
    graphs = load_problem_graph(repo / "Data" / "props")
    selected = records[args.start: args.start + args.limit]
    if not selected:
        sys.exit("No records selected. Check --start and --limit.")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    out_dir = repo / "local_verifier" / "gemini_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"gemini_{args.model.replace('/', '_')}_start{args.start}_n{len(selected)}.csv"
    out_jsonl = out_dir / f"gemini_raw_start{args.start}_n{len(selected)}.jsonl"

    fields = ["id", "problem", "candidate", "gemini_label", "gemini_confidence",
              "gemini_reason", "kg_label_provisional", "kg_preferred_step", "raw_response"]
    rows = []
    with out_jsonl.open("w", encoding="utf-8") as raw_file:
        for index, record in enumerate(selected, start=1):
            problem = str(record["currentProblem"])
            known = list(record.get("Givens", [])) + list((record.get("Intermediates", {}) or {}).get("Expressions", []))
            candidate = str(record.get("sAssertion", ""))
            kg = classify_candidate(graphs[problem], known, str(record.get("Conclusion", "")), candidate)
            print(f"[{index}/{len(selected)}] Record {record.get('id')} ...", flush=True)
            raw_response = ""
            try:
                response = client.models.generate_content(
                    model=args.model,
                    contents=make_prompt(record),
                    config={"temperature": 0, "response_mime_type": "application/json"},
                )
                raw_response = response.text or ""
                parsed = parse_json(raw_response)
            except Exception as exc:
                parsed = {"label": "api_error", "confidence": 0,
                          "reason": f"{type(exc).__name__}: {exc}"}
                print(f"  Request failed: {parsed['reason']}", flush=True)
            row = {
                "id": record.get("id"), "problem": problem, "candidate": candidate,
                "gemini_label": parsed["label"], "gemini_confidence": parsed["confidence"],
                "gemini_reason": parsed["reason"],
                "kg_label_provisional": kg["classification"],
                "kg_preferred_step": kg["preferred_next_step"],
                "raw_response": raw_response,
            }
            rows.append(row)
            raw_file.write(json.dumps({"record_id": record.get("id"), "response": raw_response,
                                      "parsed": parsed}, ensure_ascii=False) + "\n")
            raw_file.flush()
            print(f"  Gemini: {parsed['label']} ({parsed['confidence']}%) | KG (provisional): {kg['classification']}", flush=True)
            if index < len(selected) and args.delay > 0:
                time.sleep(args.delay)

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV: {out_csv}")
    print(f"Saved raw responses: {out_jsonl}")
    print(f"Loaded {len(records)} proof states; skipped {skipped} non-data lines.")
    print("Reminder: KG comparison labels are provisional, not validated gold labels.")

if __name__ == "__main__":
    main()
