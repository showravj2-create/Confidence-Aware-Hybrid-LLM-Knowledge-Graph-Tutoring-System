# Gemini-only baseline (pilot)

This is a small pilot script for the BEA 2026 propositional-logic proof-state data.
It sends each selected record's givens, intermediate statements/rules, conclusion,
and candidate student step to Gemini. It does **not** send the local KG label or
preferred step in the prompt.

## Privacy and cost

- Uses the Gemini API key from the `GEMINI_API_KEY` environment variable.
- Do not paste the key into source code or commit it to Git.
- Start with `--limit 10`; do not run all 516 until the prompt and outputs are reviewed.
- Standard API free-tier availability and quotas are account/project dependent. Check
  Google AI Studio before running. Avoid enabling paid billing if you require zero cost.
- Gemini free-tier data handling may allow Google to use submitted content to improve
  products; the included dataset is the paper's research data, but review Google's terms.

## Setup (Windows PowerShell)

```powershell
python -m pip install -U google-genai
$env:GEMINI_API_KEY = Read-Host "Paste your Gemini API key"
python .\local_verifier\run_gemini_baseline.py --limit 10
```

To run the next ten records:

```powershell
python .\local_verifier\run_gemini_baseline.py --start 10 --limit 10
```

To choose a different model available to your project:

```powershell
python .\local_verifier\run_gemini_baseline.py --limit 10 --model gemini-3.8-flash
```

Results are saved under `local_verifier/gemini_results/` as CSV and JSONL.
The CSV includes provisional labels from `local_kg_verifier.py` for comparison.
These are not ground-truth labels until the local verifier has been validated against
the authors' original implementation. Model-reported confidence is self-reported,
not calibrated probability.
