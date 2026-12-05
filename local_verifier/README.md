# Local KG verifier (first prototype)

This prototype reads the original BEA 2026 proposition CSV files and `preState.jsonl`.
It does not need Neo4j, API keys, or third-party Python packages.

## Run on Windows PowerShell

From the extracted `BEA_2026-main` folder:

```powershell
python .\local_verifier\local_kg_verifier.py --limit 12
```

Verify one record:

```powershell
python .\local_verifier\local_kg_verifier.py --id 1
```

Test a different candidate step for record 1:

```powershell
python .\local_verifier\local_kg_verifier.py --id 1 --candidate "J"
```

Evaluate all 516 records and write `local_verifier/baseline_verification.csv`:

```powershell
python .\local_verifier\local_kg_verifier.py --all
```

## Important interpretation note

The script uses the repository's proposition derivations and breadth-first forward chaining.
It labels the first step on the selected BFS derivation path as `optimal (local BFS path)`;
other derivable next expressions are `valid-alternative`. This is a transparent local
baseline, not yet a claim of exact reproduction of every Neo4j ordering or every paper
annotation. We will validate it against the authors' evaluation outputs before using it
for research claims.

## Full-dataset consistency check (prototype)

On the supplied 516 records, the current prototype returns:
- 352 selected-path steps
- 162 derivable alternatives
- 2 already-known candidates
- 0 unsupported candidates

Records 156 and 479 have `sAssertion` already present in their `Intermediates` list. The verifier now labels these as `already-known (not a new step)` rather than incorrectly calling them unsupported. This is a prototype-level consistency check, not a reproduction of the paper's full Neo4j pipeline or reported model results.
