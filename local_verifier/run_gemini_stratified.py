"""Stratified Gemini pilot: 10 optimal, 10 valid alternatives, 10 synthetic negatives.
KG labels are provisional. Negative candidates are generated from expressions in the
same problem's proposition graph that are not derivable from the current proof state.
"""
from __future__ import annotations
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
from google import genai
from local_kg_verifier import (load_prestate, load_problem_graph,
    classify_candidate, closure_and_depths)

MODEL_DEFAULT = "gemini-3.8-flash"


def prompt_for(record, candidate):
    inter = record.get('Intermediates', {}) or {}
    known = [f"Given: {x}" for x in record.get('Givens', [])]
    for i, expr in enumerate(inter.get('Expressions', [])):
        rule = inter.get('Rules', [])[i] if i < len(inter.get('Rules', [])) else 'rule not specified'
        known.append(f"Derived: {expr} ({rule})")
    return f'''You are evaluating one student's proposed next step in a propositional-logic proof.
Use only the proof information below. Do not assume a step is wrong just because it is not shortest.
Problem: {record.get('currentProblem')}
Known statements:\n{chr(10).join(known) if known else 'None'}
Conclusion to prove: {record.get('Conclusion')}
Student's proposed next step: {candidate}

Choose exactly one label:
- optimal: logically valid and on a shortest/preferred route toward the conclusion.
- valid_alternative: logically valid and derivable from the known statements, but not the preferred next step.
- incorrect: not justified from the current known statements under the problem's inference rules.
- already_known: the candidate is already known and adds no new information.
- uncertain: insufficient information.
Return only JSON: {{"label":"optimal|valid_alternative|incorrect|already_known|uncertain", "confidence":0, "reason":"brief explanation"}}.
Confidence is an integer from 0 to 100.'''


def parse_response(text):
    text=(text or '').strip(); text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I)
    try: obj=json.loads(text)
    except json.JSONDecodeError:
        m=re.search(r'\{.*\}', text, re.S)
        if not m: raise ValueError(f'No JSON in response: {text[:300]}')
        obj=json.loads(m.group())
    label=str(obj.get('label','uncertain')).lower().strip()
    if label not in {'optimal','valid_alternative','incorrect','already_known','uncertain'}: label='uncertain'
    try: conf=max(0,min(100,int(obj.get('confidence',0))))
    except Exception: conf=0
    return label, conf, str(obj.get('reason',''))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--per-class', type=int, default=10)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--model', default=MODEL_DEFAULT)
    ap.add_argument('--delay', type=float, default=2.0)
    args=ap.parse_args()
    if not os.getenv('GEMINI_API_KEY'): sys.exit('GEMINI_API_KEY is not set in this PowerShell session.')
    repo=args.repo.resolve(); records, skipped=load_prestate(repo/'Data'/'cleaned_data'/'preState.jsonl')
    graphs=load_problem_graph(repo/'Data'/'props')
    pools={'optimal':[], 'valid_alternative':[], 'incorrect':[]}
    for r in records:
        pid=str(r['currentProblem']); graph=graphs[pid]
        known=list(r.get('Givens',[]))+list((r.get('Intermediates',{}) or {}).get('Expressions',[]))
        target=str(r.get('Conclusion','')); original=str(r.get('sAssertion',''))
        kg=classify_candidate(graph,known,target,original)
        if kg['classification'].startswith('optimal'):
            pools['optimal'].append((r,original,'source_candidate',kg))
        elif kg['classification']=='valid-alternative':
            pools['valid_alternative'].append((r,original,'source_candidate',kg))
        # For negative class, synthesize a candidate from this problem graph that is
        # not in the closure of the current known statements.
        discovered,_,_=closure_and_depths(graph,known)
        negatives=[expr for expr in graph.keys() if expr not in discovered and expr not in set(known)]
        if negatives:
            # deterministic candidate selection per record
            neg=negatives[(int(r.get('id',0))*17) % len(negatives)]
            negkg=classify_candidate(graph,known,target,neg)
            if negkg['classification']=='incorrect':
                pools['incorrect'].append((r,neg,'synthetic_graph_expression',negkg))
    rng=random.Random(args.seed); selected=[]
    for label in ('optimal','valid_alternative','incorrect'):
        pool=pools[label]
        if len(pool)<args.per_class:
            sys.exit(f'Not enough {label} examples: found {len(pool)}, need {args.per_class}.')
        selected.extend((label,x) for x in rng.sample(pool,args.per_class))
    # Shuffle class order so requests aren't grouped by label.
    rng.shuffle(selected)
    client=genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    out=repo/'local_verifier'/'gemini_results'; out.mkdir(parents=True,exist_ok=True)
    stem=f"gemini_{args.model.replace('/','_')}_stratified{len(selected)}_seed{args.seed}"
    csvpath=out/(stem+'.csv'); rawpath=out/(stem+'.jsonl')
    fields=['record_id','problem','sample_category','candidate_source','candidate','gemini_label','gemini_confidence','gemini_reason','kg_label_provisional']
    rows=[]
    with rawpath.open('w',encoding='utf-8') as raw:
        for i,(expected,item) in enumerate(selected,1):
            r,candidate,source,kg=item
            print(f'[{i}/{len(selected)}] Record {r.get("id")} ({expected}) ...',flush=True)
            raw_text=''
            try:
                response=client.models.generate_content(model=args.model,contents=prompt_for(r,candidate),config={'temperature':0,'response_mime_type':'application/json'})
                raw_text=response.text or ''; label,conf,reason=parse_response(raw_text)
            except Exception as e:
                label,conf,reason='api_error',0,f'{type(e).__name__}: {e}'
                print('  ERROR:',reason,flush=True)
            row={'record_id':r.get('id'),'problem':r.get('currentProblem'),'sample_category':expected,'candidate_source':source,'candidate':candidate,'gemini_label':label,'gemini_confidence':conf,'gemini_reason':reason,'kg_label_provisional':kg['classification']}
            rows.append(row); raw.write(json.dumps({'row':row,'raw_response':raw_text},ensure_ascii=False)+'\n'); raw.flush()
            print(f'  Gemini: {label} ({conf}%) | provisional category: {expected}',flush=True)
            if i<len(selected) and args.delay>0: time.sleep(args.delay)
    with csvpath.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print('\nSaved CSV:',csvpath); print('Saved raw responses:',rawpath)
    print('Sample composition: 10 optimal, 10 valid alternatives, 10 synthetic incorrect (unless --per-class changed).')
    print('Caution: all KG labels are provisional; synthetic negatives are graph-unreachable, not human-annotated gold labels.')

if __name__=='__main__': main()
