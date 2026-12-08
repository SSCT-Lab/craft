"""Verify final published S/P against cases, frozen assets, reviews, and archives."""
import csv
import json
from pathlib import Path

from baselines.fixed700 import ROOT, cohort
from baselines.fixed700_evidence import verify
from baselines.fixed700_review_finalize import collect
from experiments.code.shared.checkpoints import atomic_json, digest, load

report_dir=ROOT/'baselines/reports/fixed700'
_,cohort_rows=cohort(); ids={r['case_id'] for r in cohort_rows}
assert len(ids)==700
from baselines.output_policy_review import collect_effective
entries,finalized,progress=collect_effective('fixed700')
final_by_id={r['review_id']:r for r in finalized}
assert len(entries)==1218 and progress['unresolved']==0
assert all(r['count']==1218 for r in progress['reviewers'].values())
results={}; case_tables={}
for method in ['gandalf','dllens','mirrorfuzz']:
 dest=ROOT/f'experiments/craft_vs_{method}/pytorch2tensorflow/results'
 summary=load(dest/'summary.json');proof=load(dest/'verification.json');campaign=load(dest/'campaign.json')
 with (dest/'case_results.csv').open(encoding='utf-8-sig') as stream: rows=list(csv.DictReader(stream))
 assert len(rows)==700 and {r['case_id'] for r in rows}==ids
 assert summary['completed']==700 and summary['N']==700 and summary['intent_review_complete']
 assert sum(int(r['S']) for r in rows)==summary['S']
 assert sum(int(r['P']) for r in rows)==summary['P']
 assert sum(int(r['P_first']) for r in rows)==summary['P_first']
 for row in rows:
  assert 0<=int(row['P'])<=int(row['S'])<=1
  assert 0<=int(row['P_first'])<=int(row.get('S_first') or row['S'])<=1
  assert bool(int(row['P']))==(row['intent_label']=='preserved')
  assert bool(int(row['P_first']))==(row['intent_label_first']=='preserved')
 for row in rows:
  for suffix in ['', '_first']:
   if not int(row.get('S'+suffix) or row['S']): continue
   audit=final_by_id[row['review_id'+suffix]]
   assert audit['label']==row['intent_label'+suffix]
   assert audit['counts_as_preserved']==bool(int(row['P'+suffix]))
 assert not proof['P_pending'] and proof['numeric_diagnostic_is_P'] is False
 for name,expected in proof['files_sha256'].items():assert digest(dest/name)==expected,name
 for name,expected in campaign.get('assets',{}).items():assert digest(Path(name))==expected,name
 review=load(dest/'intent_review.json')
 assert review['provenance']==progress
 for stage,metrics in summary['intent_review_stages'].items():
  suffix='_first' if stage=='first' else ''
  selected=[r for r in rows if int(r.get('S'+suffix) or r['S'])]
  assert len(selected)==metrics['S']
  assert sum(int(r['P'+suffix]) for r in selected)==metrics['P']
  for label in ['preserved','changed','uncertain']:
   assert sum(r['intent_label'+suffix]==label for r in selected)==metrics['labels'].get(label,0)
 raw_manifest=load(dest/'evidence_manifest.json')
 for receipt in raw_manifest['files'].values():
  assert digest(Path(receipt['original_path']))==receipt['sha256'],receipt['original_path']
 archive=verify(dest/'evidence.tar.gz',dest/'evidence_manifest.json')
 if method=='dllens':
  allowed=load(report_dir/'source_scope_audit.json')['case_eligibility']
  projection=summary['official_discovery_scope_projection']
  for metric in ['S','S_first','P','P_first']:
   assert sum(int(r[metric]) for r in rows if allowed[r['case_id']])==projection[metric]
 case_tables[method]={r['case_id']:r for r in rows}
 results[method]={'N':700,'S':summary['S'],'P':summary['P'],'P_first':summary['P_first'],
                  'review_stages':summary['intent_review_stages'],'raw_archive':archive}
comparison=load(report_dir/'comparison.json')
assert comparison['new_P_reviews_complete'] and not comparison['strict_common_total_budget_verified']
assert not comparison['ranking_available'] and not comparison['historical_P_reaudited_under_new_protocol']
for row in comparison['rows']:
 if row.get('source'):assert digest(ROOT/row['source'])==row['source_sha256']
 if row.get('P') is not None:assert row['P_over_N']==row['P']/row['N'] and row['P_over_S']==row['P']/row['S']
with (report_dir/'case_comparison.csv').open(encoding='utf-8-sig') as stream:matrix=list(csv.DictReader(stream))
assert len(matrix)==700 and {r['case_id'] for r in matrix}==ids
for row in matrix:
 for method,table in case_tables.items():
  for flag in ['S','P','P_first']:
   assert row[method+'_fixed_source_adaptation_'+flag]==table[row['case_id']][flag]
bundle=report_dir/'intent_reviews/evidence_bundle'
review_archive=verify(bundle/'evidence.tar.gz',bundle/'evidence_manifest.json')
result={'all_checks_passed':True,'source_N':700,'unique_reviewed_programs':1218,
        'independent_review_records_per_reviewer':1218,'methods':results,
        'review_evidence_archive':review_archive,'comparison_rows':len(comparison['rows']),
        'strict_ranking_claimed':False,'raw_generation_evidence_modified':False}
atomic_json(report_dir/'final_verification.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
