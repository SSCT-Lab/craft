"""Evidence exports/imports for the single-group failed-only retry.

Reuse the original evidence validator without its three-group task enumeration.
This tool reads actual terminal references; it assigns no semantic verdicts.
"""
import argparse,json
from pathlib import Path
from fix_common import ROOT,FULL,read,full,load_module
from intent import read_review_csv

class RetryReferences:
 GROUPS=('craft_fixed_v2',)
 def __getattr__(self,name):return getattr(full,name)
 def task_dir(self,run,index,group):
  assert group=='craft_fixed_v2'
  return Path(run)/'t'/f'{index:04d}'
 def collected(self,run,campaign):
  records=[];audits=[]
  for i in range(len(campaign['cases'])):
   task=self.task_dir(run,i,'craft_fixed_v2')
   if full.terminal_valid(task):
    t=read(task/'terminal.json');records.append(read(t['record_path']));audits.append(read(t['audit_path']))
  reviews=read_review_csv(Path(run)/'reviews.csv') if (Path(run)/'reviews.csv').is_file() else []
  return records,audits,reviews
 def collected_adjudications(self,run,campaign,audits):
  p=Path(run)/'adjudications.json'
  return read(p) if p.is_file() else []

exporter=load_module('_craft_retry_evidence_export',FULL/'code/export_review_batches.py')
exporter.runner=RetryReferences()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',default='r1')
 sub=p.add_subparsers(dest='action',required=True)
 e=sub.add_parser('export');e.add_argument('--batch-size',type=int,default=50)
 m=sub.add_parser('merge');m.add_argument('--decisions',required=True,type=Path);m.add_argument('--adjudication',action='store_true')
 a=p.parse_args();run=ROOT/'runs'/a.run_name
 if a.action=='export':
  r=exporter.export_batches(run,batch_size=a.batch_size)
  r={k:r[k] for k in ['snapshot_id','pending_executable_review_count','pending_source_case_count']}
 else:r=exporter.merge_reviews(run,a.decisions,adjudication=a.adjudication)
 print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__':main()
