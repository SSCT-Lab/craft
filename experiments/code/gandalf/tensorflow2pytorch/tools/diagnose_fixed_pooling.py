"""Post-run read-only evidence from saved outputs and upstream source; not a converter."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from fixed_common import BASE, SUITE, WORK, read, write, sha


def main():
    campaign=BASE/'results/fixed_pilot_20261106'; suite=read(SUITE/'manifest.json')
    evidence=[]
    for task in suite['tasks']:
        if task['case_id'] not in read(campaign/'plan.json')['case_ids'] or task['group']!='pooling': continue
        output_file=campaign/'rep_01_gandalf'/(task['case_id']+'_a0.outputs.npz')
        with np.load(output_file) as output, np.load(SUITE/task['arrays_file']) as data:
            tf_out=output['tf_output']; pt_out=output['pt_output']; x=data['input']
        different=~np.isclose(tf_out,pt_out,atol=1e-5,rtol=1e-5)
        if not different.any(): continue
        coordinate=tuple(int(v) for v in np.argwhere(different)[0])
        kernel=task['gandalf_params']['pool_size']; stride=task['gandalf_params']['stride']
        total=[max((math.ceil(n/s)-1)*s+k-n,0) for n,k,s in zip(x.shape[1:-1],kernel,stride)]
        starts=[out*s-pad//2 for out,s,pad in zip(coordinate[1:-1],stride,total)]
        # Inspect the frozen source window at one observed differing coordinate. This is an
        # independent oracle diagnostic, never used to build or change a Gandalf program.
        slices=tuple(slice(max(0,start),min(n,start+k)) for start,k,n in zip(starts,kernel,x.shape[1:-1]))
        window=x[(coordinate[0],*slices,coordinate[-1])]
        tf_value=float(tf_out[coordinate]); pt_value=float(pt_out[coordinate])
        source_stat=float(window.mean() if task['abstract_op'].startswith('Avg') else window.max())
        hypothesis='explicit_zero_padding_changes_average_divisor' if task['abstract_op'].startswith('Avg') else 'explicit_zero_padding_overrides_negative_maximum'
        evidence.append({'case_id':task['case_id'],'operator':task['abstract_op'],'seed_id':task['seed_id'],
                         'output_coordinate':list(coordinate),'tf_value':tf_value,'pt_value':pt_value,
                         'source_window_values':window.tolist(),'source_window_statistic':source_stat,
                         'source_statistic_matches_tf':bool(np.isclose(source_stat,tf_value,atol=1e-5,rtol=1e-5)),
                         'kernel_volume':math.prod(kernel),'valid_source_values':int(window.size),'total_same_padding':total,
                         'zero_padded_average_prediction':float(window.sum()/math.prod(kernel)) if task['abstract_op'].startswith('Avg') else None,
                         'hypothesis':hypothesis,'classification':'upstream_conversion_component_semantics_not_verified_framework_bug',
                         'output_evidence':str(output_file.relative_to(BASE))})
    sources=['src/configuration/support/torch_expansion/same_pad2d.py','src/interpreter/interpreter/ops/avg_pool2d.py','src/interpreter/interpreter/ops/max_pool2d.py']
    report={'kind':'posthoc_read_only_saved_output_diagnosis','new_framework_runs':0,'new_llm_requests':0,
            'native_sources':[{'path':p,'sha256':sha(WORK/p)} for p in sources],'examples':evidence,
            'observation':'Upstream SamePadding2d calls F.pad without value, i.e. explicit zero padding. AvgPool2d uses the original default count_include_pad. No upstream code changed.'}
    write(campaign/'pooling_diagnosis.json',report)
    print({'pooling_symptoms_explained':len(evidence),'all_source_window_checks_match':all(e['source_statistic_matches_tf'] for e in evidence)})


if __name__=='__main__':main()
