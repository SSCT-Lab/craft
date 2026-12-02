"""Reconcile every frozen task and measured attempt into a traceable M4 pilot report."""
from __future__ import annotations
from collections import Counter, defaultdict
import ast
import json
import statistics
from pathlib import Path
from fixed_common import BASE, EXPERIMENT, REPO, SUITE, WORK, read, write, sha, digest, verify_sources
from verify_upstream import audit

CAMPAIGN=BASE/'results/fixed_pilot_20261106'


def rate(n,d): return n/d if d else None


def counts(rows,key):
    values=[r[key] for r in rows]; n=len(values)
    construct=sum(r['construct'] for r in values); execute=sum(r['pair_exec'] for r in values)
    pair=sum(r['pair_match'] for r in values); reference=sum(r['reference_match'] for r in values)
    operators={r['operator'] for r in rows}; reached={r['operator'] for r in rows if r[key].get('pt_exec')}
    by_api=defaultdict(list)
    for row in rows: by_api[row['seed_id'].split('::')[0]].append(row[key])
    return {'N':n,'N_construct':construct,'N_pair_exec':execute,'N_comparable':execute,'N_pair_match':pair,'N_reference_match':reference,
            'construction_rate':rate(construct,n),'paired_execution_rate':rate(execute,n),'conditional_execution_rate':rate(execute,construct),
            'conditional_numerical_agreement':rate(pair,execute),'common_reference_agreement':rate(reference,execute),
            'end_to_end_numerical_rate':rate(reference,n),'target_operator_reach':rate(len(reached),len(operators)),
            'target_operators_reached':len(reached),'frozen_target_operators':len(operators),
            'api_macro_execution':statistics.mean(rate(sum(v['pair_exec'] for v in group),len(group)) for group in by_api.values()),
            'api_macro_numerical':statistics.mean(rate(sum(v['reference_match'] for v in group),len(group)) for group in by_api.values())}


def stats(values):
    return {'mean':statistics.mean(values),'min':min(values),'max':max(values),'values':values}


def percent(value): return 'N/A' if value is None else f'{100*value:.2f}%'


def main():
    if (CAMPAIGN/'measurement_validity_notice.json').exists():
        raise SystemExit('M4 target-gate ranking withdrawn. Preserve historical data; use corrected M5 V2 protocol. See measurement_validity_notice.json.')
    if not read(CAMPAIGN/'coverage_completed.json')['all_replays_match']: raise ValueError('Replay failed')
    plan=read(CAMPAIGN/'plan.json'); suite=read(SUITE/'manifest.json'); tasks={t['case_id']:t for t in suite['tasks']}
    checks={}; reports=[]; all_cases=[]; all_requests=[]; failures=[]
    checks['plan_suite_lock']=plan['suite_manifest_sha256']==sha(SUITE/'manifest.json')
    checks['plan_scope_lock']=plan['scope_sha256']==sha(BASE/'configs/fixed_coverage_scope.json')
    lock=read(SUITE/'lock.json')
    checks['all_frozen_files_unchanged']=all(sha(SUITE/p)==h for p,h in lock['files'].items())
    checks['measurement_gate_passed']=read(BASE/'results/fixed_suite_preparation_20261106/measurement_acceptance.json')['passed'] and read(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json')['passed']
    verification=read(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json')['correct_static_denominators']
    expected_denominators={g:{'lines':sum(r['executable_lines'] for r in rows),'branch_exits':sum(r['branch_exits'] for r in rows)} for g,rows in verification.items()}
    for rep,order in enumerate(plan['method_order'],1):
        for method in order:
            folder=CAMPAIGN/f'rep_{rep:02d}_{method}'; completed=read(folder/'completed.json')
            rows=[read(folder/file) for file in completed['terminal_files']]
            checks[f'{rep}_{method}_fixed_denominator']=len(rows)==24 and [r['case_id'] for r in rows]==plan['case_ids']
            checks[f'{rep}_{method}_clean_exit']=completed['resources']['clean_shutdown'] and completed['resources']['exit_code']==0
            replay=read(folder/'coverage_replay/replay_verification.json')
            checks[f'{rep}_{method}_exact_replay']=replay['all_match'] and replay['coverage_report_exists']
            ready=read(folder/'ready.json')
            checks[f'{rep}_{method}_no_jittor_environment']=not ready['jittor_imported'] and not ready['missing_environment_imported']
            requests=[]; cpu=0.; attempt_wall=0.; stages=Counter(); request_wait=0.
            for row in rows:
                task=tasks[row['case_id']]
                all_cases.append({'rep':rep,'method':method,**row})
                for job_id in row['attempt_job_ids']:
                    attempt=read(folder/(job_id+'.result.json'))
                    cpu+=attempt.get('cpu_seconds') or 0; attempt_wall+=attempt.get('wall_seconds') or 0
                    for stage,value in attempt.get('stages',{}).items(): stages[stage]+=value['wall_seconds']
                for response in row['llm_response_files']:
                    response_record=read(folder/response); requests.append(response_record)
                    all_requests.append({'rep':rep,'method':method,'case_id':row['case_id'],'file':str((folder/response).relative_to(BASE)),**response_record})
                    request_wait+=response_record['wall_seconds']
                if not row['final']['reference_match']:
                    last=row['final']; error_text=' '.join(last.get('errors',{}).values())
                    category='semantic_contract_rejection' if 'SourceContractError' in error_text else 'execution_error' if not last['pair_exec'] else 'output_structure_mismatch' if any(v.get('reason')=='output_structure_mismatch' for v in last.get('oracle',{}).values()) else 'numerical_mismatch'
                    failures.append({'rep':rep,'method':method,'case_id':row['case_id'],'seed_id':row['seed_id'],'operator':row['operator'],
                                     'category':category,'errors':last.get('errors'),'oracle':last.get('oracle'),
                                     'terminal_operation':last.get('llm_terminal_operation'),'evidence':str((folder/(row['case_id']+'.terminal.json')).relative_to(BASE))})
            known=[r['usage'] for r in requests if isinstance(r.get('usage'),dict)]
            cost={**completed['resources'],'attempt_cpu_seconds_excluding_startup':cpu,'attempt_wall_seconds':attempt_wall,
                  'stages_wall_seconds':dict(stages),'llm_wait_seconds':request_wait,'llm_requests':len(requests),
                  'unknown_usage_requests':len(requests)-len(known),'prompt_tokens':sum(u.get('prompt_tokens',0) for u in known),
                  'completion_tokens':sum(u.get('completion_tokens',0) for u in known),'total_tokens':sum(u.get('total_tokens',0) for u in known),
                  'model_identifiers':sorted({r.get('model') for r in requests if r.get('model')}),
                  'transport_or_parse_errors':sum(bool(r.get('error')) for r in requests)}
            coverage=read(folder/'coverage_replay/coverage_summary.json')
            for view,groups in coverage['views'].items():
                for group,value in groups.items():
                    checks[f'{rep}_{method}_{view}_{group}_fixed_coverage_denominator']=all(value[k]==v for k,v in expected_denominators[group].items())
            reports.append({'rep':rep,'method':method,'initial':counts(rows,'initial'),'final':counts(rows,'final'),
                            'cost':cost,'coverage':coverage['views'],'attempts':sum(len(r['attempt_job_ids']) for r in rows)})
    methods={}
    for label,method,stage,view in [('craft_initial','craft','initial','initial_attempts'),('craft_repaired','craft','final','all_attempts'),('gandalf_component','gandalf','final','all_attempts')]:
        selected=[r for r in reports if r['method']==method]
        rows=[r for r in all_cases if r['method']==method]
        methods[label]={'pooled_counts':counts(rows,stage),
                        'per_run':[{ 'rep':r['rep'],**r[stage]} for r in selected],
                        'coverage_per_run':[{ 'rep':r['rep'],**r['coverage'][view]} for r in selected]}
        if stage=='final':
            methods[label]['cost']={key:stats([r['cost'][key] for r in selected]) for key in ['suite_wall_seconds','startup_seconds','peak_rss_bytes_sampled','attempt_cpu_seconds_excluding_startup','llm_wait_seconds','llm_requests','total_tokens']}
        else:
            methods[label]['cost_note']='Initial observations share the repaired run lineage; no separate full initial-only wall-time campaign was run.'
    provenance=audit(False,False)
    checks['original_github_408_files_intact']=sum(r['downloaded_file_count'] for r in provenance)==408
    working=verify_sources(); checks['gandalf_353_working_files_intact']=working['all_hashes_match']
    working_lock=read(BASE/'patches/manifest.json')['all_working_file_hashes']
    checks['no_new_gandalf_modules']=set(working_lock)=={p.relative_to(WORK).as_posix() for p in WORK.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for snapshot in [EXPERIMENT/'inputs/snapshot_20261104',BASE/'inputs/snapshot_20261105']:
        manifest=read(snapshot/'manifest.json')
        checks[snapshot.name+'_original_craft_intact']=all(sha(REPO/r['original'])==r['sha256'] for r in manifest['files'] if 'original' in r)
        checks[snapshot.name+'_frozen_craft_intact']=all(sha(snapshot/r['path'])==r['sha256'] for r in manifest['files'])
    active_tools=['fixed_common.py','fixed_contracts.py','fixed_craft.py','freeze_fixed_suite.py','prepare_fixed_measurement.py','verify_fixed_measurement.py','fixed_sut_worker.py','run_fixed_pilot.py','analyze_fixed_pilot.py','diagnose_fixed_pooling.py']
    checks['active_tools_parse']=all(ast.parse((BASE/'tools'/name).read_text('utf-8')) is not None for name in active_tools)
    checks['no_legacy_adapters_imported']=all(not any(isinstance(n,(ast.Import,ast.ImportFrom)) and 'adapters' in ast.unparse(n) for n in ast.walk(ast.parse((BASE/'tools'/name).read_text('utf-8')))) for name in active_tools)
    checks['all_144_terminal_rows_present']=len(all_cases)==144
    checks['real_requests_under_cap']=len(all_requests)<=216
    checks['static_coverage_temp_isolated']=not (REPO/'.coverage').exists() and (BASE/'results/fixed_suite_preparation_20261106/static_coverage_relocation.json').exists()
    summary={'kind':'M4_fixed_suite_component_pilot_not_full_gandalf_search','N_per_run':24,'operators_per_run':len({tasks[x]['abstract_op'] for x in plan['case_ids']}),
             'qualified_suite_N':45,'qualified_suite_operators':23,'independent_runs_per_method':3,'method_runs':6,
             'terminal_rows':len(all_cases),'saved_framework_attempts':sum(r['attempts'] for r in reports),
             'actual_llm_requests':len(all_requests),'known_total_tokens':sum((r.get('usage') or {}).get('total_tokens',0) for r in all_requests),
             'unknown_usage_requests':sum(r.get('usage') is None for r in all_requests),
             'reported_model_ids':sorted({r.get('model') for r in all_requests if r.get('model')}),
             'methods':methods,'runs':reports,'failure_categories':dict(Counter((r['method']+':'+r['category']) for r in failures)),
             'integrity_checks':checks,'all_checks_pass':all(checks.values()),'python_coverage_denominators':expected_denominators,
             'limitations':['Fixed single-operator stateless FP32 CPU suite; not full RL/search reproduction.',
                            'CRAFT uses unchanged frozen helpers/prompt plus explicit repair-only source-lock override; no arbitrary target code or output postprocessing.',
                            'Qwen response model identifier is an alias, not a verified immutable snapshot.',
                            'Three restarts replay identical inputs; no statistical-significance or unique-framework-bug claim.',
                            'Coverage is limited to 28 frozen Python files. Native C++/CUDA not measured; wrapper paths differ.',
                            'RSS is periodically sampled. CPU values sum attempts and exclude interpreter startup/controller CPU.',
                            'Array outputs are fingerprinted by dtype/shape/bytes. Structured-output failures record return type only; their elements were not persisted in the performance campaign.',
                            'The initial empty-data branch denominator metadata was supplemented with same-source static arc analysis; paths/hashes unchanged.',
                            'Archived interrupted network-sandbox run excluded; performance primary campaign restarted from fresh processes.']}
    write(CAMPAIGN/'summary.json',summary); write(CAMPAIGN/'case_results.json',all_cases); write(CAMPAIGN/'failure_catalog.json',failures)
    craft_cost=methods['craft_repaired']['cost']; gandalf_cost=methods['gandalf_component']['cost']
    multiplier=45*10/(24*3)
    budget={'status':'M4_calibrated_proposal_not_started_formal_campaign','source_pilot_summary':str((CAMPAIGN/'summary.json').relative_to(BASE)),
            'source_pilot_summary_sha256':sha(CAMPAIGN/'summary.json'),'proposed_cases_per_run':45,'proposed_repetitions_per_method':10,
            'source_suite_lock_sha256':sha(SUITE/'lock.json'),'case_ids':[t['case_id'] for t in suite['tasks']],
            'llm_requests_per_case_cap':3,'hard_request_cap':1350,'observed_density_projection':{
              'requests':len(all_requests)*multiplier,'tokens':summary['known_total_tokens']*multiplier,
              'craft_wall_seconds_including_startup':10*(craft_cost['startup_seconds']['mean']+(craft_cost['suite_wall_seconds']['mean']-craft_cost['startup_seconds']['mean'])*45/24),
              'gandalf_wall_seconds_including_startup':10*(gandalf_cost['startup_seconds']['mean']+(gandalf_cost['suite_wall_seconds']['mean']-gandalf_cost['startup_seconds']['mean'])*45/24)},
            'projection_is_not_a_guarantee_or_monetary_cost':True,'remaining_before_M5':['pin identifiable model/version and freeze provider settings',
              'decide whether the primary track retains fixed target API mapping; any API-reselection extension gets a separate protocol and both methods rerun',
              'freeze final request/time/token budgets with independent campaign paths','persist structured-output elements; record full startup/controller CPU if needed'],
            'execution_ready':False}
    write(BASE/'configs/formal_budget_calibration_20261106.json',budget)
    write(CAMPAIGN/'integrity.json',{'passed':all(checks.values()),'checks':checks,'sources':working,
                                  'auxiliary_files':{n:sha(BASE/'tools'/n) for n in active_tools},'suite_lock_sha256':sha(SUITE/'lock.json')})
    if not summary['all_checks_pass']: raise RuntimeError([k for k,v in checks.items() if not v])
    lines=['# M4：TF→PyTorch 固定集合三轮配对试运行','',
           f'已完成 24 条固定任务 × 两方法 × 3 次独立进程，共 144 条方法终态，覆盖 22 类算子。完整合格集合为 45 条/23 类；本轮只是已预先冻结的24条试运行，不把81/429当分母。', '',
           'Gandalf 对照使用上游现有 TF/PT 解释器与原生算子；没有使用或补写 CNNEnvironment、DQN 搜索、奖励或 MR。CRAFT 复用冻结的参数准备与提示词，追加“固定源、只修复、成功即停”约束；原始 CRAFT 测试项目和 Gandalf 工作副本均通过哈希复核。', '',
           '| 方法 | 成对构造 | 成对执行 | 条件数值一致 | 全流程参考数值成功 |', '| --- | ---: | ---: | ---: | ---: |']
    names={'craft_initial':'CRAFT 初始','craft_repaired':'CRAFT 修复后','gandalf_component':'Gandalf TF/PT组件'}
    for label,m in methods.items():
        c=m['pooled_counts']; lines.append(f"| {names[label]} | {c['N_construct']}/{c['N']} ({percent(c['construction_rate'])}) | {c['N_pair_exec']}/{c['N']} ({percent(c['paired_execution_rate'])}) | {c['N_pair_match']}/{c['N_comparable']} ({percent(c['conditional_numerical_agreement'])}) | {c['N_reference_match']}/{c['N']} ({percent(c['end_to_end_numerical_rate'])}) |")
    lines+=['','上表为三轮合计。相同任务跨轮重复，CRAFT初始/修复后共享谱系；不能把这些行当作独立任务做显著性推断。每轮原值与API宏平均保存在 summary.json。结构、shape、dtype不一致均留在可比失败数中，不因结果不同缩小分母。','','## 覆盖率（固定文件范围）','',
            '| 方法/轮次 | TensorFlow 行/分支 | Keras 行/分支 | PyTorch 行/分支 |','| --- | ---: | ---: | ---: |']
    for label,m in methods.items():
        for row in m['coverage_per_run']:
            cells=[]
            for group in ['tensorflow','keras','pytorch']:
                g=row[group]; cells.append(f"{g['covered_lines']}/{g['lines']}；{g['covered_branch_exits']}/{g['branch_exits']}")
            lines.append(f"| {names[label]} / {row['rep']} | "+' | '.join(cells)+' |')
    lines+=['','覆盖另开进程重放全部已保存尝试，零新增LLM请求；逐次检查构造/执行状态、错误及输出指纹一致。数组指纹覆盖dtype、shape和全部字节；结构化返回的失败记录只含类型，元素值未在性能campaign持久化，不声称这部分逐值重放验证。该类结果始终保留为不一致。主视图含所有尝试，原始数据库与有效成对/构造/执行视图均保留。TF/Keras/PT共28个文件；分支指branch exits。Python包装层路径差异会影响覆盖，不能据此推断C++/CUDA内核覆盖优势。', '',
            '## 实际成本（未插桩）','', '| 方法/轮次 | 全套wall秒（含启动） | 模型请求/总tokens | 模型等待秒 | 采样峰值RSS MiB |','| --- | ---: | ---: | ---: | ---: |']
    for row in reports:
        c=row['cost']; lines.append(f"| {names['craft_repaired' if row['method']=='craft' else 'gandalf_component']} / {row['rep']} | {c['suite_wall_seconds']:.2f} | {c['llm_requests']} / {c['total_tokens']} | {c['llm_wait_seconds']:.2f} | {c['peak_rss_bytes_sampled']/1024**2:.1f} |")
    lines += ['',f"本轮真实请求 {len(all_requests)} 次，已知总tokens {summary['known_total_tokens']}，unknown usage {summary['unknown_usage_requests']} 次。响应返回的模型标识为 {', '.join(summary['reported_model_ids'])}，仍是别名。未按未经核验的价格换算货币费用。CRAFT初始没有单独完整计时campaign，不能用修复后总耗时冒充初始耗时。阶段CPU已记录，不包含启动及控制进程CPU；RSS为周期采样值。",'',
              '## 失败解释与下一步','',
              '- CRAFT池化字符串padding、LeakyReLU参数名及reduce_max返回结构的情况可从原始错误/模型回复逐条复查。固定源门禁拒绝改变输入或SAME语义的提案；这类提案仍计入N和请求成本。',
              '- reduce_max的模型回复实际提出了torch.amax，但当前轨道冻结目标映射为torch.max。该限制继承原CRAFT外层映射解析路径，直接影响结果；本轮回答的是固定映射条件下的表现。允许模型重选API时应单设协议重新比较。',
              '- Gandalf的数值不一致首先作为转换组件症状，结合原生SamePadding和池化实现审查；不直接记为TensorFlow/PyTorch框架缺陷。',
              '- 保存的边界窗口支持两个组件根因：AvgPool2d边界只有6个有效值，TF按6个取平均，原生PT路径显式补零后按9个取平均；MaxPool2d的全负边界窗口被补入的0改变了最大值。逐值证据在pooling_diagnosis.json，不修改作者代码。',
              '- M5前固定正式模型版本标识、45条共同任务及10轮的请求/时间上限；首批最坏上限为45×10×3=1,350次请求。若按本轮每任务请求密度粗估，仅供预算，不保证费用或效果相同。',
              '- SAME池化和结构化输出需要单独制定双方都可用的表达范围；不得在已冻结主集合上事后只给一方加入人工实现。扩展表达能力应另设协议/消融，并对双方重新运行。',
              '- M6再做正式区间估计、按API分层的统计和论文表图；完整Gandalf搜索仍单列X1。', '',
              f"预算校准草案已保存为configs/formal_budget_calibration_20261106.json。按本轮任务密度粗投影，45条×10轮约{budget['observed_density_projection']['requests']:.1f}次请求、{budget['observed_density_projection']['tokens']:.0f} tokens，仅用于估算，正式模型/预算尚未冻结，也未启动M5。",'',
              '机器可读原始数据：`results/fixed_pilot_20261106/{summary,case_results,failure_catalog,integrity}.json`。每轮目录包含任务描述、模型请求/响应、输出NPZ、逐阶段结果、资源日志和覆盖重放数据库。', '',
              '工程记录：首次freeze的标量NumPy序列化失败产物单独归档；网络沙箱拦截的中断campaign也单独归档。覆盖配置最初的空数据分支数0已用同一源码的静态arc分析补充，更正依据在measurement_verification.json；固定文件集合和哈希未变。静态分析默认生成的根目录空.coverage已核验并移入实验结果目录，静态工具改为内存模式；原CRAFT源码哈希核验通过。']
    (BASE/'docs/M4_PILOT_REPORT_20261106.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(CAMPAIGN/'completed.json',{'milestone':'M4','checks_passed':len(checks),'summary_sha256':sha(CAMPAIGN/'summary.json'),'runs':6})
    print(json.dumps({k:summary[k] for k in ['N_per_run','operators_per_run','method_runs','terminal_rows','actual_llm_requests','known_total_tokens','all_checks_pass']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
