"""M5 exact accounting and descriptive report. No M4 pooling or inferential claims."""
from __future__ import annotations
from collections import Counter
import json
import statistics
import ast
from pathlib import Path
import numpy as np
from fixed_common import BASE,EXPERIMENT,REPO,SUITE,WORK,read,write,sha,verify_sources
from formal_campaign_v2_full import ROOT,PREP,CONFIG,AMENDMENT,verify_config,ledger,billing_totals
from formal_campaign_v2 import source_files
from formal_outputs import verify_tree
from analyze_fixed_pilot import counts,stats,percent
from verify_upstream import audit


def failure_category(record):
    text=' '.join(record.get('errors',{}).values())
    if record.get('terminal_failure'):return record['terminal_failure']
    if 'Mapped API is frozen' in text:return 'fixed_target_api_reselection_rejected'
    if 'Numeric padding cannot express' in text:return 'non_equivalent_padding_proposal_rejected'
    if 'Input descriptor must use' in text:return 'frozen_input_descriptor_rejected'
    if 'SourceContractError' in text:return 'other_frozen_semantics_rejected'
    if not record['pair_exec']:return 'execution_or_argument_failure'
    if any(r.get('reason')=='output_structure_mismatch' for r in record.get('oracle',{}).values()):return 'output_structure_mismatch'
    if any(r.get('reason')=='shape' for r in record.get('oracle',{}).values()):return 'output_shape_mismatch'
    if any(r.get('reason')=='dtype' for r in record.get('oracle',{}).values()):return 'output_dtype_mismatch'
    return 'numerical_mismatch'


def main():
    config=verify_config();assert read(ROOT/'coverage_completed.json')['all_match']
    checks={};runs=[];cases=[];requests=[];failures=[];trees=0;leaves=0;attempts=0
    scope_denoms=read(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json')['correct_static_denominators']
    denominators={g:{'lines':sum(r['executable_lines'] for r in rows),'branch_exits':sum(r['branch_exits'] for r in rows)} for g,rows in scope_denoms.items()}
    checks['preflight_196_pass']=read(PREP/'acceptance.json')['passed']
    checks['source_contract_9_pass']=read(PREP/'contract_acceptance.json')['passed']
    checks['coverage_smoke_36_pass']=read(PREP/'coverage_acceptance.json')['passed']
    checks['formal_protocol_hash']=read(PREP/'protocol_lock.json')['config_sha256']==sha(CONFIG)
    checks['exact_10_runs_each_method']=len(list(ROOT.glob('rep_*/completed.json')))==20
    for rep,order in enumerate(config['method_order'],1):
        for method in order:
            folder=ROOT/f'rep_{rep:02d}_{method}';done=read(folder/'completed.json');resources=done['resources']
            rows=[read(folder/file) for file in done['terminal_files']]
            checks[f'{rep}_{method}_fixed_45_order']=len(rows)==45 and [r['case_id'] for r in rows]==config['case_ids']
            checks[f'{rep}_{method}_clean_process']=resources['clean_shutdown'] and resources['exit_code']==0
            checks[f'{rep}_{method}_CPU_includes_startup']=resources['worker_process_cpu_seconds']>=resources['worker_startup_cpu_seconds']>0 and resources['controller_process_cpu_seconds']>=0
            ready=read(folder/'ready.json')
            checks[f'{rep}_{method}_no_jittor_or_environment']=not ready['jittor_imported'] and not ready['missing_environment_imported']
            replay=read(folder/'coverage_replay/replay_verification.json')
            checks[f'{rep}_{method}_full_tree_replay']=replay['all_match'] and replay['coverage_report_exists']
            cost={**resources,'llm_requests':0,'known_prompt_tokens':0,'known_completion_tokens':0,'known_total_tokens':0,
                  'unknown_usage_requests':0,'request_wait_seconds':0.,'accounted_tokens':0,'request_errors':0,
                  'attempts':0,'attempt_cpu_seconds':0.,'attempt_wall_seconds':0.,'stage_wall_seconds':{}}
            for row in rows:
                cases.append(row)
                checks[f'{rep}_{method}_{row["case_id"]}_terminal']=row['rep']==rep and row['method']==method and row['initial']['case_id']==row['case_id'] and row['final']['case_id']==row['case_id']
                checks[f'{rep}_{method}_{row["case_id"]}_request_cap']=len(row['llm_response_files'])<=3
                for job_id in row['attempt_job_ids']:
                    result=read(folder/(job_id+'.result.json'));attempts+=1;cost['attempts']+=1
                    cost['attempt_cpu_seconds']+=result.get('cpu_seconds') or 0;cost['attempt_wall_seconds']+=result.get('wall_seconds') or 0
                    for stage,values in result.get('stages',{}).items():cost['stage_wall_seconds'][stage]=cost['stage_wall_seconds'].get(stage,0)+values['wall_seconds']
                    archive_path=folder/(job_id+'.outputs.npz')
                    if archive_path.exists():
                        checks[f'{rep}_{method}_{job_id}_archive_hash']=sha(archive_path)==result['output_archive_sha256']
                        with np.load(archive_path,allow_pickle=False) as archive:
                            valid=True
                            for framework in ['tf','pt']:
                                if framework+'_output' in result:
                                    trees+=1;valid &= verify_tree(result[framework+'_output'],archive)
                            leaves+=len(archive.files)
                        checks[f'{rep}_{method}_{job_id}_all_array_leaves']=bool(valid)
                for response_file in row['llm_response_files']:
                    record=read(folder/response_file);requests.append({'rep':rep,'method':method,'case_id':row['case_id'],'file':str((folder/response_file).relative_to(BASE)),**record})
                    cost['llm_requests']+=1;cost['request_wait_seconds']+=record['wall_seconds'];cost['accounted_tokens']+=record['accounted_tokens']
                    if record.get('usage') is None:cost['unknown_usage_requests']+=1
                    else:
                        for output,input_key in [('known_prompt_tokens','prompt_tokens'),('known_completion_tokens','completion_tokens'),('known_total_tokens','total_tokens')]:cost[output]+=record['usage'].get(input_key,0)
                    cost['request_errors']+=bool(record.get('error'))
                if not row['final']['reference_match']:
                    failures.append({'rep':rep,'method':method,'case_id':row['case_id'],'seed_id':row['seed_id'],'operator':row['operator'],
                                     'category':failure_category(row['final']),'errors':row['final'].get('errors'),
                                     'oracle':row['final'].get('oracle'),'terminal_operation':row['final'].get('llm_terminal_operation'),
                                     'evidence':str((folder/(row['case_id']+'.terminal.json')).relative_to(BASE))})
            coverage=read(folder/'coverage_replay/coverage_summary.json')
            for view,groups in coverage['views'].items():
                for group,value in groups.items():
                    checks[f'{rep}_{method}_{view}_{group}_coverage_denominator']=all(value[k]==v for k,v in denominators[group].items())
            cost['known_tokens_public_list_estimate_CNY']=cost['known_prompt_tokens']*.8/1000000+cost['known_completion_tokens']*2/1000000
            cost['list_price_note']='Beijing non-thinking input<=128k original public prices only; not invoice, excludes unknown usage and discounts'
            runs.append({'rep':rep,'method':method,'initial':counts(rows,'initial'),'final':counts(rows,'final'),'cost':cost,'coverage':coverage['views']})
    state=ledger()
    checks['all_900_terminal_rows']=len(cases)==900
    checks['all_saved_attempts_replayed']=attempts==read(ROOT/'coverage_completed.json')['attempts']
    checks['requests_reconciled']=len(requests)==state['requests']==len(list(ROOT.glob('rep_*/*.request.json')))
    checks['request_budget']=len(requests)<=config['limits']['campaign_requests']
    checks['token_budget']=state['accounted_tokens']<=config['limits']['campaign_accounted_tokens']
    checks['all_received_responses_match_dated_model']=all(r['model']==config['model']['id'] for r in requests if 'response' in r)
    checks['all_request_attempts_pin_dated_model']=all(r['requested_model']==config['model']['id'] for r in requests)
    previous=config['superseded_campaign_cost']
    billing=billing_totals();amendment=config['accounting_amendment'];censored=amendment['old_V2_budget_censored_group_cost']
    checks['combined_request_budget_includes_all_costs']=billing['requests']<=amendment['combined_request_cap']
    checks['combined_token_budget_includes_all_costs']=billing['accounted_tokens']<=amendment['new_combined_token_cap']
    checks['no_provider_requests_added_by_coverage']=billing==read(ROOT/'performance_completed.json')['total_billing_ledger']
    checks['copied_runs_not_charged_twice']=all(state[k]+previous[k]+censored[k]==billing[k] for k in state)
    checks['no_campaign_budget_censored_cases_in_valid_cohort']=all(r['final'].get('terminal_failure')!='campaign_request_or_token_budget' for r in cases)
    origin=read(ROOT/'retained_origins.json')
    checks['all_uncensored_groups_retained']=origin['all_uncensored_groups_retained'] and amendment['retained_paired_groups']==list(range(1,8))
    for row in origin['origins']:
        folder=ROOT/f'rep_{row["rep"]:02d}_{row["method"]}';record=read(folder/'origin.json')
        checks[f'origin_{row["rep"]}_{row["method"]}_hash']=sha(folder/'origin.json')==row['origin_sha256'] and all(sha(folder/name)==h for name,h in record['file_sha256'].items())
    checks['no_m4_rows_in_formal']=all(r['method'] in ['craft','gandalf'] and 1<=r['rep']<=10 for r in cases)
    checks['gandalf_working_unchanged']=verify_sources()['all_hashes_match']
    native=read(BASE/'patches/manifest.json')['all_working_file_hashes']
    checks['no_new_gandalf_files']=set(native)=={p.relative_to(WORK).as_posix() for p in WORK.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    checks['original_github_408_hashes']=sum(r['downloaded_file_count'] for r in audit(False,False))==408
    for snapshot in [EXPERIMENT/'inputs/snapshot_20261104',BASE/'inputs/snapshot_20261105']:
        manifest=read(snapshot/'manifest.json')
        checks[snapshot.name+'_original_craft_unchanged']=all(sha(REPO/r['original'])==r['sha256'] for r in manifest['files'] if 'original' in r)
        checks[snapshot.name+'_snapshot_unchanged']=all(sha(snapshot/r['path'])==r['sha256'] for r in manifest['files'])
    checks['fixed_suite_lock_unchanged']=sha(SUITE/'lock.json')==config['suite_lock_sha256'] and all(sha(SUITE/p)==h for p,h in read(SUITE/'lock.json')['files'].items())
    checks['no_root_coverage_created']=not (REPO/'.coverage').exists()
    checks['formal_locked_code_unchanged']=all(sha(BASE/'tools'/n)==h for n,h in config['auxiliary_sha256'].items())
    checks['active_scripts_parse']=all(ast.parse((BASE/'tools'/n).read_text('utf-8')) is not None for n in source_files()+['formal_campaign_v2_full.py','analyze_formal_campaign_full.py'])
    by_pair={(r['rep'],r['case_id'],r['method']):r for r in cases};paired=[];paired_counts=Counter()
    checks['unique_method_run_task_keys']=len(by_pair)==900
    for rep in range(1,11):
        for case_id in config['case_ids']:
            c=by_pair[(rep,case_id,'craft')];g=by_pair[(rep,case_id,'gandalf')]
            ok_c=c['final']['reference_match'];ok_g=g['final']['reference_match']
            outcome='both_success' if ok_c and ok_g else 'craft_only' if ok_c else 'gandalf_only' if ok_g else 'both_failure'
            paired_counts[outcome]+=1
            paired.append({'rep':rep,'case_id':case_id,'seed_id':c['seed_id'],'same_source_seed':c['seed_id']==g['seed_id'],
                           'operator':c['operator'],'craft_success':ok_c,'gandalf_success':ok_g,'outcome':outcome})
    checks['450_pairs_same_frozen_seed']=len(paired)==450 and all(r['same_source_seed'] for r in paired)
    methods={}
    for label,method,stage,view in [('craft_initial','craft','initial','initial_attempts'),('craft_repaired','craft','final','all_attempts'),('gandalf_component','gandalf','final','all_attempts')]:
        chosen=[r for r in runs if r['method']==method];rows=[r for r in cases if r['method']==method]
        methods[label]={'pooled_counts':counts(rows,stage),'per_run':[{'rep':r['rep'],**r[stage]} for r in chosen],
                        'coverage_per_run':[{'rep':r['rep'],**r['coverage'][view]} for r in chosen]}
        if stage=='final':
            methods[label]['cost']={k:stats([r['cost'][k] for r in chosen]) for k in ['suite_wall_seconds','startup_seconds','worker_process_cpu_seconds','controller_process_cpu_seconds','worker_peak_working_set_os_bytes','worker_peak_rss_sampled_bytes','request_wait_seconds','llm_requests','known_total_tokens']}
    summary={'kind':'M5_V2_formal_source_locked_target_oracle_component_comparison','N_per_run':45,'operators':23,'independent_process_runs_per_method':10,
             'method_runs':20,'terminal_rows':len(cases),'framework_attempts':attempts,'persisted_output_trees':trees,'persisted_array_leaves':leaves,
             'ledger':state,'model':config['model'],'methods':methods,'runs':runs,'failure_categories':dict(Counter(r['method']+':'+r['category'] for r in failures)),
             'coverage_denominators':denominators,'checks':checks,'all_checks_pass':all(checks.values()),
             'known_tokens_public_list_estimate_CNY':sum(r['cost']['known_tokens_public_list_estimate_CNY'] for r in runs),
             'scope':'45 frozen stateless single-operator FP32 CPU tasks; existing target API mappings; native Gandalf components, not original RL/search',
             'statistics_scope':'descriptive only; identical frozen tasks replayed, initial/final share lineage; no 900-independent-samples significance claim',
             'M4_results_pooled':False,'V1_results_pooled':False,'superseded_V1_cost':previous,'budget_censored_V2_group_cost':censored,
             'total_billing_ledger':billing,'accounting_amendment_sha256':sha(AMENDMENT),
             'combined_V1_V2_requests':billing['requests'],
             'combined_V1_V2_accounted_tokens':billing['accounted_tokens'],
             'paired_reference_outcomes':dict(paired_counts),'hardware':read(PREP/'hardware.json'),'M6_inferential_analysis_completed':False}
    write(ROOT/'case_results.json',cases);write(ROOT/'paired_outcomes.json',paired);write(ROOT/'failure_catalog.json',failures);write(ROOT/'summary.json',summary)
    write(ROOT/'integrity.json',{'passed':all(checks.values()),'checks':checks,'output_trees':trees,'array_leaves':leaves,'framework_attempts':attempts,
                               'protocol_sha256':sha(CONFIG),'auxiliary_sha256':config['auxiliary_sha256'],'summary_sha256':sha(ROOT/'summary.json')})
    if not summary['all_checks_pass']:raise RuntimeError([k for k,v in checks.items() if not v])
    names={'craft_initial':'CRAFT初始','craft_repaired':'CRAFT修复后','gandalf_component':'Gandalf TF/PT组件'}
    lines=['# M5 V2：完整处理机会的TF→PyTorch正式固定集合对照','',
      '旧M4与M5 V1目标门禁误拒合法池化表示，已撤出主效果排名；原始记录和费用保留。V2在修正测量规则并验收后对双方全量重跑，原45条输入、目标API映射、数值容差和Gandalf源码不变。', '',
      '原V2费用保护阈值另使第8–10组缺少修复机会。按资源终态、独立于数值成绩，保留全部未截断的1–7组（含40/45低值），对所有受截断整组重跑双方；不拼接计时、不按效果择优。外层保护改为300万保守记账，模型/提示词/单任务上限/评分和SUT代码不变。详见 [费用保护修订](M5_ACCOUNTING_AMENDMENT_20261107.md)。', '',
      '已完成45条任务/23类算子，每方法10次独立进程，共20次方法运行、900条终态。输入沿用在PT效果运行前冻结的全部45条合格任务，M4试运行数据没有并入正式重复。',
      '',f"本机记录：{summary['hardware']['cpu_name']}，{summary['hardware']['physical_cores']}核/{summary['hardware']['logical_processors']}线程，内存约{summary['hardware']['ram_total_bytes']/1024**3:.1f}GiB；TF intra/inter-op及OMP环境设为1，未单独固定PyTorch inter-op池。CPU执行，不绑定亲和性。Python/框架版本及库源码范围沿用环境快照与固定文件哈希。",
      '',f"请求模型固定为`{config['model']['id']}`，temperature=0.1、非思考、最多2048输出tokens；请求/错误/usage均保留。修订和源码锁见 [V2预注册](M5_PREREGISTRATION_V2_20261107.md) 与 [V2协议](../configs/formal_protocol_v2_20261107.json)。源锁不预判目标参数对错，目标数值错误保留为不一致。",'',
      '| 方法 | 成对构造 | 成对执行 | 条件数值一致 | 全流程参考数值成功 |','| --- | ---: | ---: | ---: | ---: |']
    for label,value in methods.items():
        c=value['pooled_counts'];lines.append(f"| {names[label]} | {c['N_construct']}/{c['N']} ({percent(c['construction_rate'])}) | {c['N_pair_exec']}/{c['N']} ({percent(c['paired_execution_rate'])}) | {c['N_pair_match']}/{c['N_comparable']} ({percent(c['conditional_numerical_agreement'])}) | {c['N_reference_match']}/{c['N']} ({percent(c['end_to_end_numerical_rate'])}) |")
    lines+=['','以上为十轮合计，分母每方法450。每轮45条、逐API宏平均及终态在summary.json/case_results.json。返回结构、dtype、shape或数值不同均保留不一致；所有构造/执行/门禁/模型失败保留固定N。CRAFT初始与最终不是独立样本，900条是重复任务的终态数。','',
            f"按同一rep/task配对：两者均数值成功{paired_counts['both_success']}次，仅CRAFT成功{paired_counts['craft_only']}次，仅Gandalf成功{paired_counts['gandalf_only']}次，两者均失败{paired_counts['both_failure']}次。逐对记录见paired_outcomes.json；这是描述性计数，不据450个重复配对直接做独立样本显著性宣称。",'',
            '## 每轮原值','', '| 轮次 | CRAFT初始执行/数值 | CRAFT最终执行/数值 | Gandalf执行/数值 |','| --- | ---: | ---: | ---: |']
    for rep in range(1,11):
        c=next(r for r in runs if r['rep']==rep and r['method']=='craft');g=next(r for r in runs if r['rep']==rep and r['method']=='gandalf')
        lines.append(f"| {rep} | {c['initial']['N_pair_exec']}/45；{c['initial']['N_reference_match']}/45 | {c['final']['N_pair_exec']}/45；{c['final']['N_reference_match']}/45 | {g['final']['N_pair_exec']}/45；{g['final']['N_reference_match']}/45 |")
    lines+=['','## 覆盖与成本','',
            f"覆盖另开20次进程重放{attempts}次实际尝试，零新增模型请求；状态、错误及所有输出树指纹一致。归档持久化{trees}棵输出树、{leaves}个数组叶子，包括values/indices，并逐文件复核。",'',
            '| 方法 | TF命中行均值（范围） | Keras命中行均值（范围） | PT命中行均值（范围） |','| --- | ---: | ---: | ---: |']
    for label,value in methods.items():
        cells=[]
        for group in ['tensorflow','keras','pytorch']:
            values=[r[group]['covered_lines'] for r in value['coverage_per_run']]
            cells.append(f'{statistics.mean(values):.1f} ({min(values)}–{max(values)}) / {denominators[group]["lines"]}')
        lines.append('| '+names[label]+' | '+' | '.join(cells)+' |')
    lines+=['','28文件的Python范围和哈希未改变，TF/Keras/PT分开，分支与构造/执行/有效成对视图均保存。这里报告每轮命中行统计，不将十轮命中数相加冒充独立行并集。Gandalf的Keras/nn.Module包装与CRAFT函数式调用路径不同；不能把包装覆盖直接解释成完整内核测试优势。C++/CUDA未测。','',
            '| 方法 | 每轮wall秒均值（范围，含启动） | worker CPU秒均值（含启动） | 控制器CPU秒均值 | OS峰值工作集MiB均值 |',
            '| --- | ---: | ---: | ---: | ---: |']
    for label in ['craft_repaired','gandalf_component']:
        c=methods[label]['cost'];wall=c['suite_wall_seconds']
        lines.append(f"| {names[label]} | {wall['mean']:.2f} ({wall['min']:.2f}–{wall['max']:.2f}) | {c['worker_process_cpu_seconds']['mean']:.3f} | {c['controller_process_cpu_seconds']['mean']:.3f} | {c['worker_peak_working_set_os_bytes']['mean']/1024**2:.1f} |")
    lines+=['',f"正式实验真实请求{state['requests']}次，已知tokens {state['known_tokens']}，usage缺失{state['unknown_usage_requests']}次；含缺失usage保守预留的记账量为{state['accounted_tokens']}，未超冻结预算。模型等待计入wall，所有重试/失败也计成本。",'',
            f"按[官方公开标价](https://help.aliyun.com/zh/model-studio/qwen-plus)的北京区非思考、输入≤128k档估算，已知tokens约{summary['known_tokens_public_list_estimate_CNY']:.4f}元；它不是实际账单，未计优惠/免费额度，缺失usage费用另有不确定性。准备阶段极短模型可用性请求单列，不计入方法结果；usage保存在model_probe.json。",'',
            'CRAFT初始未另开完整性能campaign，不单报一个虚构的初始整套wall。worker CPU覆盖启动到停止检查点，控制器CPU为该轮区间，RSS分别保存周期采样值与Windows的worker峰值工作集。桌面环境的墙钟成本含外部调度噪声，十轮顺序已平衡。','',
            '## 失败范围与结论边界','',
            '- 当前固定目标映射保留torch.max，模型提出torch.amax时归类为“固定目标API重选被拒绝”，不混称模型不会推导等价API。源语义门禁与纯参数/执行错误在failure_catalog.json分开。',
            '- 同一池化输入允许canonical或native形状描述，绑定同一冻结数组并经原CRAFT helper传输一次。只有源/实际输入/API/状态改变会被门禁拒绝；目标参数正确性按共同参考测量，不使用错误的padding静态规则代替执行。',
            '- SAME池化差异继续作为原生转换组件症状；未经框架层最小复现与根因审查，不记作新的TF/PT缺陷。',
            '- Gandalf代码始终来自已核验GitHub工作副本，原408文件、353文件兼容副本、CRAFT源快照及输入锁均复核；本轮没有CNNEnvironment、DQN搜索或自写MR。',
            '- 结果回答固定映射、单算子、FP32、CPU任务上的组件流程表现。完整Gandalf搜索、允许API重选的CRAFT扩展、有权重/训练任务需单设协议，不从本表外推。',
            '- 本报告完成M5的数据运行与描述性对账。M6再做按运行/API层级的区间、覆盖增长曲线、正式论文表图和失败审查；本轮没有进行显著性宣称。','',
            f"最终完整性核验{len(checks)}项通过。有效数据和证据在`results/fixed_formal_v2_full_20261107/`；`summary.json`为主表与各轮原值，`case_results.json`为900条逐任务终态，`failure_catalog.json`为失败分类，`integrity.json`为对账。"]
    lines += ['',f"另列废弃测量开销：V1共{previous['requests']}次请求、{previous['known_tokens']}个已知tokens、{previous['unknown_usage_requests']}次usage未知，记账{previous['accounted_tokens']}。原V2被预算截断的第8–10组另有{censored['requests']}次旧请求、{censored['known_tokens']}个已知tokens、{censored['unknown_usage_requests']}次usage未知。有效主队列与以上开销合计请求{billing['requests']}次、已知{billing['known_tokens']} tokens、usage未知{billing['unknown_usage_requests']}次、保守记账{billing['accounted_tokens']}，未超1,350次/修订300万上限。1–7组副本没有重复计费。",'',
              '有效数据在`results/fixed_formal_v2_full_20261107/`。原V2受2m阈值条件的900条终态及budget_censoring.json仍在`results/fixed_formal_v2_20261107/`；旧错误门禁批次在`results/fixed_formal_20261106/`，均不替换有效主表。']
    (BASE/'docs/M5_FORMAL_REPORT_FINAL_20261107.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(ROOT/'completed.json',{'milestone':'M5','protocol_version':2,'method_runs':20,'terminal_rows':900,'checks_passed':len(checks),'summary_sha256':sha(ROOT/'summary.json')})
    print(json.dumps({'milestone':'M5','runs':20,'terminal_rows':900,'attempts':attempts,'requests':state['requests'],'known_tokens':state['known_tokens'],'checks_passed':len(checks)}),flush=True)


if __name__=='__main__':main()
