"""Publication figures/tables and candid M6 interpretation from saved analysis only."""
from __future__ import annotations
import os
from pathlib import Path
from m6_common import BASE, OUT, SOURCE, LABELS, NAMES, read, write, sha, text_file, markdown_table, inputs
os.environ['MPLCONFIGDIR'] = str(OUT / 'matplotlib_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = {'craft_initial':'#7C8794', 'craft_repaired':'#0072B2', 'gandalf_component':'#D55E00'}
CN = {'craft_initial':'CRAFT初始', 'craft_repaired':'CRAFT修复后', 'gandalf_component':'Gandalf TF/PT组件'}
SHORT = {'craft_initial':'CRAFT initial', 'craft_repaired':'CRAFT repaired', 'gandalf_component':'Gandalf components'}


def pct(x):
    return f'{100*x:.2f}%'


def ci(x, scale=100, digits=2):
    return f'{x["estimate"]*scale:.{digits}f} [{x["low"]*scale:.{digits}f}, {x["high"]*scale:.{digits}f}]'


def latex(headers, rows, caption, label):
    def escape(v):
        return str(v).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
    body = ['% Requires \\usepackage{booktabs,graphicx}; use table* for a full-width two-column float.', r'\begin{table}[t]', r'\centering',
            r'\caption{' + caption + '}', r'\label{' + label + '}', r'\small',
            r'\resizebox{\linewidth}{!}{%',
            r'\begin{tabular}{' + 'l' + 'r'*(len(headers)-1) + '}', r'\toprule',
            ' & '.join(escape(v) for v in headers) + r' \\', r'\midrule']
    body.extend(' & '.join(escape(v) for v in row) + r' \\' for row in rows)
    body += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table}']
    return '\n'.join(body)


def main():
    source, _, tasks = inputs()
    s = read(OUT/'statistics.json'); coverage = read(OUT/'coverage_curves.json')
    adjudication = read(OUT/'failure_adjudications.json'); controls = read(OUT/'native_controls.json')
    assert all(obj['all_checks_pass'] for obj in [s,coverage,adjudication,controls])
    tables = OUT/'summary_tables'; tables.mkdir(exist_ok=True)
    figures = OUT/'figures'; figures.mkdir(exist_ok=True)
    paper = OUT/'paper'; paper.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','svg.fonttype':'none','savefig.dpi':190,'axes.axisbelow':True})
    figure_manifest=[]
    def save(fig,name,caption):
        for suffix in ['png','svg']:
            path=figures/(name+'.'+suffix);fig.savefig(path,bbox_inches='tight',facecolor='white')
            figure_manifest.append({'file':str(path.relative_to(OUT)).replace('\\','/'),'sha256':sha(path),'caption':caption})
        plt.close(fig)
    # Every dot/interval uses a complete-run block, never 450 Bernoulli observations.
    fig,axes=plt.subplots(1,3,figsize=(12,3.9),sharey=True,layout='constrained')
    for ax,metric,title in zip(axes,['construction_rate','paired_execution_rate','end_to_end_numerical_rate'],['Paired construction','Paired execution','Reference success']):
        for index,label in enumerate(LABELS):
            v=s['methods'][label]['run_intervals'][metric];y=2-index;x=100*v['estimate']
            ax.errorbar(x,y,xerr=[[max(0,x-100*v['low'])],[max(0,100*v['high']-x)]],fmt='o',color=COLORS[label],capsize=4,markersize=7)
            ax.text(3,y+.18,f'{x:.2f}%  [{100*v["low"]:.2f}, {100*v["high"]:.2f}]',fontsize=9,color=COLORS[label])
        ax.set(xlim=(0,104),ylim=(-.45,2.65),xlabel='Rate (%)',title=title,yticks=[2,1,0])
        ax.grid(axis='x',color='#E2E5E8',linewidth=.6)
    axes[0].set_yticklabels([SHORT[label] for label in LABELS])
    fig.suptitle('Fixed 45-task suite: point estimates and 95% run-block intervals',fontsize=13)
    save(fig,'success_rates','Micro rates; percentile intervals over ten paired complete runs. Degenerate intervals reflect repeated fixed inputs.')
    # Heatmap includes all operators; all task counts are visible.
    ops=s['operators'];lookup={(r['method'],r['operator']):r for r in s['per_api']}
    matrix=np.array([[100*lookup[label,op]['end_to_end_numerical_rate'] for label in LABELS] for op in ops])
    fig,ax=plt.subplots(figsize=(8.3,10.5),layout='constrained')
    im=ax.imshow(matrix,aspect='auto',cmap='Blues',vmin=0,vmax=100)
    ax.set(xticks=np.arange(3),xticklabels=[SHORT[v] for v in LABELS],yticks=np.arange(len(ops)),
           yticklabels=[f'{op}  (n={lookup["craft_initial",op]["tasks"]})' for op in ops],title='Reference success by operator category (%)')
    for i in range(len(ops)):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>60 else '#172331',fontsize=9)
    ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,len(ops),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',bottom=False,left=False)
    fig.colorbar(im,ax=ax,shrink=.55,label='Reference success (%)')
    save(fig,'per_api_numerical','All 23 categories, equal-category interpretation; n is frozen tasks per run, each repeated ten times.')
    # Actual-order coverage growth; mean and range, not fabricated time trajectories.
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for column,group in enumerate(['tensorflow','keras','pytorch']):
        for row,field,ylabel in [(0,'covered_lines','Distinct lines'),(1,'covered_branch_exits','Branch exits')]:
            ax=axes[row,column]
            for label in LABELS:
                points=coverage['aggregate'][label];y=[p['groups'][group][field]['mean'] for p in points]
                low=[p['groups'][group][field]['min'] for p in points];high=[p['groups'][group][field]['max'] for p in points]
                ax.step(range(46),y,where='post',label=SHORT[label],color=COLORS[label],linestyle=':' if label=='craft_initial' else '-',linewidth=2 if label=='craft_initial' else 1.5)
                ax.fill_between(range(46),low,high,step='post',alpha=.12,color=COLORS[label])
            ax.set(xlim=(0,45),ylim=(0,None),xlabel='Completed frozen tasks',ylabel=ylabel)
            denom=coverage['aggregate']['craft_repaired'][-1]['groups'][group]
            if row==0:ax.set_title(f'{group.title()} ({denom["lines"]:,} lines)')
            else:ax.set_title(f'{denom["branch_exits"]:,} possible branch exits',fontsize=10)
            ax.grid(color='#E2E5E8',linewidth=.6)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('Coverage growth in the frozen task order: mean and run range',fontsize=13)
    save(fig,'coverage_growth','Fixed 28-file Python scope only. Lines and branch exits shown separately by library. C++/CUDA unmeasured.')
    # Processing wall is mostly provider waiting; report this explicitly.
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    cost_labels=['craft_repaired','gandalf_component'];names=[SHORT[v] for v in cost_labels]
    startup=np.array([s['cost'][v]['startup_seconds']['estimate'] for v in cost_labels])
    wait=np.array([s['cost'][v]['request_wait_seconds']['estimate'] for v in cost_labels])
    remaining=np.array([s['cost'][v]['remaining_elapsed_seconds_mean'] for v in cost_labels])
    for left,width,color,name in [(np.zeros(2),startup,'#7C8794','Startup'),(startup,wait,'#0072B2','Model request wait'),(startup+wait,remaining,'#D6A54A','Remaining elapsed')]:
        axes[0].barh(np.arange(2),width,left=left,color=color,label=name,height=.45)
    for i,label in enumerate(cost_labels):
        total=s['cost'][label]['suite_wall_seconds']['estimate'];axes[0].text(total+3,i,f'{total:.2f}s',va='center',fontsize=10)
    axes[0].set(yticks=np.arange(2),yticklabels=names,xlabel='Mean seconds per complete suite',xlim=(0,355),title='Uninstrumented processing wall')
    axes[0].invert_yaxis();axes[0].legend(loc='lower right',frameon=False,fontsize=8)
    for i,label in enumerate(cost_labels):
        v=s['cost'][label]['wall_per_reference_success_seconds'];x=v['estimate']
        axes[1].errorbar(x,1-i,xerr=[[x-v['low']],[v['high']-x]],fmt='o',capsize=4,color=COLORS[label],markersize=7)
        axes[1].text(x+.25,1-i,f'{x:.3f}s',va='center',color=COLORS[label])
    axes[1].set(yticks=[1,0],yticklabels=names,ylim=(-.5,1.5),xlim=(0,9),xlabel='Seconds per reference-success terminal',title='Cost normalized by successful results')
    for ax in axes:ax.grid(axis='x',color='#E2E5E8',linewidth=.6)
    save(fig,'processing_cost','Startup, request wait and remaining elapsed sum to mean suite wall. Remaining elapsed is not pure framework compute.')
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for label in LABELS:
        per_run=s['methods'][label]['per_run'];values=[100*r['end_to_end_numerical_rate']/45 for r in per_run]
        axes[0].plot(range(1,11),values,'o-',label=SHORT[label],color=COLORS[label],markersize=4)
    axes[0].set(xlabel='Paired replication',ylabel='Reference success (%)',ylim=(80,96),xticks=range(1,11),title='Observed complete-run results')
    a=s['methods']['craft_repaired']['per_run'];b=s['methods']['gandalf_component']['per_run']
    delta=np.array([100*(c['end_to_end_numerical_rate']-g['end_to_end_numerical_rate'])/45 for c,g in zip(a,b)])
    axes[1].axhline(0,color='#73808E',linestyle='--',linewidth=1);axes[1].scatter(range(1,11),delta,color=COLORS['craft_repaired'])
    axes[1].set(xlabel='Paired replication',ylabel='CRAFT minus Gandalf (percentage points)',xticks=range(1,11),ylim=(-3,3),title='Paired reference-success difference')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    for ax in axes:ax.grid(color='#E2E5E8',linewidth=.6)
    save(fig,'paired_run_outcomes','Ten process replications reuse the same fixed inputs; these are not 450 independently sampled new tasks.')
    # Reusable exact tables: Markdown and publication-oriented LaTeX.
    main_headers=['Method','Construction (%)','Paired exec (%)','Reference success (%)','Conditional agreement (%)']
    main_rows=[]
    for label in LABELS:
        v=s['methods'][label]['run_intervals']
        main_rows.append([SHORT[label]]+[ci(v[k]) for k in ['construction_rate','paired_execution_rate','end_to_end_numerical_rate','conditional_numerical_agreement']])
    table_specs=[('main_outcomes',main_headers,main_rows,'Micro rates with 95 percent conditional run-block intervals; fixed 45 tasks repeated ten times.','tab:fixed-main')]
    api_headers=['Operator','Tasks/run','CRAFT initial (%)','CRAFT repaired (%)','Gandalf components (%)']
    api_rows=[[op,lookup['craft_initial',op]['tasks']]+[f'{100*lookup[label,op]["end_to_end_numerical_rate"]:.2f}' for label in LABELS] for op in ops]
    table_specs.append(('per_api',api_headers,api_rows,'Reference success by operator category on the frozen tasks.','tab:fixed-api'))
    coverage_rows=[]
    for label in LABELS:
        for group in ['tensorflow','keras','pytorch']:
            v=coverage['aggregate'][label][-1]['groups'][group]
            coverage_rows.append([SHORT[label],group,f'{v["covered_lines"]["mean"]:.0f}/{v["lines"]}',pct(v['line_rate']['mean']),
                                  f'{v["covered_branch_exits"]["mean"]:.0f}/{v["branch_exits"]}',pct(v['branch_rate']['mean'])])
    table_specs.append(('fixed_coverage',['Method','Library','Lines','Line rate','Branch exits','Branch rate'],coverage_rows,'Mean per-run hits in the fixed 28 Python files; not native kernel coverage.','tab:fixed-coverage'))
    cost_rows=[]
    for label in cost_labels:
        c=s['cost'][label]
        cost_rows.append([SHORT[label],ci(c['suite_wall_seconds'],1),ci(c['wall_per_fixed_task_seconds'],1,3),ci(c['wall_per_reference_success_seconds'],1,3),
                          f'{c["worker_process_cpu_seconds"]["estimate"]:.3f}',f'{c["worker_peak_working_set_os_bytes"]["estimate"]/1048576:.1f}'])
    table_specs.append(('processing_cost',['Method','Wall/suite (s)','Wall/task (s)','Wall/success (s)','Worker CPU (s)','Peak WS (MiB)'],cost_rows,'Uninstrumented per-run processing cost with conditional run-block intervals.','tab:fixed-cost'))
    macro_rows=[]
    for label in LABELS:
        v=s['methods'][label]['api_macro']
        macro_rows.append([SHORT[label],ci(v['paired_execution_rate']['run_interval']),ci(v['end_to_end_numerical_rate']['run_interval']),
                           ci(v['end_to_end_numerical_rate']['api_composition_sensitivity'])])
    table_specs.append(('api_macro',['Method','Macro exec (%)','Macro reference (%)','API sensitivity (%)'],macro_rows,'Equal-operator macro rates. API sensitivity is exploratory reweighting of purposive categories, not a population confidence guarantee.','tab:fixed-macro'))
    for name,headers,rows,caption,label in table_specs:
        text_file(tables/(name+'.md'),markdown_table(headers,rows))
        text_file(tables/(name+'.tex'),latex(headers,rows,caption,label))
    loo_rows=[[r['omitted_operator'],r['metric'],f'{100*r["micro_difference"]:+.3f}',f'{100*r["macro_difference"]:+.3f}'] for r in s['leave_one_api_out']]
    text_file(tables/'leave_one_api_out.md',markdown_table(['Omitted category','Metric','Micro difference (pp)','Macro difference (pp)'],loo_rows))
    task_rows=[[r['method'],r['case_id'],r['operator'],r['execution_successes'],r['reference_successes'],r['runs']] for r in s['per_task']]
    text_file(tables/'per_task.md',markdown_table(['Method','Task','Operator','Execution successes','Reference successes','Runs'],task_rows))
    fail_rows=[[k,v] for k,v in sorted(adjudication['counts_by_adjudication'].items())]
    text_file(tables/'failure_counts.md',markdown_table(['Evidence-based classification','Terminals'],fail_rows))
    comparison=s['comparisons']['craft_repaired_minus_gandalf_component'];delta=comparison['end_to_end_numerical_rate']
    macro_delta=comparison['api_macro']['end_to_end_numerical_rate'];gain=s['comparisons']['craft_repaired_minus_craft_initial']['end_to_end_numerical_rate']
    cost_c=s['cost']['craft_repaired'];ratio=s['CRAFT_to_Gandalf_wall_ratio']
    # Report is deliberately explicit about the post-outcome plan and representation gap.
    report=['# M6：TensorFlow→PyTorch固定集合统计、诊断与论文表图','',
      'M6已完成现有正式数据的统计与证据审查。本阶段没有新增模型请求，没有重跑效果campaign，也没有改动Gandalf、CRAFT源快照或M5原始记录。结论限定为固定目标API、单算子、无学习状态、FP32、CPU组件流程。','',
      f'按任务加权，CRAFT修复后全流程参考数值成功411/450（91.33%），Gandalf组件410/450（91.11%）；差值为{100*delta["estimate"]:+.2f}个百分点，95%配对运行重采样区间[{100*delta["low"]:+.2f}, {100*delta["high"]:+.2f}]。按23类算子等权，二者分别87.83%和89.86%，差值{100*macro_delta["estimate"]:+.2f}个百分点。当前证据不支持写成CRAFT总体优于Gandalf。','',
      '## 分析口径与可复现性','',
      '45条固定任务覆盖23类算子；双方各10次进程运行，共900条方法终态。同一任务的实际数组与参考不重采样，CRAFT初始/最终共享谱系。方案在M5总体结果和失败类别已经可见后制定，属于事后分析，不作盲态预注册或确证性显著性宣称。','',
      '运行区间使用20,000次配对完整运行重采样，双方/阶段共用索引，95%百分位区间；只描述当前固定集合在已观察运行条件下的波动。API区间是对23类目的等权重采样敏感性，不是从随机API样本推断全部深度学习算子的保证。恒定结果的零宽区间只表示已观察输入/运行没有变化。未计算p值或添加显著性星号。配对索引的定义参照[SciPy官方说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)。','',
      '执行方案见[M6分析方案](M6_ANALYSIS_PLAN_20261108.md)，机器协议见[analysis protocol](../configs/m6_analysis_protocol_20261108.json)。原值、20,000组索引、分层/逐一移除API结果分别保存在[statistics.json](../results/m6_analysis_20261108/statistics.json)、[resampling_indices.npz](../results/m6_analysis_20261108/resampling_indices.npz)及[完整表格目录](../results/m6_analysis_20261108/summary_tables/)。','',
      '## 全流程与逐API结果','',markdown_table(main_headers,main_rows),'',
      '表中百分比后方为95%条件运行区间；条件一致率的分母是双边执行返回任务，输出结构/shape/dtype不同仍作为不一致保留。主全流程分母始终450。实际触及固定目标算子类别数：CRAFT初始21/23，修复后23/23，Gandalf组件23/23；触及不代表该类别任务全部成功。','',
      '![成功率及运行区间](../results/m6_analysis_20261108/figures/success_rates.png)','',
      f'CRAFT修复相对初始的全流程数值成功净增41次，提升{100*gain["estimate"]:.2f}个百分点，运行区间[{100*gain["low"]:.2f}, {100*gain["high"]:.2f}]。成对执行有66次从失败恢复、6次由执行成功变为最终失败；构造成功有8次退步。终态采用最后一次尝试，不把早期可执行但数值错误的提案事后挑为最终结果。','',
      markdown_table(['Method','Macro exec (%)','Macro reference (%)','API sensitivity (%)'],macro_rows),'',
      '微平均按任务加权，宏平均对23类各给1/23权重。部分池化的局部修复收益与ReduceMax的固定映射损失权重不同，因此两种平均方向不同。CRAFT修复后在3类数值成功率更高，Gandalf在1类更高，19类相同；AvgPool2d的SAME任务双方十轮均失败，该类别总成功率均为50%。完整逐API与逐任务表均保留全部样例，没有删除ReduceMax或失败池化来改主结果。','',
      '![逐API数值成功率](../results/m6_analysis_20261108/figures/per_api_numerical.png)','',
      '![逐轮结果](../results/m6_analysis_20261108/figures/paired_run_outcomes.png)','',
      '全部23次逐一移除API分析见[敏感性表](../results/m6_analysis_20261108/summary_tables/leave_one_api_out.md)。保留1–7组与资源重跑8–10组的完整分层原值在statistics.json中；两批不视为额外独立任务，也不基于分层成绩择优重跑。','',
      '## 固定范围覆盖','',markdown_table(['Method','Library','Lines','Line rate','Branch exits','Branch rate'],coverage_rows),'',
      '表中为每轮命中均值，十轮相同不累计冒充新的独立行。曲线横轴是原冻结顺序下已完成任务数0–45，各任务含实际修复尝试。使用已有coverage.py 7.2.0数据和锁定schema 7只读扫描context/arc，再用相同静态分析口径计算并集；5种视图、3类库、20轮的终点全部与M5一致。未将插桩时间和未插桩wall拼成覆盖时间曲线。','',
      '![固定任务顺序覆盖增长](../results/m6_analysis_20261108/figures/coverage_growth.png)','',
      'Gandalf走Keras层与nn.Module包装，CRAFT走函数式调用，因此Gandalf的Keras/PT Python命中较多不能直接解释为C++/CUDA测试更强。构造/执行与有效成对视图在[coverage_curves.json](../results/m6_analysis_20261108/coverage_curves.json)中完整保留。覆盖范围仍为28个Python文件，原生内核未测。','',
      '## 处理成本','',markdown_table(['Method','Wall/suite (s)','Wall/task (s)','Wall/success (s)','Worker CPU (s)','Peak WS (MiB)'],cost_rows),'',
      f'当前完整流程wall成本比为{ratio["estimate"]:.2f}倍，配对运行重采样区间[{ratio["low"]:.2f}, {ratio["high"]:.2f}]。CRAFT的请求等待占总wall {100*cost_c["request_wait_fraction"]:.2f}%，该差异主要体现在线修复服务等待；它不是框架计算速度比。worker CPU与控制器CPU原值分别保存；启动之外且不含请求等待的剩余wall仍包含控制器、文件IO、oracle和桌面调度，不能当作纯计算。','',
      '![完整处理成本与单位成功成本](../results/m6_analysis_20261108/figures/processing_cost.png)','',
      '有效队列167次模型请求，已知392,146 tokens，17次usage未知，保守记账1,558,482；Gandalf组件无模型请求。M5含旧门禁废弃批次和资源截断旧组的去重账为289次、已知674,977 tokens、26次usage未知、保守记账2,458,785。两者分开报告，不把工程重跑费用伪装成正式方法成本，不把未知usage填0；本阶段不新增价格或实际账单估计。','',
      '## 全部失败审查','',markdown_table(['Evidence-based classification','Terminals'],fail_rows),'',
      '共审查79条最终失败（CRAFT 39、Gandalf 40），逐条保留终态、实际提案、最后模型响应、输出NPZ路径及哈希，见[failure_adjudications.json](../results/m6_analysis_20261108/failure_adjudications.json)。没有将重复出现的症状计为独立缺陷。','',
      'Gandalf的40条失败来自4条固定SAME池化任务。源窗口统计匹配冻结TF参考，作者显式零填充及池化链复现所存PT输出；少量直接TF/PT控制匹配参考。平均池化差异由边界计数/填充处理解释，最大池化在负数窗口被显式填入的0改变。上述解释有本机原生控制证据，而非仅从文档推测。PyTorch文档也说明[F.pad常量填充默认值为0](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.pad.html)。诊断控制不计方法成功，也没有修改作者代码。','',
      markdown_table(['Task','Operator','TF at differing coordinate','PT at differing coordinate'],[[r['case_id'],r['operator'],f'{r["observed_TF"]:.6g}',f'{r["observed_PT"]:.6g}'] for r in controls['pooling']]),'',
      'ReduceMax的10条CRAFT失败包含6次API重选被拒绝、4次结构不一致。原生torch.max(dim=...)返回values/indices，与[2.7官方接口说明](https://docs.pytorch.org/docs/2.7/generated/torch.max.html)一致；诊断中只取values能够匹配参考。Gandalf作者原有ReduceMax封装本身已拆出values，而当前CRAFT轨道固定torch.max且不允许输出投影/API重选。这是表达能力约束的不对称，应在论文中明确，不能据此推断完整CRAFT不支持归约。原固定轨道分数保持不变；更宽轨道需独立协议。','',
      '其余CRAFT失败为目标参数、shape或冻结源/输入契约违规。没有独立框架缺陷证据，本阶段新增框架缺陷数为0。诊断共4次原生TF池化、8次原生PT池化、1次PT归约；22项控制核验通过，见[native_controls.json](../results/m6_analysis_20261108/native_controls.json)。这些是实验人员的诊断调用，不是重写Gandalf生成器或方法实现。','',
      '## 论文可用结论与后续边界','',
      '在本次固定映射组件实验中，CRAFT修复能恢复部分原本失败的任务，但其全流程数值成功率与Gandalf组件接近；微/宏平均方向不同，不能形成总体优势结论。Gandalf在该集合构造/执行全部成功，在线修复流程则有显著的请求等待成本。差异集中于SAME池化和归约接口约束，应作为转换组件与实验轨道分析，不作为新增框架漏洞成绩。','',
      '本阶段交付了主表、逐API/逐任务表、配对区间、覆盖增长、成本分解、全部失败证据，以及[英文论文结果草稿](../results/m6_analysis_20261108/paper/RESULTS_DRAFT_EN.md)。LaTeX表格需booktabs与graphicx，按当前行宽缩放；PNG便于预览，SVG便于排版。完整Gandalf搜索、任意API重选、输出投影及有权重/训练任务均未实验，不外推能力。','',
      '如需扩展实验，可另设允许CRAFT使用原有等价API重选/返回适配能力的协议，并扩大共同任务域；必须双方重新运行独立轨道，不能改写本次固定轨道分母或回填分数。取得作者缺失环境之后才能评价完整Gandalf生成/RL搜索。','',
      '最终验收与M5字节锁检查见[verification.json](../results/m6_analysis_20261108/verification.json)。分析源码、图表和统计原值的产物哈希另行封存。']
    text_file(BASE/'docs/M6_ANALYSIS_REPORT_20261108.md','\n'.join(report))
    draft=f'''# Results: fixed-suite TensorFlow-to-PyTorch component comparison

We evaluated 45 frozen, stateless FP32 CPU tasks spanning 23 operator categories. Each method processed the same concrete inputs in ten process replications (900 method-terminal records). The Gandalf condition uses the authors' existing TF/PT interpretation and execution components with isolated compatibility changes; its missing generation/RL environment is not reconstructed. CRAFT retains a fixed target-API mapping and performs constrained repair. This experiment therefore evaluates component pipelines under these interface constraints, rather than the complete original fuzzing systems.

CRAFT's initial paired-execution and end-to-end reference-success rates were 84.44% and 82.22%. Repair increased these to 97.78% and 91.33%, respectively. Gandalf components achieved 100% paired execution and 91.11% reference success. The paired micro reference-success difference was {100*delta['estimate']:+.2f} percentage points (95% run-block percentile interval {100*delta['low']:+.2f} to {100*delta['high']:+.2f}). Equal-operator macro reference-success rates were 87.83% and 89.86%. The micro/macro direction change and interface constraints preclude an overall superiority claim.

Intervals were computed after outcomes were visible, using 20,000 resamples of ten paired complete-run blocks, conditional on the fixed suite. API reweighting intervals are exploratory sensitivity summaries for the purposively selected categories, not population guarantees. Repeated terminals and repair attempts were not treated as independent new tasks; no p-values or significance stars were used.

Mean uninstrumented suite wall was 309.87 s for repaired CRAFT and 13.62 s for Gandalf components. Request waiting accounted for {100*cost_c['request_wait_fraction']:.2f}% of CRAFT wall, so the {ratio['estimate']:.2f}-fold processing-wall ratio is not a framework compute-speed ratio. Coverage is restricted to 28 frozen Python files, with TF, Keras and PT reported separately; native kernels are unmeasured. Wrapper-path coverage does not establish a native-kernel testing advantage.

All 79 final failures were reviewed. Four persistent Gandalf pooling tasks account for 40 failures, explained by padding behavior in the upstream conversion components and supported by native diagnostic controls. CRAFT's fixed torch.max mapping contributed ten reduction failures; the author-provided Gandalf wrapper already projects values, whereas this CRAFT track forbids such projection or API reselection. This representational asymmetry must accompany the comparison. No new independent framework defects are claimed. Diagnostic controls did not alter method scores or source code.

This is a post-outcome component analysis. Earlier invalid-gate measurements and resource-censored runs are archived, with all charged requests retained in a separate engineering-cost ledger. Full Gandalf generation/search effectiveness, unconstrained CRAFT API selection, trained/stateful models and general input-space equivalence remain outside the evaluated scope.
'''
    text_file(paper/'RESULTS_DRAFT_EN.md',draft)
    text_file(paper/'README.md','Tables are in ../summary_tables/*.tex (booktabs and graphicx required; scaled to the current line width; table* can be used for full-width two-column floats). Figures are in ../figures/*.svg and *.png. The English draft must retain its component-scope and representation-asymmetry qualifications. Numeric source: ../statistics.json; failures: ../failure_adjudications.json. Reproduce using the M6 tools in ../../../tools; see the experiment README for exact commands.')
    write(OUT/'figure_manifest.json',{'figures':figure_manifest,'png_count':5,'svg_count':5,'new_model_requests':0})
    print({'report_complete':True,'figures':len(figure_manifest),'tables':len(table_specs),'new_model_requests':0},flush=True)


if __name__=='__main__':
    main()
