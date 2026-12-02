"""Read saved coverage.py 7.2.0 schema 7; do not execute frameworks or save coverage."""
from __future__ import annotations
from collections import defaultdict
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '.deps'))
import coverage
from m6_common import BASE, CFG, OUT, SOURCE, read, write, sha, inputs

VIEWS = ['all_attempts', 'initial_attempts', 'valid_pairs', 'construction', 'execution']


def summarize(hits, static):
    result = {}
    for group, files in static.items():
        row = {'lines': 0, 'covered_lines': 0, 'branch_exits': 0, 'covered_branch_exits': 0}
        for path, info in files.items():
            line_hits, branch_hits = hits[path]
            row['lines'] += len(info['statements'])
            row['covered_lines'] += len(line_hits)
            row['branch_exits'] += len(info['branch_arcs'])
            row['covered_branch_exits'] += len(branch_hits | info['no_branch_arcs'])
        row['line_rate'] = row['covered_lines'] / row['lines']
        row['branch_rate'] = row['covered_branch_exits'] / row['branch_exits']
        result[group] = row
    return result


def main():
    assert coverage.__version__ == '7.2.0'
    _, _, tasks = inputs()
    scope = read(BASE / 'configs/fixed_coverage_scope.json')
    runs = []; checks = {}
    for folder in sorted(SOURCE.glob('rep_*')):
        rep, method = int(folder.name.split('_')[1]), folder.name.split('_')[2]
        replay = folder / 'coverage_replay'
        database = replay / '.coverage'; before = sha(database)
        saved = read(replay / 'coverage_summary.json')
        cov = coverage.Coverage(data_file=str(database), config_file=False)
        cov.load()
        static = {}; by_path = {}
        for group, files in scope['groups'].items():
            static[group] = {}
            for row in files:
                assert sha(row['path']) == row['sha256']
                a = cov._analyze(row['path'])
                exits = a.branch_stats()
                arcs = {(src, dst) for src, dst in a.arc_possibilities() if src in exits and dst not in a.excluded}
                assert len(arcs) == sum(n for n, taken in exits.values())
                info = {'analysis': a, 'statements': set(a.statements), 'branch_arcs': arcs,
                        'no_branch_arcs': {arc for arc in arcs if arc[0] in a.no_branch}}
                static[group][a.filename] = info; by_path[a.filename] = info
        # Schema is pinned and the connection is explicitly read-only. One scan avoids
        # thousands of repeated SQL context queries. Public API totals are checked below.
        context_arcs = defaultdict(lambda: defaultdict(set))
        with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
            assert connection.execute('select version from coverage_schema').fetchone() == (7,)
            for path, context, src, dst in connection.execute(
                'select file.path, context.context, arc.fromno, arc.tono from arc '
                'join file on arc.file_id=file.id join context on arc.context_id=context.id'):
                assert path in by_path
                context_arcs[context][path].add((src, dst))
        all_recorded = set(saved['all_contexts']); valid = set(saved['valid_pair_contexts'])
        checks[folder.name + '_all_nonempty_contexts_known'] = all(context in all_recorded for context in context_arcs if context)
        hits = {view: {path: [set(), set()] for path in by_path} for view in VIEWS}
        curves = {view: [{'completed_tasks': 0, 'groups': summarize(hits[view], static)}] for view in VIEWS}
        grouped = defaultdict(list)
        for context in context_arcs:
            if context:
                grouped[context.split('_a')[0]].append(context)
        for count, task in enumerate(tasks, 1):
            for context in grouped[task['case_id']]:
                views = ['all_attempts']
                if '_a0|' in context: views.append('initial_attempts')
                if context in valid: views.append('valid_pairs')
                if context.endswith('_construct'): views.append('construction')
                if context.endswith('_execute'): views.append('execution')
                for path, arcs in context_arcs[context].items():
                    info = by_path[path]; reporter = info['analysis'].file_reporter
                    line_hits = set(reporter.translate_lines({line for arc in arcs for line in arc if line > 0})) & info['statements']
                    branch_hits = set(reporter.translate_arcs(arcs)) & info['branch_arcs']
                    for view in views:
                        hits[view][path][0].update(line_hits); hits[view][path][1].update(branch_hits)
            for view in VIEWS:
                curves[view].append({'completed_tasks': count, 'groups': summarize(hits[view], static)})
        for view in VIEWS:
            for group in static:
                final = curves[view][-1]['groups'][group]
                expected = saved['views'][view][group]
                checks[f'{folder.name}_{view}_{group}_M5_endpoint'] = all(final[k] == expected[k] for k in ['lines', 'covered_lines', 'branch_exits', 'covered_branch_exits'])
                for field in ['covered_lines', 'covered_branch_exits']:
                    series = [point['groups'][group][field] for point in curves[view]]
                    checks[f'{folder.name}_{view}_{group}_{field}_monotonic'] = all(a <= b for a, b in zip(series, series[1:]))
        checks[folder.name + '_database_bytes_unchanged'] = sha(database) == before
        runs.append({'rep': rep, 'method': method, 'curves': curves})
        print({'coverage_curve_runs': len(runs), 'total': 20}, flush=True)
    aggregate = {}
    for label, method, view in [('craft_initial', 'craft', 'initial_attempts'), ('craft_repaired', 'craft', 'all_attempts'), ('gandalf_component', 'gandalf', 'all_attempts')]:
        selected = [r for r in runs if r['method'] == method]
        points = []
        for count in range(46):
            groups = {}
            for group in scope['groups']:
                values = [r['curves'][view][count]['groups'][group] for r in selected]
                groups[group] = {field: {'mean': sum(v[field] for v in values) / 10, 'min': min(v[field] for v in values), 'max': max(v[field] for v in values)}
                                 for field in ['covered_lines', 'covered_branch_exits', 'line_rate', 'branch_rate']}
                groups[group].update(lines=values[0]['lines'], branch_exits=values[0]['branch_exits'])
            points.append({'completed_tasks': count, 'groups': groups})
        aggregate[label] = points
    result = {'coverage_version': coverage.__version__, 'storage_schema': 7, 'database_connection': 'SQLite mode=ro; static analysis with pinned coverage.py',
              'axis': 'completed fixed tasks in frozen actual order', 'time_axis_used': False,
              'runs': runs, 'aggregate': aggregate, 'checks': checks, 'all_checks_pass': all(checks.values()), 'new_framework_runs': 0, 'new_model_requests': 0}
    write(OUT / 'coverage_curves.json', result)
    assert result['all_checks_pass'], [k for k, value in checks.items() if not value]
    print({'coverage_curves_complete': True, 'checks': len(checks)}, flush=True)


if __name__ == '__main__':
    main()
