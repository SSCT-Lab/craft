"""Offline M6 IO. No SUT construction, model requests, or edits to M5."""
from __future__ import annotations
from pathlib import Path
from fixed_common import BASE, EXPERIMENT, REPO, SUITE, WORK, read, write, sha

CONFIG = BASE / 'configs/m6_analysis_protocol_20261108.json'
OUT = BASE / 'results/m6_analysis_20261108'
CFG = read(CONFIG)
SOURCE = BASE / CFG['source_campaign']
LABELS = ['craft_initial', 'craft_repaired', 'gandalf_component']
NAMES = {'craft_initial': 'CRAFT initial', 'craft_repaired': 'CRAFT repaired',
         'gandalf_component': 'Gandalf TF/PT components'}


def inputs():
    assert sha(CONFIG) == read(OUT / 'input_lock.json')['protocol_sha256']
    assert sha(SOURCE / 'summary.json') == CFG['source_summary_sha256']
    summary = read(SOURCE / 'summary.json')
    assert summary['all_checks_pass'] and summary['terminal_rows'] == 900
    return summary, read(SOURCE / 'case_results.json'), read(SUITE / 'manifest.json')['tasks']


def relative(path):
    return Path(path).relative_to(BASE).as_posix()


def text_file(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + '\n', encoding='utf-8')


def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in row) + ' |' for row in rows)
    return '\n'.join(lines)
