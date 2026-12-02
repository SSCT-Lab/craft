"""Apply the shared six-check intent rubric to completed source migrations."""

import argparse
import json
from pathlib import Path

from .checkpoints import atomic_json, load
from .intent import finalize_audits, read_review_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audits', type=Path, required=True)
    parser.add_argument('--review-csv', type=Path, action='append', default=[])
    parser.add_argument('--adjudications', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audits = load(args.audits)
    reviews = [review for path in args.review_csv for review in read_review_csv(path)]
    adjudications = load(args.adjudications) if args.adjudications else None
    finalized = finalize_audits(audits, reviews, adjudications=adjudications)
    pending = sum(row['review_status'] in {'pending', 'disagreement'} for row in finalized)
    summary = {'P': None if pending else sum(row['counts_as_preserved'] for row in finalized),
               'intent_reviews_pending': pending}
    atomic_json(args.output, {'summary': summary, 'audits': finalized})
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
