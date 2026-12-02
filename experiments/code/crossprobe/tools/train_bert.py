"""Fine-tune the CrossProbe BERT encoder on reviewed same-name anchors."""

import argparse
from pathlib import Path

from ..src.alignment import bert_embeddings
from ..src.bert import train
from ..src.io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--encoder", default="bert-base-uncased")
    parser.add_argument("--initial-embeddings", type=Path,
                        help="Optional path to compute or reuse base-encoder embeddings for negative mining.")
    args = parser.parse_args()
    if args.initial_embeddings and not args.initial_embeddings.exists():
        bert_embeddings(read_json(args.docs), args.encoder, args.initial_embeddings)
    train(args.docs, args.anchors, args.output, args.encoder, args.initial_embeddings)


if __name__ == "__main__":
    main()
