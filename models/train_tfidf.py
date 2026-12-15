"""Explicit training entry point; importing this file does not run training."""
import argparse
from classifier_training import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/reproduction/classifiers')
    args = parser.parse_args()
    run(args.output, 'tfidf')
