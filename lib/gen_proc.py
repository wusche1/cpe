"""Completion generation as a subprocess: build engine -> generate -> exit. Process death is the only reliable way
to give the next stage a clean device."""
import json
import sys

from lib.generation import generate_completions

if __name__ == '__main__':
    a = json.load(open(sys.argv[1]))
    out_path = a.pop('out_path')
    with open(out_path, 'w') as f:
        json.dump(generate_completions(**a), f)
