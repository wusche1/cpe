#!/usr/bin/env bash
# Usage: ./build.sh [slides]  -> output/slides.pdf
set -euo pipefail
cd "$(dirname "$0")"

TEX=/Library/TeX/texbin
mkdir -p output

slides() { "$TEX/latexmk" -pdf -interaction=nonstopmode -file-line-error -output-directory=output slides.tex; }


targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(slides)
for t in "${targets[@]}"; do "$t"; done
