#!/bin/sh
# SPDX-License-Identifier: MIT
# Run every step for one split: run.sh PYTHON CUAD_DIR SPLIT_CSV OUT_DIR dev|test
set -eu
python=$1 cuad=$2 splits=$3 out=$4 split=$5
here=$(cd "$(dirname "$0")" && pwd)
set -- --cuad "$cuad" --split-csv "$splits" --out "$out"
"$python" "$here/prepare.py" "$@"
for step in rules clause_model gliner_extract label; do
    "$python" "$here/$step.py" "$@" --split "$split"
done
"$python" "$here/summarize.py" --out "$out" --split "$split"
