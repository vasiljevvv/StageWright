#!/bin/bash
# Полный набор Монте-Карло (фиксированные seed). Использование: validation/run_all.sh <root> <tag> <n_per_class>
ROOT=$1; TAG=$2; N=${3:-100}
cd "$(dirname "$0")/.."
mkdir -p validation/results
python validation/mc_system.py --root $ROOT --n $N --seed0 10000 --cls A --out validation/results/${TAG}_A.json
python validation/mc_system.py --root $ROOT --n $N --seed0 20000 --cls P --out validation/results/${TAG}_P.json
python validation/mc_system.py --root $ROOT --n $N --seed0 30000 --cls C --out validation/results/${TAG}_C.json
python validation/mc_system.py --root $ROOT --n $N --seed0 40000 --cls N --out validation/results/${TAG}_N.json
echo done > validation/results/${TAG}.done
