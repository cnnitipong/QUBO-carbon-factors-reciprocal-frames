#!/bin/sh
# Full reproduction. The searches take about seven hours on eight cores; finished runs in data/runs are skipped.
set -e
W=${1:-8}; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/src"
python3 test_model.py
python3 test_fastcore.py
python3 enumerate_sq2.py --workers $W
python3 checks.py $W
python3 campaign.py --workers $W
python3 extras.py --workers $W
python3 min_carbon.py --workers $W
python3 descent165.py
python3 target_sq2.py
python3 timing.py
python3 aggregate.py
python3 components.py
python3 sensitivity.py
python3 verify_opensees.py
