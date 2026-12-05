#!/usr/bin/env bash
# Headless Tasho demo: upstream unit tests (pytest) + bundled examples with solver/constraint checks.
cd /tasho
echo "[demo] python $(python3 -V 2>&1 | cut -d' ' -f2), casadi $(python3 -c 'import casadi;print(casadi.__version__)'), rockit-meco $(pip show rockit-meco 2>/dev/null | awk '/^Version/{print $2}')"
echo "[demo] === unit tests (tests/) ==="
pytest -q -p no:cacheprovider tests 2>&1 | grep -v "^\s*$" | tail -n 8
t=${PIPESTATUS[0]}
echo "[demo] === examples (examples/*.py, headless) ==="
python3 docker/demo/run_examples.py 2>&1 | grep -E "^\[example|^Traceback|Error"
e=${PIPESTATUS[0]}
if [ "$t" -eq 0 ] && [ "$e" -eq 0 ]; then echo "[demo] RESULT: PASS"; exit 0; else echo "[demo] RESULT: FAIL (tests=$t examples=$e)"; exit 1; fi
