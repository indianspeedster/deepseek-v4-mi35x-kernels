#!/usr/bin/env bash
# Run every kernel's test.py then bench.py. Continues past failures.
set -u
cd "$(dirname "$0")"

PASS=0
FAIL=0
SKIP=0

for d in $(find . -type d -name '__pycache__' -prune -o -type d -print | grep -E '^./[a-z_]+/[a-z0-9_]+$'); do
    mod="${d#./}"
    mod="${mod//\//.}"
    for stage in test bench; do
        if [ -f "$d/${stage}.py" ]; then
            echo "---- $mod.$stage ----"
            if python -m "$mod.$stage"; then
                PASS=$((PASS+1))
            else
                rc=$?
                if [ $rc -eq 77 ]; then
                    SKIP=$((SKIP+1))
                else
                    FAIL=$((FAIL+1))
                fi
            fi
        fi
    done
done

echo "================================"
echo "PASS=$PASS  FAIL=$FAIL  SKIP=$SKIP"
