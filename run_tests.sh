#!/bin/bash
# Build and run the test suites. Exits non-zero if any fail.
#   ./run_tests.sh           all of them
#   ./run_tests.sh tensor    just builds/tests/tensor_test
set -u
cd "$(dirname "$0")"

SUITES="ops kernel tensor convtranspose batchnorm dense relu softmaxCE dataloader"
[ $# -gt 0 ] && SUITES="$1"

fails=0
for s in $SUITES; do
    printf '%-22s ' "$s"
    if ! make "${s}_test" >/dev/null 2>&1; then
        echo "BUILD FAILED"; fails=$((fails + 1)); continue
    fi
    if "./builds/tests/${s}_test" >/dev/null 2>&1; then echo "pass"
    else echo "FAIL"; fails=$((fails + 1)); fi
done

if [ $# -eq 0 ]; then
    printf '%-22s ' "pngread (python)"
    if python3 tests/pngread_test.py >/dev/null 2>&1; then echo "pass"
    else echo "FAIL"; fails=$((fails + 1)); fi
fi

echo
[ $fails -eq 0 ] && echo "all suites passed" || echo "$fails suite(s) failed"
exit $fails
