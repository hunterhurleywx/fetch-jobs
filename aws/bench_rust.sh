#!/bin/bash
# research/87 on AWS: ECMWF ENS eps_pl download + decode, production Python path vs Rust, on a many-core machine.
# Started by aws/pipeline.sh when CAM_RUNS=benchrust. LEADS = "<ENS init YYYYMMDDHH> <steps a,b,c> <threads a,b> [decoders]".
# Results (small text files) go to cases/$DATE/output/bench_rust/; nothing is cached or pushed.
set -uo pipefail
export HOME="${HOME:-/root}"
D="$DATE"
O="cases/$D/output/bench_rust"
mkdir -p "$O" "cases/$D/logs"
read -r INIT STEPS THREADS DEC SRC <<< "$LEADS"
SRC=${SRC:-eps_pl}
DEC=${DEC:-$(nproc)}
STEPS=${STEPS//,/ }
THREADS=${THREADS//,/ }
echo "machine: $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB RAM; ENS $INIT steps $STEPS threads $THREADS decoders $DEC" | tee "$O/log.txt"
t0=$(date +%s)
dnf install -y -q cmake clang clang-devel gcc gcc-c++ >/dev/null 2>&1 || echo "dnf install failed" | tee -a "$O/log.txt"
pip install -q "cmake>=3.26" >/dev/null 2>&1  # AL2023's dnf cmake is 3.22; libaec-sys needs >= 3.26
export CMAKE="$(python -c 'import cmake, os; print(os.path.join(cmake.CMAKE_BIN_DIR, "cmake"))')"
echo "cmake: $("$CMAKE" --version | head -1)" | tee -a "$O/log.txt"
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q >/dev/null 2>&1
source "$HOME/.cargo/env"
( cd bench/rust_eps && cargo build --release -q 2>&1 | tail -n 20 ) | tee -a "$O/log.txt"
echo "toolchain + build: $(( $(date +%s) - t0 )) s" | tee -a "$O/log.txt"
R=bench/rust_eps/target/release/rust_eps
[ -x "$R" ] || { echo "!! rust build failed" | tee -a "$O/log.txt"; exit 1; }
P="python -u bench/bench_rust_eps.py"
RES="$O/results.jsonl"
run() { echo ">> $*" | tee -a "$O/log.txt"; "$@" 2>&1 | tee -a "$O/log.txt" | grep '^RESULT' >> "$RES" || echo "!! failed: $*" | tee -a "$O/log.txt"; }
$P plan --source "$SRC" --init "$INIT" --steps $STEPS --out "$O/plan.json" 2>&1 | tee -a "$O/log.txt"
first=1
for T in $THREADS; do
  V1=""; V2=""
  if [ $first = 1 ]; then V1="--verify $O/py_verify.npy"; V2="--verify $O/rust_verify.bin"; first=0; fi
  # A B B A so network luck doesn't favour either side; same decoders count for both
  run $P py_full --plan "$O/plan.json" --threads $T --decoders $DEC $V1
  run $R "$O/plan.json" full --threads $T --decoders $DEC --http1 $V2
  run $R "$O/plan.json" full --threads $T --decoders $DEC --http1
  run $P py_full --plan "$O/plan.json" --threads $T --decoders $DEC
  run $P py_download --plan "$O/plan.json" --threads $T
  run $R "$O/plan.json" download --threads $T --http1
done
T1=${THREADS%% *}
run $P py_decode --plan "$O/plan.json" --threads $T1 --decoders $DEC
run $R "$O/plan.json" decode --threads $T1 --decoders $DEC --http1
$P compare --plan "$O/plan.json" --py "$O/py_verify.npy" --rust "$O/rust_verify.bin" --results "$RES" 2>&1 | tee -a "$O/log.txt"
PLAN="$O/plan.json"; LOG="$O/log.txt"
if [ "$SRC" != "eps_pl" ] && [ "$SRC" != "hres_snd" ]; then mv summary.md "$O/" 2>/dev/null; rm -f "$O/py_verify.npy" "$O/rust_verify.bin" "$O/plan.json"; exit 0; fi
# ---- round 2 (research/87 ideas 1-2): early-stop decode and prefix-only downloads ----
run $R "$PLAN" full --threads $T1 --decoders $DEC --http1 --early
run $R "$PLAN" full --threads $T1 --decoders $DEC --http1
run $R "$PLAN" full --threads $T1 --decoders $DEC --http1 --early
run $R "$PLAN" prefix --threads $T1 --decoders $DEC --http1
FRAC=$(grep '"rust_prefix_h1"' "$RES" | tail -1 | sed 's/^RESULT //' | python -c "import sys,json; r=json.load(sys.stdin); print(round(min(1.0, r['bytes_needed_fraction_p99'] + 0.03), 3))" 2>/dev/null || echo 0.6)
echo "prefix fetch fraction: $FRAC" | tee -a "$LOG"
run $R "$PLAN" prefixfetch --threads $T1 --decoders $DEC --frac $FRAC --gap 0
run $R "$PLAN" prefixfetch --threads $T1 --decoders $DEC --frac $FRAC --gap 131072
run $R "$PLAN" full --threads $T1 --decoders $DEC --http1
run $R "$PLAN" prefixfetch --threads $T1 --decoders $DEC --frac $FRAC --gap 0

# small prefix requests are latency-bound: more in flight
run $R "$PLAN" prefixfetch --threads 128 --decoders $DEC --frac $FRAC --gap 0
run $R "$PLAN" prefixfetch --threads 256 --decoders $DEC --frac $FRAC --gap 0
run $R "$PLAN" full --threads 128 --decoders $DEC --http1 --early
run $R "$PLAN" prefixfetch --threads 256 --decoders $DEC --frac $FRAC --gap 0
mv summary.md "$O/" 2>/dev/null
rm -f "$O/py_verify.npy" "$O/rust_verify.bin" "$O/plan.json"
exit 0
