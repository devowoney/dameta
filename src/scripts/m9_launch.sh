#!/bin/bash
# ----------------------------------------------------------------------------------------------------------------------
# M9 first table, one scope (pilot 2026-11-30: bottom-up, OSSE first, then OSE); 5 obs by default (M9_OBS=_o40;
# pilot 2026-12-01), M9_OBS="" = 9 obs:
#     pairs (teacher L-BFGS runs)  +  ref (exact-adjoint GD / Adagrad / Adam / L-BFGS)   now
#     cells (main table, columns A-D, 16 cells x seed 0, L-BFGS teacher)                afterany all pairs jobs
# Deferred stages (cells_seeds, cells_e, transfer, lg, lg_transfer) are NOT submitted here.
# CPU only (never --gres); 12 GB per parallel run; jobs placed round-robin on the given nodes (never 207), in the
# order pairs, ref, cells. Writes the job table tmp/logs/m9/jobs_<scope><OBS>.tsv read by src/scripts/m9_monitor.sh.
# Usage (project root):  bash src/scripts/m9_launch.sh <osse|ose> <node> [<node> ...]
#   e.g.  bash src/scripts/m9_launch.sh osse 208 210 211 212 213 214 215
# Logs: /Odyssey/private/j25lee/.bin/log/m9_<stage>_<scope><OBS>_<jobid>.log (job), tmp/logs/m9/ (runs).
# ----------------------------------------------------------------------------------------------------------------------
set -e
SCOPE=$1; shift
NODES=("$@")
[ "${#NODES[@]}" -gt 0 ] || { echo "give at least one node number (202..216, not 207)"; exit 1; }
for n in "${NODES[@]}"; do [ "$n" != 207 ] || { echo "node 207 is excluded"; exit 1; }; done
OBS=${M9_OBS-_o40}
ROOT=$(pwd)
PY=/Odyssey/private/j25lee/miniforge3/envs/oceanai/bin/python
declare -A NJOBS=([pairs]=2 [ref]=2 [cells]=8)           # jobs per stage
declare -A NPAR=([pairs]=6 [ref]=10 [cells]=10)          # parallel runs per job (= cpus; mem = 12 GB x runs)
mkdir -p tmp/logs/m9 tmp/meta/m9/pairs
STATE=tmp/logs/m9/jobs_${SCOPE}${OBS}.tsv                # stage, index, job id, node, list file
: > "$STATE"
k=0
submit() {   # stage, list index, node, dependency arg -> job id (stdout)
    sbatch --parsable --nodelist="sl-mee-br-$3" --cpus-per-task="${NPAR[$1]}" --mem="$((12 * NPAR[$1]))G" \
        --job-name="m9_$1_${SCOPE}${OBS}" --output="/Odyssey/private/j25lee/.bin/log/%x_%j.log" $4 \
        src/scripts/sb_parallel.sh "src/scripts/lists/m9_$1_${SCOPE}_$2.txt" "$ROOT" "${NPAR[$1]}"
}
launch() {   # stage, index, dependency arg; node chosen here (parent shell) -> sets JOB
    local nd=${NODES[$((k % ${#NODES[@]}))]}; k=$((k + 1))
    JOB=$(submit "$1" "$2" "$nd" "$3")
    echo -e "$1\t$2\t$JOB\t$nd\tsrc/scripts/lists/m9_$1_${SCOPE}_$2.txt" >> "$STATE"
    echo "$1 $2 -> job $JOB on sl-mee-br-$nd"
}
for st in pairs ref cells; do
    rm -f src/scripts/lists/m9_${st}_${SCOPE}_*.txt
    $PY src/scripts/m9_lists.py "$st" "$SCOPE" "${NJOBS[$st]}"
done
PAIRS=()
for ((j = 0; j < NJOBS[pairs]; j++)); do launch pairs $j ""; PAIRS+=("$JOB"); done
for ((j = 0; j < NJOBS[ref]; j++)); do launch ref $j ""; done
# afterany (not afterok): one failed teacher line must not block every cell; a run without its cache recomputes it
DEP="--dependency=afterany:$(IFS=:; echo "${PAIRS[*]}")"
for ((j = 0; j < NJOBS[cells]; j++)); do launch cells $j "$DEP"; done
echo "job table -> $STATE"
