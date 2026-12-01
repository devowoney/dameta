#!/bin/bash
# ----------------------------------------------------------------------------------------------------------------------
# M9: re-submit a command list of failed runs as stage "rerun" of a scope, appended to its job table so that
# src/scripts/m9_monitor.sh watches it (and waits for it before the next scope). Waits for the SLURM controller
# (squeue) first, then places the job on the node with the most free memory (never 207).
# Usage (project root):  bash src/scripts/m9_rerun.sh <osse|ose> <list file> [n_par]
# ----------------------------------------------------------------------------------------------------------------------
SCOPE=$1; LIST=$2; NPAR=${3:-10}
OBS=${M9_OBS-_o40}
ST=tmp/logs/m9/jobs_${SCOPE}${OBS}.tsv
LOG=tmp/logs/m9/monitor.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
until squeue -h -u "$USER" -o %i > /dev/null 2>&1; do log "rerun: controller unreachable, waiting"; sleep 120; done
nd=$(sinfo -h -N -n "sl-mee-br-[202-216]" -o "%N %C %e %T" | sort -u | awk -v c="$NPAR" -v m=$((12 * NPAR * 1024 + 8192)) '
    $1 != "sl-mee-br-207" && ($4 == "mixed" || $4 == "idle") { split($2, a, "/"); if (a[2] >= c && $3 >= m)
    { sub("sl-mee-br-", "", $1); print $3, $1 } }' | sort -rn | awk 'NR == 1 {print $2}')
[ -n "$nd" ] || { log "ALERT rerun: no free node"; exit 1; }
job=$(sbatch --parsable --nodelist="sl-mee-br-$nd" --cpus-per-task="$NPAR" --mem="$((12 * NPAR))G" \
    --job-name="m9_rerun_${SCOPE}${OBS}" --output="/Odyssey/private/j25lee/.bin/log/%x_%j.log" \
    src/scripts/sb_parallel.sh "$LIST" "$(pwd)" "$NPAR") || { log "ALERT rerun: sbatch failed"; exit 1; }
n=$(awk -F'\t' '$1 == "rerun"' "$ST" | wc -l)
echo -e "rerun\t$n\t$job\t$nd\t$LIST" >> "$ST"
log "RERUN $SCOPE: $(grep -cv '^\s*$' "$LIST") lines of $LIST -> job $job on sl-mee-br-$nd"
