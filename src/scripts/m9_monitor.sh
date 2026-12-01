#!/bin/bash
# ----------------------------------------------------------------------------------------------------------------------
# M9 SLURM monitor (pilot 2026-12-01: watch blocked / stuck jobs; overnight, launch OSE once OSSE is finished).
# Follows the job tables written by src/scripts/m9_launch.sh (tmp/logs/m9/jobs_<scope><OBS>.tsv), scopes in order.
# Every CHECK s:
#   PENDING > PEND_MAX min for a resource reason (not Dependency) -> scancel, resubmit the SAME list on the free node
#        with the most memory (never 207); a resubmitted pairs job is patched into the pending cells' dependency
#   PENDING DependencyNeverSatisfied                              -> alert, exit 2
#   RUNNING > STUCK_MAX min with no run-log write for STUCK_MAX min -> alert, exit 3 (nothing killed)
#   >= 10 failed runs (Traceback) and >= 50 % of finished runs    -> alert, exit 4 (systematic failure; no next scope)
#   scope finished -> summary; next scope launched (nodes with >= 130 GB free), monitored; all done -> exit 0
# Usage (project root, background):  bash src/scripts/m9_monitor.sh osse ose
# Log: tmp/logs/m9/monitor.log
# ----------------------------------------------------------------------------------------------------------------------
OBS=${M9_OBS-_o40}
CHECK=${CHECK:-300}; PEND_MAX=${PEND_MAX:-20}; STUCK_MAX=${STUCK_MAX:-120}
ROOT=$(pwd)
LOG=tmp/logs/m9/monitor.log
declare -A NPAR=([pairs]=6 [ref]=10 [cells]=10 [rerun]=10)      # rerun = re-submitted failed lines
SCOPES=("$@")
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

free_nodes() {   # nodes (numbers) with >= $1 idle cpus and >= $2 MB free memory, most free memory first
    sinfo -h -N -n "sl-mee-br-[202-216]" -o "%N %C %e %T" | sort -u | awk -v c="$1" -v m="$2" '
        $1 != "sl-mee-br-207" && ($4 == "mixed" || $4 == "idle") { split($2, a, "/"); if (a[2] >= c && $3 >= m)
        { sub("sl-mee-br-", "", $1); print $3, $1 } }' | sort -rn | awk '{print $2}'
}
run_logs() { grep -o '> tmp/logs/m9/[^ ]*\.log' "$1" | sed 's/^> //'; }      # run logs of a list file
age_min() { echo $(( ($(date +%s) - $(date -d "$1" +%s)) / 60 )); }

scope_summary() {   # scope -> "ok N failed M running R" over its run logs
    local st=tmp/logs/m9/jobs_$1${OBS}.tsv ok=0 bad=0 run=0
    while read -r f; do                              # each run log once (a rerun overwrites the failed log)
        if [ ! -s "$f" ]; then continue
        elif grep -q "Traceback\|Error executing job" "$f"; then bad=$((bad + 1))
        elif grep -q " -> \|teacher pairs" "$f"; then ok=$((ok + 1))
        else run=$((run + 1)); fi
    done < <(cut -f5 "$st" | sort -u | while read -r list; do run_logs "$list"; done | sort -u)
    echo "$ok $bad $run"
}

resubmit() {   # state file, row number, stage, index, old job, list -> new job id
    local st=$1 row=$2 stage=$3 idx=$4 old=$5 list=$6 dep="" nd
    nd=$(free_nodes "${NPAR[$stage]}" $((12 * NPAR[$stage] * 1024 + 8192)) | head -1)
    [ -n "$nd" ] || { log "no free node for $stage $idx (job $old): keep waiting"; return 1; }
    if [ "$stage" = cells ]; then                    # depend only on pairs jobs still in the queue
        local live; live=$(awk -F'\t' '$1 == "pairs" {print $3}' "$st" | while read -r p; do
            squeue -h -j "$p" -o %i 2>/dev/null; done | paste -sd:)
        [ -n "$live" ] && dep="--dependency=afterany:$live"
    fi
    scancel "$old"
    local new; new=$(sbatch --parsable --nodelist="sl-mee-br-$nd" --cpus-per-task="${NPAR[$stage]}" \
        --mem="$((12 * NPAR[$stage]))G" --job-name="m9_${stage}_${SCOPE}${OBS}" \
        --output="/Odyssey/private/j25lee/.bin/log/%x_%j.log" $dep src/scripts/sb_parallel.sh "$list" "$ROOT" "${NPAR[$stage]}")
    awk -F'\t' -v OFS='\t' -v r="$row" -v j="$new" -v n="$nd" 'NR == r {$3 = j; $4 = n} {print}' "$st" > "$st.tmp" \
        && mv "$st.tmp" "$st"
    log "RESUBMIT $stage $idx: job $old (pending > ${PEND_MAX} min) -> job $new on sl-mee-br-$nd"
    if [ "$stage" = pairs ]; then                    # patch the pending cells' dependency
        local pl; pl=$(awk -F'\t' '$1 == "pairs" {print $3}' "$st" | while read -r p; do
            squeue -h -j "$p" -o %i 2>/dev/null; done | paste -sd:)
        awk -F'\t' '$1 == "cells" {print $3}' "$st" | while read -r c; do
            [ "$(squeue -h -j "$c" -o %T 2>/dev/null)" = PENDING ] && scontrol update JobId="$c" Dependency="afterany:$pl" \
                && log "  cells job $c dependency -> afterany:$pl"
        done
    fi
}

mkdir -p tmp/logs/m9
log "monitor start: scopes ${SCOPES[*]} (OBS=$OBS, check ${CHECK}s, pending > ${PEND_MAX} min, stuck > ${STUCK_MAX} min)"
for si in "${!SCOPES[@]}"; do
    SCOPE=${SCOPES[$si]}
    ST=tmp/logs/m9/jobs_${SCOPE}${OBS}.tsv
    if [ ! -s "$ST" ]; then                          # next scope: launch on nodes with >= 130 GB free
        for try in $(seq 24); do                     # sinfo may fail (controller down) or no node free: retry 2 h
            mapfile -t NODES < <(free_nodes 10 133120)
            [ "${#NODES[@]}" -gt 0 ] && break
            log "no free node (or sinfo failed) to launch $SCOPE, retry $try/24"; sleep "$CHECK"
        done
        [ "${#NODES[@]}" -gt 0 ] || { log "ALERT no free node to launch $SCOPE"; exit 5; }
        log "LAUNCH $SCOPE on nodes ${NODES[*]}"
        bash src/scripts/m9_launch.sh "$SCOPE" "${NODES[@]}" >> "$LOG" 2>&1 || { log "ALERT launch $SCOPE failed"; exit 5; }
    fi
    while true; do
        # ONE queue snapshot per cycle; if squeue fails (controller unreachable, 2026-12-01 02:18) skip the cycle —
        # an empty answer must never be read as "all jobs finished"
        if ! QUEUE=$(squeue -h -u "$USER" -o "%i|%T|%r|%V|%S" 2>&1); then
            log "squeue failed (${QUEUE:0:80}); retry in ${CHECK}s"; sleep "$CHECK"; continue
        fi
        active=0; row=0
        while IFS=$'\t' read -r stage idx job node list; do
            row=$((row + 1))
            info=$(grep "^$job|" <<< "$QUEUE" | cut -d'|' -f2-)
            [ -n "$info" ] || continue
            active=$((active + 1))
            IFS='|' read -r state reason submit start <<< "$info"
            if [ "$state" = PENDING ]; then
                if [ "$reason" = DependencyNeverSatisfied ]; then
                    log "ALERT $SCOPE $stage $idx job $job: DependencyNeverSatisfied"; exit 2
                elif [ "$reason" != Dependency ] && [ "$(age_min "$submit")" -gt "$PEND_MAX" ]; then
                    # pending time counts from submission or, for cells, from the end of the dependency (approx.:
                    # all pairs gone from the queue)
                    if [ "$stage" != cells ] || ! awk -F'\t' '$1 == "pairs" {print $3}' "$ST" | while read -r p; do
                        squeue -h -j "$p" -o %i 2>/dev/null; done | grep -q .; then
                        resubmit "$ST" "$row" "$stage" "$idx" "$job" "$list"
                    fi
                fi
            elif [ "$state" = RUNNING ] && [ "$(age_min "$start")" -gt "$STUCK_MAX" ]; then
                newest=$(run_logs "$list" | xargs -r ls -t 2>/dev/null | head -1)
                if [ -z "$newest" ] || [ $(( ($(date +%s) - $(stat -c %Y "$newest")) / 60 )) -gt "$STUCK_MAX" ]; then
                    log "ALERT $SCOPE $stage $idx job $job on $node: no run-log write for > ${STUCK_MAX} min"; exit 3
                fi
            fi
        done < "$ST"
        read -r ok bad run <<< "$(scope_summary "$SCOPE")"
        if [ "$bad" -ge 10 ] && [ $((2 * bad)) -ge $((ok + bad)) ]; then
            log "ALERT $SCOPE systematic failure: $bad failed vs $ok finished runs"; exit 4
        fi
        [ "$active" -gt 0 ] || break
        sleep "$CHECK"
    done
    read -r ok bad run <<< "$(scope_summary "$SCOPE")"
    log "DONE $SCOPE: $ok runs finished, $bad failed, $run without end mark"
    if [ "$bad" -ge 10 ] && [ $((2 * bad)) -ge $((ok + bad)) ]; then log "ALERT $SCOPE: not launching the next scope"; exit 4; fi
done
log "monitor: all scopes done"
