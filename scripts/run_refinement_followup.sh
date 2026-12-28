#!/usr/bin/env bash
# Independent of the workstation. Audit each adapter even if its peer is delayed.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
case "${1:?select queue}" in
    report)
        exec 8>>work/runs/refinement-v1/status.lock
        flock -n 8 || exit 3
        exec bash "$script/atlas_container.sh" env CUDA_VISIBLE_DEVICES= python -u -m scripts.refinement_report --watch
        ;;
    paired)
        root=work/runs/refinement-v1
        keys=(context_3ep refined_3ep)
        ;;
    ablation)
        root=work/runs/ablation-v1
        keys=(map_3ep candidate_3ep)
        ;;
    *) exit 2;;
esac
exec 8>>"$root/followup.lock"
flock -n 8 || exit 3
export QRS_REFINEMENT="$1"
until [[ -f "$root/stop" || -f work/runs/refinement-v1/stop ]];do
    batch=()
    left=0
    for k in "${keys[@]}";do
        if [[ -s "$root/expert/$k.verified.json" ]];then continue;fi
        left=$((left+1))
        if [[ -s "$root/$k.verified.json" ]];then batch+=("$k");fi
    done
    if (( left==0 ));then exit 0;fi
    if (( ${#batch[@]} ));then
        echo "$(date -u) scoring ${batch[*]}"
        bash "$script/run_refinement_experts.sh" "${batch[@]}"
    else
        sleep 60
    fi
done
exit 75
