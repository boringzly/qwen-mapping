#!/usr/bin/env bash
# Passive NVIDIA telemetry. Never set clocks, power limits, fans or training state.
set -euo pipefail
umask 077
dir=work/runs/gpu-observation-v1
mkdir -p "$dir"
exec 4>>logs/observe159.lock
flock -n 4 || exit 3
fields=index,temperature.gpu,fan.speed,power.draw,power.limit,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,utilization.gpu
while [[ ! -e "$dir/stop" ]];do
  stamp=$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S')
  file="$dir/${stamp:0:10}.csv"
  if data=$(nvidia-smi --query-gpu="$fields" --format=csv,noheader,nounits);then
    if [[ ! -e "$file" ]];then echo "time,$fields" >"$file";fi
    printf '%s\n' "$data" | awk -v ts="$stamp" '{gsub(/, /,",");print ts "," $0}' >>"$file"
    if awk -F, '
      $2~/^[01]$/ && $3~/^[0-9]+$/ {
        i=$2;seen[i]++;temp[i]=$3;peak[i]=($3>peak[i]?$3:peak[i])
        sw[i]+=($7=="Active");hw[i]+=($8=="Active");load[i]=$9;fan[i]=$4;cap[i]=$6;date=$1
      }
      END {
        if (!seen[0] || !seen[1]) exit 1
        printf "{\"time\":\"%s\",\"cards\":[",date
        for(i=0;i<2;i++){
          if(i)printf ","
          printf "{\"gpu\":%d,\"temperature\":%d,\"peak\":%d,\"fan\":%d,\"limit\":%d,\"load\":%d,\"samples\":%d,\"sw\":%d,\"hw\":%d}",i,temp[i],peak[i],fan[i],cap[i],load[i],seen[i],sw[i],hw[i]
        }
        print "]}"
      }' "$file" >"$dir/status.tmp";then
      mv "$dir/status.tmp" "$dir/status.json"
    fi
  else
    echo "GPU telemetry unavailable $stamp"
  fi
  if [[ -f work/runs/holiday-v1/lane0.finished && -f work/runs/holiday-v1/lane1.finished ]];then break;fi
  sleep 60
done
