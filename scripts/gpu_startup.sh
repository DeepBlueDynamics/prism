#!/usr/bin/env bash
set -euo pipefail

# Cost guard: every boot schedules a shutdown four hours later. A deliberate
# training run can reschedule it after checking progress.
shutdown -h +240

mkdir -p /opt/gvd
printf '%s\n' "$(date --iso-8601=seconds) automatic shutdown scheduled for +240 minutes" \
  > /opt/gvd/cost-guard.txt
