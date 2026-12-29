#!/bin/bash
# Kept for compatibility: the experiments are now launched by run_campaign.sh,
# which reads the grid from a configuration file, writes one database per
# replicate, and can be stopped and resumed. See RUNBOOK.md.
#
#   ./run_experiments.sh                     -> full campaign (cluster/full.conf)
#   ./run_experiments.sh cluster/pilot.conf  -> any other configuration
exec "$(dirname "$0")/run_campaign.sh" "${1:-cluster/full.conf}" "${@:2}"
