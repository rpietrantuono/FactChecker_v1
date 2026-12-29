#!/bin/bash
# ==============================================================================
# FACTCHECKER-AI: experiment campaign launcher
#
#   ./run_campaign.sh cluster/pilot.conf              run (or resume) the campaign
#   ./run_campaign.sh cluster/pilot.conf --dry-run    list the cells and their state
#   ./run_campaign.sh cluster/pilot.conf --prepare-only   checks + datasets + pools
#   ./run_campaign.sh cluster/pilot.conf --rebuild-pools  rebuild the evidence pools
#
# A campaign is a grid of cells: (replicate, dataset, condition, metadata, system).
# Each replicate writes its own database: <OUTPUT_ROOT>/<QUARTER>/rep_<n>/fact_checker.db
# The script can be stopped and started again: finished cells are skipped, an
# interrupted cell is run again from its start.
#
# See RUNBOOK.md for the full procedure.
# ==============================================================================

set -u
cd "$(dirname "$0")"

CONF="${1:-}"
if [ -z "$CONF" ] || [ ! -f "$CONF" ]; then
    echo "Usage: $0 <config file> [--dry-run] [--prepare-only] [--rebuild-pools]"
    exit 2
fi
shift
DRY_RUN=0; PREPARE_ONLY=0; REBUILD_POOLS=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --prepare-only) PREPARE_ONLY=1 ;;
        --rebuild-pools) REBUILD_POOLS=1 ;;
        *) echo "Unknown option: $arg"; exit 2 ;;
    esac
done

# --- Configuration -------------------------------------------------------------
# Defaults; the config file overrides them. Paths and credentials (datasets,
# Neo4j, ...) stay in key.env, which the Python modules read by themselves.
CAMPAIGN_NAME="campaign"
QUARTER="q1"
LLM_MODEL_ALIAS=""
LLAMACPP_HOST="127.0.0.1"
LLM_MODEL_PORT="8080"
EMBEDDING_MODEL_NAME=""
START_LLM_SERVER_CMD=""
LLM_SERVER_WAIT_SECONDS=900
DATASETS="FEVER AVERITEC"
CONDITIONS="standard"
METADATA_MODES="False"
REPLICATES="1"
SYSTEMS="llm_only prompt_stuffing sparse hybrid foxai"
EVIDENCE_TOP_K=30
EVIDENCE_EXTRA_TOP_K=10
RETRIEVAL_TOP_N=5
MAX_CLAIMS=0
OUTPUT_ROOT="Outputs/runs"
PYTHON="${PYTHON:-python}"

# shellcheck disable=SC1090
. "$CONF"

if [ -z "$LLM_MODEL_ALIAS" ] || [ -z "$EMBEDDING_MODEL_NAME" ]; then
    echo "LLM_MODEL_ALIAS and EMBEDDING_MODEL_NAME must be set in $CONF"; exit 2
fi

export LLM_MODEL_ALIAS LLAMACPP_HOST LLM_MODEL_PORT EMBEDDING_MODEL_NAME
export EVIDENCE_TOP_K EVIDENCE_EXTRA_TOP_K RETRIEVAL_TOP_N
export EXPERIMENT_QUARTER="$QUARTER"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# The dataset path of a cell is set by this script; a value left in the shell
# by an earlier run must not leak in.
unset EXPERIMENT_TYPE EXPERIMENT_ACTIVE_DATASET AVERITEC_USE_METADATA

# A trial on the first N claims goes to a separate folder, never mixed with results.
if [ "$MAX_CLAIMS" -gt 0 ] 2>/dev/null; then
    export EXPERIMENT_MAX_CLAIMS="$MAX_CLAIMS"
    OUTPUT_ROOT="${OUTPUT_ROOT}_trial${MAX_CLAIMS}"
else
    unset EXPERIMENT_MAX_CLAIMS
fi

# name -> "python module|system_type stored in the database|environment"
runner_info() {
    case "$1" in
        llm_only)                echo "Evaluation.Runners.ClosedBook.run_baseline_llm_only|LLM-Only|closed_book" ;;
        prompt_stuffing)         echo "Evaluation.Runners.Controlled.run_baseline_prompt_stuffing|PromptStuffing|controlled" ;;
        sparse)                  echo "Evaluation.Runners.Controlled.run_baseline_sparse|SparseRAG|controlled" ;;
        hybrid)                  echo "Evaluation.Runners.Controlled.run_baseline_hybrid|HybridRAG|controlled" ;;
        foxai)                   echo "Evaluation.Runners.Controlled.run_foxai|FoxAI-GraphRAG|controlled" ;;
        openweb_prompt_stuffing) echo "Evaluation.Runners.OpenWeb.run_baseline_prompt_stuffing|PromptStuffing|open_web" ;;
        openweb_sparse)          echo "Evaluation.Runners.OpenWeb.run_baseline_sparse|SparseRAG|open_web" ;;
        openweb_hybrid)          echo "Evaluation.Runners.OpenWeb.run_baseline_hybrid|HybridRAG|open_web" ;;
        openweb_foxai)           echo "Evaluation.Runners.OpenWeb.run_foxai|FoxAI-GraphRAG|open_web" ;;
        *) echo "" ;;
    esac
}
for system in $SYSTEMS; do
    [ -n "$(runner_info "$system")" ] || { echo "Unknown system in SYSTEMS: $system"; exit 2; }
done

tool() { "$PYTHON" -m Evaluation.Setup.campaign_tools "$@"; }

echo "=========================================================="
echo "Campaign: $CAMPAIGN_NAME   config: $CONF"
echo "Model: $LLM_MODEL_ALIAS @ $LLAMACPP_HOST:$LLM_MODEL_PORT   embeddings: $EMBEDDING_MODEL_NAME"
echo "Grid: datasets [$DATASETS] conditions [$CONDITIONS] metadata [$METADATA_MODES]"
echo "      replicates [$REPLICATES] systems [$SYSTEMS]"
echo "Output: $OUTPUT_ROOT/$QUARTER/rep_<n>/   code: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=========================================================="

# --- The cells -----------------------------------------------------------------
# One line per cell: replicate dataset condition metadata(none|on|off) system
declare -A EXPECTED
for dataset in $DATASETS; do
    EXPECTED[$dataset]=$(tool expected "$dataset") || { echo "Cannot read the $dataset dataset."; exit 1; }
done

cells() {
    local replicate dataset condition mode system info environment
    for replicate in $REPLICATES; do
        for dataset in $DATASETS; do
            for condition in $CONDITIONS; do
                local modes="none"
                [ "$dataset" = "AVERITEC" ] && modes="$METADATA_MODES"
                for mode in $modes; do
                    case "$mode" in True|true) mode="on" ;; False|false) mode="off" ;; esac
                    for system in $SYSTEMS; do
                        info=$(runner_info "$system"); environment=${info##*|}
                        # Systems that do not read the dataset evidence are not
                        # affected by its perturbations: run them once.
                        [ "$environment" != "controlled" ] && [ "$condition" != "standard" ] && continue
                        echo "$replicate $dataset $condition $mode $system"
                    done
                done
            done
        done
    done
}

db_of() { echo "$OUTPUT_ROOT/$QUARTER/rep_$1/fact_checker.db"; }

cell_state() {  # replicate dataset condition mode system [--reset-partial]
    local info; info=$(runner_info "$5"); local rest=${info#*|}
    tool status --db "$(db_of "$1")" --system "${rest%%|*}" --environment "${rest##*|}" \
        --dataset "$2" --condition "$3" --metadata "$4" --expected "${EXPECTED[$2]}" ${6:-}
}

if [ "$DRY_RUN" -eq 1 ]; then
    total=0; done_cells=0
    while read -r replicate dataset condition mode system; do
        state=$(cell_state "$replicate" "$dataset" "$condition" "$mode" "$system")
        printf "  rep %s  %-9s %-11s meta=%-4s %-24s %s\n" "$replicate" "$dataset" "$condition" "$mode" "$system" "$state"
        total=$((total + 1)); [ "$state" = "done" ] && done_cells=$((done_cells + 1))
    done < <(cells)
    echo "$done_cells of $total cells done. Nothing was run (--dry-run)."
    exit 0
fi

# --- One campaign at a time ----------------------------------------------------
# FoxAI rebuilds the Neo4j graph for every claim: two campaigns sharing a Neo4j
# instance would overwrite each other's graph.
mkdir -p "$OUTPUT_ROOT"
LOCK="$OUTPUT_ROOT/.campaign.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "Another campaign seems to be running (lock: $LOCK, started by: $(cat "$LOCK/owner" 2>/dev/null))."
    echo "If none is running, remove that folder and start again."
    exit 1
fi
echo "$(hostname) pid $$ $(date -Is) $CONF" > "$LOCK/owner"
LLM_PID=""
cleanup() {
    [ -n "$LLM_PID" ] && kill "$LLM_PID" 2>/dev/null
    rm -rf "$LOCK"
}
trap cleanup EXIT
trap 'echo "Interrupted."; exit 130' INT TERM

# --- Model server --------------------------------------------------------------
if [ "$PREPARE_ONLY" -eq 0 ] && [ -n "$START_LLM_SERVER_CMD" ]; then
    echo "[Model server] starting: $START_LLM_SERVER_CMD"
    mkdir -p "$OUTPUT_ROOT/$QUARTER"
    bash -c "$START_LLM_SERVER_CMD" > "$OUTPUT_ROOT/$QUARTER/llm_server.log" 2>&1 &
    LLM_PID=$!
    waited=0
    until curl -sf --noproxy "$LLAMACPP_HOST" "http://$LLAMACPP_HOST:$LLM_MODEL_PORT/health" > /dev/null; do
        if ! kill -0 "$LLM_PID" 2>/dev/null; then
            echo "[Model server] stopped while loading. See $OUTPUT_ROOT/$QUARTER/llm_server.log"; exit 1
        fi
        if [ "$waited" -ge "$LLM_SERVER_WAIT_SECONDS" ]; then
            echo "[Model server] not ready after ${LLM_SERVER_WAIT_SECONDS}s."; exit 1
        fi
        sleep 10; waited=$((waited + 10))
    done
    echo "[Model server] ready."
fi

# --- Checks, robustness datasets, evidence pools -------------------------------
systems_for_check=$(for s in $SYSTEMS; do echo "${s#openweb_}"; done | sort -u | tr '\n' ' ')
check_args="--datasets $DATASETS --systems $systems_for_check"
[ "$PREPARE_ONLY" -eq 1 ] && check_args="$check_args --skip-services"
# shellcheck disable=SC2086
"$PYTHON" -m Evaluation.Setup.check_setup $check_args || { echo "Fix the problems above and start again."; exit 1; }

case " $METADATA_MODES " in
    *" True "*" False "*|*" False "*" True "*) POOL_METADATA="both" ;;
    *" True "*) POOL_METADATA="on" ;;
    *) POOL_METADATA="off" ;;
esac

need_generation=0
for dataset in $DATASETS; do
    for condition in $CONDITIONS; do
        [ "$condition" = "standard" ] && continue
        [ -f "$(tool dataset-path "$dataset" "$condition")" ] || need_generation=1
    done
done
if [ "$need_generation" -eq 1 ]; then
    echo "[Prepare] generating the robustness datasets..."
    "$PYTHON" -m Evaluation.Setup.generate_robustness_datasets || { echo "Generation failed."; exit 1; }
fi

# shellcheck disable=SC2086
"$PYTHON" -m Evaluation.Setup.build_evidence_pools --check \
    --datasets $DATASETS --conditions $CONDITIONS --metadata "$POOL_METADATA"
pools_state=$?
if [ "$pools_state" -eq 3 ] && [ "$REBUILD_POOLS" -eq 0 ]; then
    echo "The evidence pools listed above were built with other settings or from another"
    echo "dataset file. Results obtained with different pools are not comparable."
    echo "Start again with --rebuild-pools, and with a new OUTPUT_ROOT if results already exist."
    exit 1
fi
if [ "$pools_state" -ne 0 ] || [ "$REBUILD_POOLS" -eq 1 ]; then
    echo "[Prepare] building the evidence pools..."
    # shellcheck disable=SC2086
    "$PYTHON" -m Evaluation.Setup.build_evidence_pools \
        --datasets $DATASETS --conditions $CONDITIONS --metadata "$POOL_METADATA" \
        || { echo "Building the evidence pools failed."; exit 1; }
fi

if [ "$PREPARE_ONLY" -eq 1 ]; then
    echo "Preparation complete (--prepare-only): nothing was run."
    exit 0
fi

# --- Run -----------------------------------------------------------------------
failed=0; ran=0; skipped=0
while read -r replicate dataset condition mode system <&3; do
    run_dir="$OUTPUT_ROOT/$QUARTER/rep_$replicate"
    mkdir -p "$run_dir/logs" "$run_dir/graphs" "$run_dir/experiments_evidences"
    label="rep $replicate | $dataset | $condition | meta=$mode | $system"

    state=$(cell_state "$replicate" "$dataset" "$condition" "$mode" "$system" --reset-partial)
    if [ "$state" = "done" ]; then
        skipped=$((skipped + 1)); continue
    fi
    [ "$state" = "partial" ] && echo "[Resume] $label: incomplete rows removed, running the cell again."

    info=$(runner_info "$system"); module=${info%%|*}
    log="$run_dir/logs/${dataset}_${condition}_${mode}_${system}.log"
    echo "[Run] $label   ($(date '+%F %T'))"
    (
        export SQLDB_PATH="$run_dir/fact_checker.db"
        export GRAPHS_PATH="$run_dir/graphs"
        export EXPERIMENTS_EVIDENCES_PATH="$run_dir/experiments_evidences"
        export EXPERIMENT_REPLICATE="$replicate"
        export EXPERIMENT_ACTIVE_DATASET="$dataset"
        export EXPERIMENT_TYPE="$condition"
        cell_path=$(tool dataset-path "$dataset" "$condition")
        if [ "$dataset" = "FEVER" ]; then
            export FEVER_DATASET_PATH="$cell_path"
        else
            export AVERITEC_DATASET_PATH="$cell_path"
            [ "$mode" = "on" ] && export AVERITEC_USE_METADATA="True" || export AVERITEC_USE_METADATA="False"
        fi
        [ -f "$SQLDB_PATH" ] || "$PYTHON" init_db.py
        "$PYTHON" -m "$module"
    ) > "$log" 2>&1
    code=$?
    ran=$((ran + 1))

    state=$(cell_state "$replicate" "$dataset" "$condition" "$mode" "$system")
    if [ "$code" -ne 0 ] || [ "$state" != "done" ]; then
        failed=$((failed + 1))
        echo "[FAILED] $label (exit code $code, state: $state). Log: $log"
    fi
done 3< <(cells)

echo "=========================================================="
echo "Campaign $CAMPAIGN_NAME: $ran cells run, $skipped already done, $failed failed."
if [ "$failed" -gt 0 ]; then
    echo "Start the same command again to retry the failed cells."
    exit 1
fi
echo "Report:  $PYTHON -m Evaluation.Analysis.effectiveness_report --db $OUTPUT_ROOT --out $OUTPUT_ROOT/report_$CAMPAIGN_NAME"
echo "=========================================================="
