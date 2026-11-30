#!/usr/bin/env bash
# Everything the thesis needs, end to end, one step after another (each peaks at ~11-14 GB):
#   1 weekly    main analysis: pipeline, hyperparameter search (main K only), every K x seed,
#               model checks, MI and centrality tables
#   2 monthly   robustness: calendar months, main K, the weekly search's selection
#   3 text      robustness: with the text-derived features, main K, the weekly selection
#   4 mi        robustness: MI-selected features, main K, the weekly selection
#   5 activity  robustness: user features without the reply-based ones, main K, the weekly selection
#   6 shared    robustness: shared-thread network instead of replies, main K, the weekly selection
#               (~4 h from scratch: centralities and GATs on dense graphs; ~1.5 h when only
#               its MLP runs are new)
#   7 lag1      forecast: the network and features of week w predict the toxicity of week w + 1
#               (TARGET_LEAD=1), main K, the weekly selection
#   7b nmin    sensitivity: other minimum message counts per user-week ([targets]
#               min_messages_sensitivity), main K, the weekly selection
#   7c gajo    robustness of the toxicity measure: every message scored by the rebuilt hate classifier
#               of Gajo et al. 2023 (TARGET_SCORE=gajo; fine-tuning + ~40 min scoring, cached), main K,
#               the weekly selection; also its test-split F1 (step gajo_reproduction)
#   7d e11     the eleven Extremist Eleven traits as targets (TARGET_SCORE=extremist_eleven):
#               message scores (step extremist_eleven, ~1.6 h embedding from scratch, cached per
#               post), one run per trait, every condition and seed (~7 h from scratch)
#   9 tables    the weekly run again, all from cache: writes robustness.tex now that 2-7c exist
#  10 report    copies every table/figure the report uses from output/ into REPORT_DIR
# Settings come from config.toml (--config for another file). Its force_steps apply to steps 1
# and 2 only (main.py keeps the shared pipeline steps out of the later runs); empty it after a
# forced run, or the next run starts over.
#
#   nohup ./run_all.sh > /dev/null 2>&1 &        # ~25 h from scratch (with the Extremist Eleven); progress in output/logs/run_all_*/status.log
#   OUTPUT_ROOT=output/run-2026-11-12 ./run_all.sh  # into another output folder (copy the old one there
#                                                   # first to load its cached runs)
#   ./run_all.sh --config other.toml
#
# Stops at the first failed step: the later ones need the earlier ones' outputs. Refuses to run
# with uncommitted changes (ALLOW_DIRTY=1 to override), so git_commit in metrics.json is the code.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

CONFIG=config.toml
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG=$2; shift 2 ;;
        *) echo "unknown argument $1"; exit 2 ;;
    esac
done
export CONFIG=$(realpath "$CONFIG")
PYTHON=${PYTHON:-uv run python}
REPORT_DIR=${REPORT_DIR:-incels_report}

if [[ -n $(git status --porcelain --untracked-files=no) && -z ${ALLOW_DIRTY:-} ]]; then
    echo "Uncommitted changes: commit first (or ALLOW_DIRTY=1)."; git status --short; exit 1
fi

# The output folder as main.py resolves it (config work_root / output_root, or WORK_ROOT / OUTPUT_ROOT)
OUT=$($PYTHON -c "import main; print(main.OUTPUT_ROOT)" | tail -1) || exit 1
LOGS=$OUT/logs/run_all_$(date +%F_%H%M)
mkdir -p "$LOGS"
cp "$CONFIG" "$LOGS/config.toml"
echo "$(date '+%F %T') config $CONFIG, commit $(git rev-parse --short HEAD)$([[ -n $(git status --porcelain --untracked-files=no) ]] && echo ' (dirty)')" > "$LOGS/status.log"
echo "Logs in $LOGS"

step() {  # step <name> [VAR=value ...] <command ...>
    local name=$1; shift
    echo "$(date '+%F %T') start $name" >> "$LOGS/status.log"
    /usr/bin/time -v env "$@" > "$LOGS/$name.log" 2>&1
    local code=$?
    local wall=$(grep -oP 'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): \K.*' "$LOGS/$name.log")
    local peak=$(grep -oP 'Maximum resident set size \(kbytes\): \K\d+' "$LOGS/$name.log")
    echo "$(date '+%F %T') done  $name: exit $code, wall $wall, peak $((${peak:-0} / 1048576)) GB" >> "$LOGS/status.log"
    if [[ $code -ne 0 ]]; then
        echo "$(date '+%F %T') stopped: $name failed, see $LOGS/$name.log" >> "$LOGS/status.log"
        exit "$code"
    fi
}

step 1_weekly  TIME_PERIOD=1w  FEATURE_SET=metadata NETWORK=reply         TARGET_LEAD=0 $PYTHON main.py
step 2_monthly TIME_PERIOD=1mo FEATURE_SET=metadata NETWORK=reply         TARGET_LEAD=0 $PYTHON main.py
step 3_text    TIME_PERIOD=1w  FEATURE_SET=text     NETWORK=reply         TARGET_LEAD=0 $PYTHON main.py
step 4_mi      TIME_PERIOD=1w  FEATURE_SET=mi       NETWORK=reply         TARGET_LEAD=0 $PYTHON main.py
step 5_activity TIME_PERIOD=1w FEATURE_SET=activity NETWORK=reply         TARGET_LEAD=0 $PYTHON main.py
step 6_shared  TIME_PERIOD=1w  FEATURE_SET=metadata NETWORK=shared_thread TARGET_LEAD=0 $PYTHON main.py
step 7_lag1    TIME_PERIOD=1w  FEATURE_SET=metadata NETWORK=reply         TARGET_LEAD=1 $PYTHON main.py
# 7b: the same analysis with other message thresholds ([targets] min_messages_sensitivity)
for n in $($PYTHON -c "import main; print(*main.NMIN_SENSITIVITY)" | tail -1); do
    step 7_nmin$n TIME_PERIOD=1w FEATURE_SET=metadata NETWORK=reply TARGET_LEAD=0 MIN_MESSAGES_PER_WEEK=$n $PYTHON main.py
done
step 7_gajo     TIME_PERIOD=1w FEATURE_SET=metadata NETWORK=reply TARGET_LEAD=0 TARGET_SCORE=gajo $PYTHON main.py
step 7_e11      TIME_PERIOD=1w FEATURE_SET=metadata NETWORK=reply TARGET_LEAD=0 TARGET_SCORE=extremist_eleven $PYTHON main.py
step 9_tables  TIME_PERIOD=1w  FEATURE_SET=metadata NETWORK=reply TARGET_LEAD=0 FORCE_STEPS= $PYTHON main.py

# 10: the report's \input{tables/...} and \includegraphics{figures/...} that the pipeline writes
# (comments stripped, so commented-out or archived references are not copied);
# the rest (hand-made schematic, old mean_max_msg tables, proposal figures) is left as it is.
if [[ ! -d $REPORT_DIR ]]; then
    echo "$(date '+%F %T') report: no $REPORT_DIR, nothing copied" >> "$LOGS/status.log"
    echo "$(date '+%F %T') all done" >> "$LOGS/status.log"
    exit 0
fi
copied=0
missing=()
while read -r ref; do
    [[ $ref == *.* ]] || ref=$ref.tex
    case $ref in
        tables/*) src=$OUT/tables/weekly/${ref#tables/} ;;
        figures/*) src=$OUT/figures/weekly/${ref#figures/} ;;
    esac
    if [[ -f $src ]]; then
        cp "$src" "$REPORT_DIR/$ref" && copied=$((copied + 1))
    else
        missing+=("$ref")
    fi
done < <(grep -rh --include=*.tex '' "$REPORT_DIR" | sed 's/\(^\|[^\\]\)%.*/\1/' \
         | grep -oE '\\(input|includegraphics)(\[[^]]*\])?\{(tables|figures)/[^}]*\}' \
         | sed -E 's/.*\{(.*)\}/\1/' | sort -u)
echo "$(date '+%F %T') report: copied $copied files into $REPORT_DIR; not written by the pipeline, left as is: ${missing[*]:-none}" >> "$LOGS/status.log"
echo "$(date '+%F %T') all done" >> "$LOGS/status.log"
