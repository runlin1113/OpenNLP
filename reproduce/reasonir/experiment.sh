#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/ReasonIR"

ACTION="${1:-status}"
POINTER="evidence/current_run.txt"

launch() {
    docker run -d \
        --user "$(id -u):$(id -g)" \
        --name "$RUN" \
        --gpus all \
        --ipc=host \
        --network none \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        -v "$PWD":/workspace \
        -w /workspace \
        reasonir:local \
        python -u scripts/retrieve_resumable.py \
        --run-id "$RUN" "$@"
}

if [[ "$ACTION" == "pilot" || "$ACTION" == "start" ]]; then

    if [[ -f "$POINTER" ]]; then
        OLD=$(cat "$POINTER")
        if [[ "$(docker inspect -f '{{.State.Running}}' "$OLD" 2>/dev/null || true)" == "true" ]]; then
            echo "Experiment already running: $OLD"
            exit 1
        fi
    fi

    if [[ "$ACTION" == "pilot" ]]; then
        RUN="reasonir_pilot_$(date +%Y%m%d_%H%M%S)"
        launch --pilot --budget 5
    else
        RUN="reasonir_full_$(date +%Y%m%d_%H%M%S)"
        launch
    fi

    echo "$RUN" > "$POINTER"
    echo "RUN: $RUN"
    exit 0
fi

RUN=$(cat "$POINTER")

case "$ACTION" in
    logs)
        docker logs -f "$RUN"
        ;;

    stop)
        docker stop -t 30 "$RUN"
        ;;

    resume)
        if [[ "$(docker inspect -f '{{.State.Running}}' "$RUN" 2>/dev/null || true)" == "true" ]]; then
            echo "Experiment already running"
            exit 1
        fi

        if docker inspect "$RUN" >/dev/null 2>&1; then
            docker logs --timestamps "$RUN" \
                > "results/supplement_runs/$RUN/container_$(date +%Y%m%d_%H%M%S).log" 2>&1
            docker rm "$RUN"
        fi

        if [[ "$RUN" == reasonir_pilot_* ]]; then
            launch --pilot --resume
        else
            launch --resume
        fi
        ;;

    status)
        echo "===== RUN: $RUN ====="
        docker ps -a --filter "name=^/${RUN}$"

        python3 - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

p = Path("results/supplement_runs") / sys.argv[1]

if not p.exists():
    print("Run directory not created yet")
    raise SystemExit

config = json.loads((p / "config.json").read_text())

files = list(p.glob("*/ */checkpoints/*.json".replace(" ", "")))

target = 19 if config["pilot"] else 2768

rows = [json.loads(f.read_text()) for f in files]

print("Completed queries:", len(rows), "/", target)
print("Progress:", round(100 * len(rows) / target, 2), "%")

if rows:
    times = [
        r["query_encoding"]["seconds"] +
        r["retrieval"]["seconds"]
        for r in rows
    ]

    avg = sum(times) / len(times)

    print("Average query seconds:", round(avg, 3))
    print("Measured query seconds:", round(sum(times), 2))
    print("Rough remaining query minutes:",
          round(max(0, target-len(rows))*avg/60, 2))
    print("Estimate excludes startup and cache audits")

print("Completed domain runs:",
      len(list(p.glob("*/*/completed.json"))))
PY
        ;;

    *)
        echo "Usage: bash experiment.sh {pilot|start|stop|resume|status|logs}"
        exit 1
        ;;
esac
