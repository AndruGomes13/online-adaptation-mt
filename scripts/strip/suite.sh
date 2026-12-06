#!/usr/bin/env bash
# The strip benchmark: every condition below for one checkpoint, into logs/strip_suite/<suite>/<label>/.
# Usage: scripts/strip/suite.sh <checkpoint> <label> [more `oamt-strip run` options, e.g. --task <training task>]
# <suite> hashes this file, so changed conditions write to a new folder and results compare only within one.
# A condition whose result exists is skipped, so a re-run resumes after a crash.
set -euo pipefail
checkpoint=$1 label=$2
shift 2
extra=("$@")
out=logs/strip_suite/$(sha1sum "$0" | cut -c1-8)/$label
# every strip setting is spelled out, so a change of the defaults does not change the benchmark
common=(
  --speeds 0.25 0.5 0.75 1.0 --physics newton_mjwarp --repeats 4 --seed 42
  --overrides env.strip.pit_length=2.0 --overrides env.strip.pit_width=1.2 --overrides env.strip.ramp_length=0.3
  --overrides env.strip.side_ramp_length=0.0 --overrides env.strip.spawn_gap=1.5
  --overrides env.strip.finish_margin=0.5 --overrides env.strip.max_time=30.0
)
condition() {
  local name=$1
  shift
  [[ -f $out/$name.json ]] || uv run oamt-strip run "$checkpoint" "$out/$name.json" "${common[@]}" "$@" "${extra[@]}"
}

condition flat --num-envs 16 --overrides env.strip.ground=flat --overrides env.strip.pit_depth=0.1
# one sand condition keeps a run near an hour (a sand crossing takes up to ~5 min): deep, firm sand
condition firm_20cm --num-envs 1 --overrides env.strip.ground=firm_sand --overrides env.strip.pit_depth=0.2
