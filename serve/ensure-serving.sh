#!/usr/bin/env bash
# ensure-serving.sh -- guarantee :8000 is serving THE INTENDED CONFIG, and nothing else.
#
#   fp8 weights + fp8 KV + attn_stages=1 + 262144 window + MTP-3, restart=always
#   -> ~71 t/s short, 59-63 t/s at 175k, needle 5/5 @180k, 0 GPU faults
#
# WHY THIS EXISTS -- a trap you probably also have:
#   Our previous recovery script ran `env -u MAXLEN ... bash serve.sh`. That strips MAXLEN, so it
#   fell back to the launcher's *default* window (184320) and to the stock attention kernel. Every
#   recovery therefore silently reverted BOTH the context window AND the one-line kernel patch --
#   and the box came back reporting perfectly healthy while quietly 78k narrower and ~40% slower at
#   long context. The script was not wrong when it was written; it just outlived the config it knew
#   about. **If your recovery path relies on a launcher default, you have this bug.**
#
# The lesson generalises: pass every value that matters EXPLICITLY, then read it back from the
# container. A launcher that prints "262144" proves nothing about what the container was started
# with.
#
# IDEMPOTENT BY DESIGN: if the running engine already matches spec it exits 0 without touching it.
# Only a mismatch (or nothing serving) triggers a rebuild. Safe to run at any time, from cron, or
# by hand after a reboot -- it will not gratuitously restart a good engine.
#
#   ensure-serving.sh            verify; rebuild only if wrong
#   ensure-serving.sh --check    verify only, never rebuild (exit 1 if wrong)
#   ensure-serving.sh --force    rebuild unconditionally
#
# TEST IT WITH A NEGATIVE CONTROL before you trust it. A checker that only ever prints PASS is
# worse than no checker. Copy it with a deliberately wrong WANT_MAXLEN and confirm --check fails.
set -uo pipefail

CTR=qwen27b-vllm
LAUNCHER="$HOME/serve.sh"
WANT_MAXLEN=262144
WANT_KV=fp8
UA_PATH=/opt/venv/lib64/python3.12/site-packages/aiter/ops/triton/attention/unified_attention.py
TRIES="${TRIES:-3}"
OUT="${LOGDIR:-$HOME/vllm-logs}"; mkdir -p "$OUT"
LOG="$OUT/ensure-serving-256k.log"

MODE=ensure
case "${1:-}" in
  --check) MODE=check ;;
  --force) MODE=force ;;
  "") ;;
  *) echo "usage: $0 [--check|--force]" >&2; exit 64 ;;
esac

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
health() { curl -4 -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null; }

[ -f "$LAUNCHER" ] || { say "ABORT: keeper launcher missing: $LAUNCHER"; exit 90; }

# Read the running engine's ACTUAL config back from podman, not from any launcher echo. A launcher
# printing "262144" proves nothing about what the container was started with.
verify() {
  local why=""
  podman ps --format '{{.Names}}' | grep -qx "$CTR" || { echo "no container serving"; return 1; }
  [ "$(health)" = "200" ] || { echo "container up but /health != 200"; return 1; }

  local cmd maxlen kv marker restart
  cmd=$(podman inspect "$CTR" --format '{{.Config.Cmd}}' 2>/dev/null)
  maxlen=$(echo "$cmd" | tr ' ' '\n' | grep -A1 -x -- '--max-model-len' | tail -1)
  kv=$(echo "$cmd" | tr ' ' '\n' | grep -A1 -x -- '--kv-cache-dtype' | tail -1)
  restart=$(podman inspect "$CTR" --format '{{.HostConfig.RestartPolicy.Name}}' 2>/dev/null)
  # `grep -c` prints 0 AND exits 1 on no-match; swallow the exit inside the container and take one
  # line, or this check reads as "0\n0" and every comparison below silently fails.
  marker=$(podman exec "$CTR" sh -c "grep -c 'STAGES-1 EXPERIMENT' $UA_PATH || true" 2>/dev/null | head -1 | tr -dc '0-9')
  marker=${marker:-0}

  [ "$maxlen" = "$WANT_MAXLEN" ] || why="$why max-model-len=$maxlen(want $WANT_MAXLEN);"
  [ "$kv" = "$WANT_KV" ]         || why="$why kv-cache-dtype=$kv(want $WANT_KV);"
  [ "$marker" != "0" ]           || why="$why attn_stages=1 patch NOT mounted;"
  [ "$restart" = "always" ]      || why="$why restart=$restart(want always);"

  [ -z "$why" ] || { echo "$why"; return 1; }
  echo "maxlen=$maxlen kv=$kv stages1_marker=$marker restart=$restart"
  return 0
}

say "=========================================================="
detail=$(verify) && matched=1 || matched=0

if [ "$MODE" = check ]; then
  if [ "$matched" = 1 ]; then say "✅ CHECK PASS -- $detail"; exit 0
  else say "❌ CHECK FAIL --$detail"; exit 1; fi
fi

if [ "$matched" = 1 ] && [ "$MODE" != force ]; then
  say "✅ already serving the keeper -- $detail (no action taken)"
  say "=========================================================="
  exit 0
fi
[ "$matched" = 1 ] && say "--force given; rebuilding a config that already matches" \
                   || say "MISMATCH --$detail  -> rebuilding"

for i in $(seq 1 "$TRIES"); do
  say "--- attempt $i/$TRIES ---"
  podman rm -f "$CTR" >/dev/null 2>&1 || true
  sleep 3
  # Pass the window and restart policy EXPLICITLY. The launchers all default MAXLEN to 184320;
  # relying on a default is exactly the trap this script exists to close.
  MAXLEN="$WANT_MAXLEN" KVDTYPE="$WANT_KV" RESTART=always bash "$LAUNCHER" >>"$LOG" 2>&1 || {
    say "  launch command failed"; continue; }

  # The launcher can take ~40 s before the container exists; do not treat that gap as death.
  t0=$(date +%s); ok=""
  while true; do
    el=$(( $(date +%s) - t0 ))
    [ "$el" -gt 900 ] && { say "  boot timeout ${el}s"; break; }
    [ "$(health)" = "200" ] && { ok=1; say "  healthy after ${el}s"; break; }
    if [ "$el" -gt 90 ] && ! podman ps --format '{{.Names}}' | grep -qx "$CTR"; then
      say "  container exited during boot (${el}s)"; break
    fi
    sleep 10
  done
  [ -z "$ok" ] && continue

  if ! detail=$(verify); then
    say "  attempt $i: booted but config is wrong --$detail"; continue
  fi

  # Coherence: a healthy port and a correct flag set still do not prove the engine emits sense.
  # This exact stack has booted "healthy" and produced a !!!!! flood (PYTORCH_ALLOC_CONF).
  gate=$(curl -4 -s -m 120 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.6-35b","messages":[{"role":"user","content":"Reply with exactly: GATE-OK-7719"}],"max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip())' 2>/dev/null)
  if [ "$gate" != "GATE-OK-7719" ]; then
    say "  attempt $i: COHERENCE FAIL (got: ${gate:0:60}) -- will not leave a BAD engine up"
    continue
  fi

  say "✅ attempt $i: keeper serving on :8000 -- $detail, coherence OK"
  say "=========================================================="
  exit 0
done

podman rm -f "$CTR" >/dev/null 2>&1 || true
say "❌ no good engine in $TRIES attempts. :8000 deliberately left EMPTY."
say "   (never serve an un-gated or known-BAD engine -- an empty port is a visible failure,"
say "    a silently-wrong engine is not)"
say "=========================================================="
exit 1
