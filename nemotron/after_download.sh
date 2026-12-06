#!/bin/bash
# Waits for a follow-mode VOD download to merge, then transcribes it with Nemotron on GPU0 and stops the server.
# Usage: after_download.sh <download log> <download pid> <merged wav> <label>
# Pass "-" as the pid to skip waiting and use an already merged wav.
# Writes progress to logs/<label>.status; the last line is DONE or FAILED <reason>.
set -u
ROOT=/data/caster-yap-cost
DL_LOG=$1 DL_PID=$2 WAV=$3 LABEL=$4
STATUS=$ROOT/logs/$LABEL.status
cd $ROOT
say() { echo "$(date '+%F %T') $*" >> $STATUS; }
fail() { say "FAILED $*"; exit 1; }

[ "$DL_PID" = "-" ] && say "not waiting for a download, using $WAV"
[ "$DL_PID" = "-" ] || say "waiting for download pid $DL_PID to merge"
until [ "$DL_PID" = "-" ] || grep -q "^Merged .* fragments" "$DL_LOG"; do
  grep -q "Traceback" "$DL_LOG" && fail "download raised an exception, see $DL_LOG"
  kill -0 "$DL_PID" 2>/dev/null || { grep -q "^Merged .* fragments" "$DL_LOG" && break; fail "download exited without merging"; }
  sleep 60
done
[ -f "$WAV" ] || fail "merged wav $WAV missing"
[ "$DL_PID" = "-" ] || say "merged: $(grep '^Merged' "$DL_LOG" | tail -1)"

FLAC=$ROOT/audio/${LABEL}_16k_mono.flac
dl-venv/bin/ffmpeg -v error -y -i "$WAV" -ac 1 -ar 16000 -c:a flac "$FLAC" || fail "ffmpeg conversion"
say "converted to $FLAC ($(du -h "$FLAC" | cut -f1))"

SERVER_PID=""
if ! curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
  MAX_AUDIO_MIN=15 MAX_MODEL_LEN=32768 setsid ./serve.sh FP8 > logs/serve-$LABEL.log 2>&1 < /dev/null &
  SERVER_PID=$!
  say "started vLLM server pid $SERVER_PID"
  for _ in $(seq 90); do
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
    kill -0 $SERVER_PID 2>/dev/null || fail "vLLM server exited, see logs/serve-$LABEL.log"
    sleep 10
  done
  curl -sf http://127.0.0.1:8000/v1/models > /dev/null || fail "vLLM server not ready after 15 min"
fi
say "server ready, transcribing"

nemo-speech/.venv/bin/python -u transcribe_nemotron.py "$FLAC" --label "$LABEL" --out-dir out \
  --max-chunk-min 15 --overlap-min 4 > logs/transcribe-$LABEL.log 2>&1
rc=$?
if [ -n "$SERVER_PID" ]; then
  kill -- -$SERVER_PID 2>/dev/null || kill $SERVER_PID
  say "stopped vLLM server"
fi
[ $rc -eq 0 ] || fail "transcription exited $rc, see logs/transcribe-$LABEL.log"
say "DONE out/${LABEL}_nemotron.json"
