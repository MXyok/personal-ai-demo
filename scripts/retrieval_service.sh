#!/usr/bin/env bash
# 检索问答 Web 的增删改查式服务管理：只管理本项目的调度器、Web 和索引，不触碰上游事件聚合。
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv_retrieval/bin/python"
CONFIG="${RETRIEVAL_CONFIG:-$ROOT/config/config.yaml}"
RUNDIR="$ROOT/data/retrieval"
LOGDIR="$ROOT/logs"
mkdir -p "$RUNDIR" "$LOGDIR"

SCHED_PID="$RUNDIR/scheduler.pid"
WEB_PID="$RUNDIR/web.pid"
SCHED_LOG="$LOGDIR/retrieval_scheduler.log"
WEB_LOG="$LOGDIR/retrieval_web.log"
PUBLIC_PORT="${RETRIEVAL_PUBLIC_PORT:-8765}"

is_ours() {
  local pid="$1" marker="$2"
  [ -n "${pid:-}" ] || return 1
  [ -r "/proc/$pid/cmdline" ] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q -- "$marker"
}

read_pid() { [ -f "$1" ] && tr -dc '0-9' < "$1" || true; }

port_in_use() {
  ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1$"
}

start_scheduler() {
  local pid; pid="$(read_pid "$SCHED_PID")"
  if is_ours "$pid" "tools.model_scheduler"; then
    echo "scheduler already running pid=$pid"
    return 0
  fi
  if port_in_use 8766; then
    echo "ERROR: port 8766 is already in use by another process; not killing it" >&2
    return 1
  fi
  nohup "$PY" -m tools.model_scheduler --config "$CONFIG" --host 127.0.0.1 --port 8766 >> "$SCHED_LOG" 2>&1 < /dev/null &
  echo $! > "$SCHED_PID"
  sleep 2
  if ! curl -fsS -m 5 http://127.0.0.1:8766/healthz >/dev/null; then
    echo "ERROR: scheduler failed to start; see $SCHED_LOG" >&2
    return 1
  fi
  echo "scheduler started pid=$(cat "$SCHED_PID") http://127.0.0.1:8766"
}

start_web() {
  local pid; pid="$(read_pid "$WEB_PID")"
  if is_ours "$pid" "web_app"; then
    echo "web already running pid=$pid"
    return 0
  fi
  local port="${RETRIEVAL_PORT:-8768}"
  if port_in_use "$port"; then
    echo "ERROR: port $port is already in use by another process; set RETRIEVAL_PORT to a free port" >&2
    return 1
  fi
  local host="${RETRIEVAL_HOST:-0.0.0.0}"
  nohup "$PY" -m web_app --config "$CONFIG" --host "$host" --port "$port" >> "$WEB_LOG" 2>&1 < /dev/null &
  echo $! > "$WEB_PID"
  for _ in $(seq 1 30); do
    if curl -fsS -m 3 "http://127.0.0.1:$port/api/health" >/dev/null 2>&1; then
      echo "web started pid=$(cat "$WEB_PID") internal http://$host:$port/"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: web failed to become healthy; see $WEB_LOG" >&2
  return 1
}

stop_one() {
  local name="$1" pidfile="$2" marker="$3"
  local pid; pid="$(read_pid "$pidfile")"
  if ! is_ours "$pid" "$marker"; then
    echo "$name not running (stale pid file)"
    rm -f "$pidfile"
    return 0
  fi
  echo "stopping $name pid=$pid"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pidfile"
      echo "$name stopped"
      return 0
    fi
    sleep 0.5
  done
  echo "WARN: $name did not exit in 10s; left running for manual inspection" >&2
  return 1
}

start_windows_proxy() {
  if ! command -v powershell.exe >/dev/null 2>&1; then
    echo "windows proxy: powershell.exe not available; skip"
    return 0
  fi
  if powershell.exe -NoProfile -Command "if (Test-NetConnection -ComputerName 127.0.0.1 -Port $PUBLIC_PORT -InformationLevel Quiet) { exit 0 } else { exit 1 }" >/dev/null 2>&1; then
    echo "windows LAN proxy already listening on $PUBLIC_PORT"
    return 0
  fi
  local ps1="C:\\Users\\wuwang\\wsl_lan_proxy.ps1"
  if [ ! -f /mnt/c/Users/wuwang/wsl_lan_proxy.ps1 ]; then
    ps1="D:\\work\\20261109手机意图识别\\scripts\\windows_lan_proxy.ps1"
  fi
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','$ps1' -WindowStyle Hidden" >/dev/null 2>&1 || true
  sleep 2
  if powershell.exe -NoProfile -Command "if (Test-NetConnection -ComputerName 127.0.0.1 -Port $PUBLIC_PORT -InformationLevel Quiet) { exit 0 } else { exit 1 }" >/dev/null 2>&1; then
    echo "windows LAN proxy started on $PUBLIC_PORT -> 127.0.0.1:8768"
  else
    echo "WARN: windows LAN proxy not listening on $PUBLIC_PORT; see scripts/windows_lan_proxy.ps1" >&2
  fi
}

stop_windows_proxy() {
  command -v powershell.exe >/dev/null 2>&1 || return 0
  powershell.exe -NoProfile -Command "Get-NetTCPConnection -LocalPort $PUBLIC_PORT -State Listen -ErrorAction SilentlyContinue | ForEach-Object { \$p=Get-Process -Id \$_.OwningProcess -ErrorAction SilentlyContinue; if (\$p -and \$p.ProcessName -eq 'powershell') { Stop-Process -Id \$p.Id -Force } }" >/dev/null 2>&1 || true
}

status() {
  local sp wp
  sp="$(read_pid "$SCHED_PID")"; wp="$(read_pid "$WEB_PID")"
  if is_ours "$sp" "tools.model_scheduler"; then
    echo "scheduler: RUNNING pid=$sp"
    curl -fsS -m 3 http://127.0.0.1:8766/healthz 2>/dev/null | head -c 500; echo
  else
    echo "scheduler: stopped"
  fi
  if is_ours "$wp" "web_app"; then
    echo "web: RUNNING pid=$wp"
    curl -fsS -m 3 http://127.0.0.1:8765/api/health 2>/dev/null | head -c 500; echo
  else
    echo "web: stopped"
  fi
  if command -v powershell.exe >/dev/null 2>&1 && powershell.exe -NoProfile -Command "if (Test-NetConnection -ComputerName 127.0.0.1 -Port $PUBLIC_PORT -InformationLevel Quiet) { exit 0 } else { exit 1 }" >/dev/null 2>&1; then
    echo "windows LAN proxy: RUNNING on 0.0.0.0:$PUBLIC_PORT -> 127.0.0.1:8768"
    echo "public URL: http://$(hostname -I | awk '{print $1}'):$PUBLIC_PORT/"
  else
    echo "windows LAN proxy: stopped (public URL unavailable)"
  fi
  echo "aggregation (独立进程):"
  ps -eo pid,etime,cmd | grep 'run.py.*--stage events' | grep -v grep || echo "  not running"
}

case "${1:-status}" in
  start)
    start_scheduler && start_web && start_windows_proxy
    ;;
  stop)
    stop_one web "$WEB_PID" "web_app" || true
    stop_one scheduler "$SCHED_PID" "tools.model_scheduler" || true
    stop_windows_proxy
    ;;
  restart)
    stop_one web "$WEB_PID" "web_app" || true
    stop_one scheduler "$SCHED_PID" "tools.model_scheduler" || true
    start_scheduler && start_web && start_windows_proxy
    ;;
  status) status ;;
  *)
    echo "usage: $0 {start|stop|restart|status}" >&2
    exit 2
    ;;
esac
