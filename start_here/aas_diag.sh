#!/bin/bash
# Collects what is needed to find out why the simulated drone does not take off.
# Run it in a second terminal WHILE the sim is up (e.g., while dqn_run.py / gym_run.py is waiting), then send the printed text.
# It only reads; the one thing it types is "commander check" into the PX4 shell (read-only report).
#
#   bash start_here/aas_diag.sh            # writes ~/aas_diag.txt as well
#   SIM=simulation-container-inst0 AIR=aircraft-container-inst0_1 bash start_here/aas_diag.sh

SIM=${SIM:-simulation-container-inst0}
AIR=${AIR:-aircraft-container-inst0_1}
OUT=${OUT:-$HOME/aas_diag.txt}

section() { echo; echo "################ $*"; }

# Last N lines of the first tmux pane of window $2 in container $1 (blank lines dropped; optional grep -E filter $4, $5 = invert)
pane() {
  docker exec -i "$1" bash -s -- "$2" "$3" "$4" "$5" <<'EOF'
win=$1; n=$2; pat=$3; inv=$4
p=$(tmux list-panes -a -F '#{pane_id} #{window_name}' 2>/dev/null | awk -v w="$win" '$2==w {print $1; exit}')
if [ -z "$p" ]; then echo "(no tmux pane for window $win)"; exit 0; fi
txt=$(tmux capture-pane -p -S -800 -t "$p" | grep -v '^$')
if [ -n "$pat" ] && [ "$inv" = "v" ]; then txt=$(printf '%s\n' "$txt" | grep -v -E "$pat");
elif [ -n "$pat" ]; then txt=$(printf '%s\n' "$txt" | grep -i -E "$pat"); fi
printf '%s\n' "$txt" | tail -n "$n"
EOF
}

{
echo "AAS diagnostics $(date)"

section "HOST: GPU, Docker, memory"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv 2>&1 | head -5
docker info 2>/dev/null | grep -i -E "runtimes|default runtime"
if command -v glxinfo >/dev/null 2>&1; then glxinfo -B 2>/dev/null | grep -i -E "renderer|OpenGL version"; else echo "(glxinfo not installed: sudo apt install -y mesa-utils)"; fi
echo "cpus: $(nproc)"; free -m | head -2

section "CONTAINERS"
docker ps --format '{{.Names}}  {{.Status}}'
if ! docker ps --format '{{.Names}}' | grep -q "^${SIM}$"; then echo "!! $SIM is not running: start the sim first, then run this again"; fi

section "GAZEBO: processes and speed"
docker exec "$SIM" bash -c 'ps aux | grep -E "gz sim" | grep -v grep | cut -c1-150'
WORLD=$(docker exec "$SIM" bash -c "gz topic -l 2>/dev/null | grep -o '^/world/[^/]*' | head -1 | cut -d/ -f3")
echo "world seen by gz topic: '${WORLD}'  (empty = Gazebo is not publishing the world)"
if [ -n "$WORLD" ]; then
  docker exec "$SIM" bash -c "timeout 10 gz topic -e -t /world/$WORLD/stats -n 1 2>/dev/null | grep -E 'paused|sec|real_time_factor'"
  echo "-- the service PX4 waits for (scene/info), timed:"
  docker exec -i "$SIM" bash -s -- "$WORLD" <<'EOF'
w=$1
s=$(date +%s%N)
gz service -s /world/$w/scene/info --reqtype gz.msgs.Empty --reptype gz.msgs.Scene --timeout 5000 --req "" > /tmp/scene_info.txt 2>&1
rc=$?
e=$(date +%s%N)
echo "scene/info: exit code $rc, took $(( (e - s) / 1000000 )) ms, reply $(wc -c < /tmp/scene_info.txt) bytes"
[ "$rc" != "0" ] && head -c 400 /tmp/scene_info.txt
s=$(date +%s%N)
gz service -i --service /world/$w/scene/info > /tmp/svc_i.txt 2>&1
e=$(date +%s%N)
echo "-- PX4's own check (gz service -i), $(( (e - s) / 1000000 )) ms, contains 'Service providers': $(grep -c 'Service providers' /tmp/svc_i.txt)"
head -c 300 /tmp/svc_i.txt
EOF
fi

section "PX4 (simulation container): is it running, what did it print"
if docker exec "$SIM" pgrep -x px4 >/dev/null 2>&1; then
  echo "px4 process: RUNNING"
else
  echo "px4 process: NOT RUNNING (it exited: see the last lines below; the pane restarts it every 3 s)"
fi
pane "$SIM" px4_sitl_1 40 "Waiting for Gazebo world" v

section "PX4 arming report (commander check / status)"
if docker exec "$SIM" pgrep -x px4 >/dev/null 2>&1; then
  docker exec -i "$SIM" bash -s <<'EOF'
p=$(tmux list-panes -a -F '#{pane_id} #{window_name}' | awk '$2=="px4_sitl_1" {print $1; exit}')
tmux send-keys -t "$p" "commander check" Enter
sleep 3
tmux send-keys -t "$p" "commander status" Enter
sleep 3
tmux capture-pane -p -S -80 -t "$p" | grep -v '^$' | tail -50
EOF
else
  echo "(skipped: PX4 is not running)"
fi

section "AIRCRAFT: takeoff script (gymnasium_setup.py)"
pane "$AIR" gymnasium 10

section "AIRCRAFT: autopilot interface (pre-flight flag, state)"
pane "$AIR" ap_interface 12 "pre.?flight|reject|FSM State|Offboard|takeoff"

section "SIM: zmq bridge"
pane "$SIM" zmq_bridge 8

echo
echo "End of diagnostics."
} 2>&1 | tee "$OUT"
echo "(also saved to $OUT)"
