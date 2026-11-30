#!/bin/bash
# PX4's px4-rc.gzsim calls the "gz" command line tool (gz service -i ...) to find out whether the Gazebo world is ready.
# In the tmux panes LD_LIBRARY_PATH lists the ROS/workspace Gazebo libraries first, and the older libgz-transport found there
# crashes the system gz tool ("undefined symbol ...ResolveServiceTypes"), so the check never succeeds and PX4 exits with
# "Timed out waiting for Gazebo world". Here the gz calls get the clean library path of the container image instead,
# and a successful scene/info request is accepted as well. Idempotent: safe to run on every start.
CLEAN_LD="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
for f in $(find /aas/github_apps/PX4-Autopilot/ROMFS /aas/github_apps/PX4-Autopilot/build/px4_sitl_default/etc -name px4-rc.gzsim 2>/dev/null); do
  if grep -q -e "LD_LIBRARY_PATH=${CLEAN_LD}" "$f"; then echo "[patch_px4_gz_check] already patched: $f"; continue; fi
  if ! grep -q -e 'service -i --service' "$f"; then echo "[patch_px4_gz_check] pattern not found in $f (left unchanged)"; continue; fi
  sed -i \
    -e 's#\${gz_command} service -i --service#env LD_LIBRARY_PATH='"${CLEAN_LD}"' ${gz_command} service -i --service#' \
    -e 's#grep -q "Service providers"; then#grep -q "Service providers" || env LD_LIBRARY_PATH='"${CLEAN_LD}"' ${gz_command} service -s "/world/${PX4_GZ_WORLD}/scene/info" --reqtype gz.msgs.Empty --reptype gz.msgs.Scene --timeout 2000 --req "" >/dev/null 2>\&1; then#' \
    "$f" && echo "[patch_px4_gz_check] patched: $f" || echo "[patch_px4_gz_check] could not write $f"
done
exit 0
