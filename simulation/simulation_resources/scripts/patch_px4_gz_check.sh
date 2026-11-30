#!/bin/bash
# PX4's px4-rc.gzsim decides that the Gazebo world is ready by parsing "gz service -i" for "Service providers".
# On some setups (e.g., WSL2 with a large world) that discovery text never shows up although the world answers requests,
# so PX4 exits with "Timed out waiting for Gazebo world". This also accepts a successful scene/info request.
# Idempotent: safe to run on every start.
MARK="--reptype gz.msgs.Scene --timeout 2000"
for f in $(find /aas/github_apps/PX4-Autopilot -name px4-rc.gzsim -not -path "*/.git/*" 2>/dev/null); do
  if grep -q "$MARK" "$f"; then echo "[patch_px4_gz_check] already patched: $f"; continue; fi
  if ! grep -q 'grep -q "Service providers"; then' "$f"; then echo "[patch_px4_gz_check] pattern not found in $f (left unchanged)"; continue; fi
  sed -i 's#grep -q "Service providers"; then#grep -q "Service providers" || ${gz_command} service -s "/world/${PX4_GZ_WORLD}/scene/info" --reqtype gz.msgs.Empty --reptype gz.msgs.Scene --timeout 2000 --req "" >/dev/null 2>\&1; then#' "$f" \
    && echo "[patch_px4_gz_check] patched: $f" || echo "[patch_px4_gz_check] could not write $f"
done
exit 0
