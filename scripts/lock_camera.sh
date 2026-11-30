#!/usr/bin/env bash
# Lock webcam exposure, white balance and gain with v4l2-ctl so the camera's
# automatic adjustments do not swamp the tiny colour changes rPPG measures.
#
# Only controls the camera actually reports are touched (names differ between
# kernel/driver versions, e.g. auto_exposure vs exposure_auto).
#
# Usage:
#   scripts/lock_camera.sh [-d /dev/video0] [--exposure N] [--wb KELVIN] [--gain N]
#                          [--plf 50|60|off] [--dry-run]
#   scripts/lock_camera.sh --list            # show what the camera supports
#   scripts/lock_camera.sh --reset           # back to automatic
#
# Tip: let the camera auto-adjust under your normal lighting first, then run this
# without --exposure/--wb to freeze the current values.

set -euo pipefail

DEV=/dev/video0
EXPOSURE="" WB="" GAIN="" PLF="50" MODE=lock DRY=0

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--device) DEV="$2"; shift 2 ;;
        --exposure) EXPOSURE="$2"; shift 2 ;;
        --wb) WB="$2"; shift 2 ;;
        --gain) GAIN="$2"; shift 2 ;;
        --plf) PLF="$2"; shift 2 ;;
        --reset) MODE=reset; shift ;;
        --list) MODE=list; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v v4l2-ctl >/dev/null || { echo "v4l2-ctl not found (install v4l-utils)" >&2; exit 1; }
[[ -e "$DEV" || -n "${LOCK_CAMERA_SKIP_DEVCHECK:-}" ]] || {
    echo "no camera at $DEV. Available devices:" >&2
    v4l2-ctl --list-devices >&2 || true
    exit 1
}

CTRLS=$(v4l2-ctl -d "$DEV" --list-ctrls 2>/dev/null) || { echo "cannot query $DEV" >&2; exit 1; }

if [[ $MODE == list ]]; then
    echo "$CTRLS"
    exit 0
fi

has() { grep -qE "^[[:space:]]*$1[[:space:]]+0x" <<<"$CTRLS"; }
first() { for c in "$@"; do if has "$c"; then echo "$c"; return; fi; done; }
get() { v4l2-ctl -d "$DEV" --get-ctrl="$1" | awk -F': ' '{print $2}'; }
set_ctrl() {
    echo "  $1=$2"
    if [[ $DRY == 0 ]]; then
        v4l2-ctl -d "$DEV" --set-ctrl="$1=$2" || echo "  (failed to set $1)" >&2
    fi
}

AE=$(first auto_exposure exposure_auto)
EXP=$(first exposure_time_absolute exposure_absolute)
EXP_PRIO=$(first exposure_dynamic_framerate exposure_auto_priority)
AWB=$(first white_balance_automatic white_balance_temperature_auto)
WBT=$(first white_balance_temperature)
AGAIN=$(first gain_automatic autogain)
GAINC=$(first gain)
BLC=$(first backlight_compensation)
PLFC=$(first power_line_frequency)
AF=$(first focus_automatic_continuous focus_auto)

echo "camera: $DEV"
if [[ $MODE == reset ]]; then
    echo "restoring automatic controls:"
    [[ -n $AE ]] && set_ctrl "$AE" 3          # aperture priority (auto)
    [[ -n $EXP_PRIO ]] && set_ctrl "$EXP_PRIO" 1
    [[ -n $AWB ]] && set_ctrl "$AWB" 1
    [[ -n $AGAIN ]] && set_ctrl "$AGAIN" 1
    [[ -n $AF ]] && set_ctrl "$AF" 1
    exit 0
fi

echo "locking controls:"
# Read the values the auto algorithms settled on before switching them off.
[[ -n $EXP && -z $EXPOSURE ]] && EXPOSURE=$(get "$EXP")
[[ -n $WBT && -z $WB ]] && WB=$(get "$WBT")
[[ -n $GAINC && -z $GAIN ]] && GAIN=$(get "$GAINC")

[[ -n $AE ]] && set_ctrl "$AE" 1                 # 1 = manual mode
[[ -n $EXP_PRIO ]] && set_ctrl "$EXP_PRIO" 0     # keep frame rate constant
[[ -n $EXP && -n $EXPOSURE ]] && set_ctrl "$EXP" "$EXPOSURE"
[[ -n $AWB ]] && set_ctrl "$AWB" 0
[[ -n $WBT && -n $WB ]] && set_ctrl "$WBT" "$WB"
[[ -n $AGAIN ]] && set_ctrl "$AGAIN" 0
[[ -n $GAINC && -n $GAIN ]] && set_ctrl "$GAINC" "$GAIN"
[[ -n $BLC ]] && set_ctrl "$BLC" 0
[[ -n $AF ]] && set_ctrl "$AF" 0
if [[ -n $PLFC ]]; then
    case "$PLF" in 50) set_ctrl "$PLFC" 1 ;; 60) set_ctrl "$PLFC" 2 ;; off) set_ctrl "$PLFC" 0 ;; esac
fi

missing=()
for want in "exposure lock:$AE" "white balance lock:$AWB"; do
    [[ -z ${want#*:} ]] && missing+=("${want%%:*}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "warning: camera has no control for: ${missing[*]}" >&2
fi
echo "done. Check with: $0 --list -d $DEV"
