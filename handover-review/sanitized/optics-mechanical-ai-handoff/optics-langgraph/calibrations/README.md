# Real-Camera Calibrations & Read-Only Bring-up Notes

Zero robot motion occurs in this module (`motions_sent: 0`, `physical_verified: false`).
Offline workbench `.venv` stays unchanged; real-camera capture runs in an isolated `.venv-vision` environment (`opencv-contrib-python>=4.8`, `numpy`, `pydantic`).

## Verified Cameras on the Optical Bench

| Role | Model | Serial | Resolution | Calibration |
| --- | --- | --- | --- | --- |
| Overhead ArUco (`global_cam`) | Hikrobot `MV-CU120-10UC` (USB3 Vision) | `DB2616928` | `4024x3036` (`BayerRG8`) | `hikrobot_mv_cu120_10uc_DB2616928.npz` (`rms = 0.641 px`, `calibration_id = hik-calib-4d11a9921e35`) |
| Wrist laser screen (`wrist_cam`) | Intel RealSense `D435` | `251523020405` | `1280x720` RGB (`BGR8`) | Factory intrinsics verified (`fx=903.29, fy=902.38, ppx=649.92, ppy=366.83`, `coeffs=0`). Do **not** load the camera team's `SN 405622072637` NPZ on this unit; recalibrate with ChArUco (`7x5`, 30 mm / 22 mm) before sub-mm screen claims. |

## ArUco Component Map (`DICT_4X4_50`, `marker_mm = 96.5`)

- `ID 21` -> `M1` (Mirror)
- `ID 22` -> `M2` (Mirror)
- `ID 4` -> `BS` (Beamsplitter)

## Live Read-Only Capture Commands

### macOS Apple Silicon (`brew install aravis librealsense`)

Overhead Hikrobot only (no `sudo` required):
```bash
PYTHONPATH=handover-review/sanitized/optics-mechanical-ai-handoff/optics-langgraph \
.venv-vision/bin/python -m optics_graph.real_vision \
  --hik-calib handover-review/sanitized/optics-mechanical-ai-handoff/optics-langgraph/calibrations/hikrobot_mv_cu120_10uc_DB2616928.npz \
  --hik-serial DB2616928 \
  --marker-map "21=M1,22=M2,4=BS"
```

Overhead Hikrobot + Wrist D435 laser screen (`librealsense` requires `sudo` on macOS):
```bash
sudo PYTHONPATH=handover-review/sanitized/optics-mechanical-ai-handoff/optics-langgraph \
.venv-vision/bin/python -m optics_graph.real_vision \
  --hik-calib handover-review/sanitized/optics-mechanical-ai-handoff/optics-langgraph/calibrations/hikrobot_mv_cu120_10uc_DB2616928.npz \
  --hik-serial DB2616928 \
  --marker-map "21=M1,22=M2,4=BS" \
  --enable-d435 --screen M
```

## Remaining Steps Before Any Physical Arm Motion

1. Finish assembling the ArUco-framed laser screen (`IDs 0, 1, 2, 3`, size S/M/L) and run `--enable-d435` to verify live spot centroid readback.
2. On the lab host connected to the switch/robot VLAN, calibrate camera-to-table / hand-eye extrinsics (`T_robot_cam`) instead of guessing `frame_id="optical_table"`.
3. Run L1 contract dry-run -> L2 real IK/collision check -> L3 unloaded slow move before real component execution.
