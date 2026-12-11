#!/usr/bin/env python3
"""CLI entry point: keyboard teleoperation of the R5 dual-arm simulator.

Control chain lives in tools/teleop/controller.py (no robot_tasks dependency).
Simulation access lives in tools/teleop/r5_bridge.py (the ONLY robot_tasks user).
This file only wires them together.

Example:
    PYTHONPATH=src python tools/teleop_keyboard.py \
        --config configs/checks/tuojing_lab.toml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running directly: python tools/teleop_keyboard.py ...
sys.path.insert(0, str(Path(__file__).resolve().parent))

from teleop.controller import (  # noqa: E402
    ControlConfig,
    HELP,
    Keyboard,
    TeleopState,
    read_keys,
    self_test as controller_self_test,
)


def run(args):
    from teleop.r5_bridge import R5Bridge

    cfg = ControlConfig(
        step_m=args.step_m,
        rot_deg=args.rot_deg,
        hold_timeout_s=args.hold_timeout,
    )
    bridge = R5Bridge(
        args.config,
        gui=args.gui,
        timeout_s=args.timeout_s,
        jog_ticks=args.jog_ticks,
        gpu=args.gpu,
        stream_port=args.stream_port,
        stream_address=args.stream_address,
        stream_media_port=args.stream_media_port,
    ).open()

    arms = bridge.command_arms()
    if args.arm not in arms:
        bridge.close()
        raise SystemExit(f"arm {args.arm!r} not active; available: {arms}")

    viewer = None
    if args.viewer_port > 0:
        from teleop.viewer import BrowserViewer

        viewer = BrowserViewer(port=args.viewer_port).open()
        print(f"VIEWER http://127.0.0.1:{args.viewer_port}  (VSCode-forward this port, open in browser)", flush=True)

    from teleop.controller import intent_from

    state = TeleopState(cfg, arm=args.arm)
    web_mode = viewer is not None
    if args.stream_port > 0:
        addr = args.stream_address or "8.146.234.217"
        print(f"LIVESTREAM endpoint = {addr}:{args.stream_port}  (connect with Omniverse Kit Remote)", flush=True)
        media = args.stream_media_port or 47998
        print(f"LIVESTREAM media UDP = {media}  (forward this port via VSCode Remote UDP Tunnel)", flush=True)
    if web_mode:
        print("INPUT browser keyboard (keydown/keyup on the viewer page)", flush=True)
    print("TELEOP_READY " + HELP, flush=True)
    started = time.monotonic()
    steps = 0
    last_state_print = 0.0

    class _NoTTY:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    input_ctx = _NoTTY() if web_mode else Keyboard()
    try:
      with input_ctx as kb:
        while True:
            now = time.monotonic()
            if web_mode:
                arm, speed, held, grip = viewer.take_input(now, cfg.hold_timeout_s)
                grip_cmd = viewer.clear_grip()
                if grip_cmd is not None:
                    grip = grip_cmd
                pose = bridge.measured_pose(arm) if arm else None
                intent = intent_from(arm, speed, held.keys(), grip, cfg, pose)
            else:
                for ch in read_keys(kb.fd, cfg.poll_s):
                    if ch in ("\x03", "\x1b"):
                        raise KeyboardInterrupt
                    if ch in ("h", "H"):
                        print(HELP, end="", flush=True)
                    elif ch in ("p", "P"):
                        state.print_state = True
                    else:
                        state.key_down(ch, time.monotonic())
                state.expire(now)
                pose = bridge.measured_pose(state.arm) if state.arm else None
                intent = state.intent(now, pose)

            if (web_mode and now - last_state_print > 1.0) or (not web_mode and state.print_state):
                cur_arm = arm if web_mode else state.arm
                cur_speed = speed if web_mode else state.speed
                print(f"STATE arm={cur_arm} speed=x{cur_speed}", flush=True)
                last_state_print = now
                if not web_mode:
                    state.print_state = False

            if args.timeout_s and now - started >= args.timeout_s:
                print("TELEOP_STOP timeout", flush=True)
                break

            if intent is not None:
                try:
                    log = bridge.apply(intent)
                    steps += 1
                    if log:
                        print(f"STEP {steps} {log}", flush=True)
                        if viewer is not None:
                            if log.startswith("REJECT"):
                                # Surface IK/collision/reach failures on the web page so
                                # every viewer can see why a commanded jog did not move.
                                viewer.set_event(log)
                            elif viewer.event.get("kind") != "ok":
                                viewer.clear_event()
                except Exception as exc:
                    # Last-resort guard: no single bad step may kill the session.
                    print(f"STEP_ERROR {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                    if viewer is not None:
                        viewer.set_event(f"执行异常 {type(exc).__name__}: {str(exc)[:90]}")
                    try:
                        bridge.idle_step()
                    except Exception:
                        pass
            else:
                try:
                    bridge.idle_step()
                except Exception as exc:
                    print(f"IDLE_ERROR {type(exc).__name__}: {str(exc)[:120]}", flush=True)

            if viewer is not None:
                try:
                    viewer.publish(bridge.capture_rgb())
                except Exception:
                    pass  # viewer must never break the control loop
    except KeyboardInterrupt:
        print("\nTELEOP_STOP by user", flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        bridge.close()
    print(f"TELEOP_DONE steps={steps}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Hold keys to jog the selected R5 arm's end effector in its local frame.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  PYTHONPATH=src python tools/teleop_keyboard.py --config configs/tasks/l2_02_middle_book_extraction.toml\n"
            "  PYTHONPATH=src python tools/teleop_keyboard.py --config configs/tasks/l2_02_middle_book_extraction.toml --arm right --gui\n"
            "  python tools/teleop_keyboard.py --self-test   # offline, no Isaac Sim needed\n"
        ),
    )
    p.add_argument("--config", help="TOML config with the R5 arms active")
    p.add_argument("--arm", default="left", help="initial arm: left or right (L/R switches live)")
    p.add_argument("--gui", action="store_true", help="open Kit window (overrides headless)")
    p.add_argument("--step-m", type=float, default=0.012, help="metres per jog step at x1")
    p.add_argument("--rot-deg", type=float, default=3.0, help="degrees per jog step at x1")
    p.add_argument("--hold-timeout", type=float, default=0.60, help="key release timeout (s)")
    p.add_argument("--jog-ticks", type=int, default=24, help="control ticks to execute each jog step (longer = smoother)")
    p.add_argument("--timeout-s", type=float, default=0.0, help="auto-stop after N seconds (0=off)")
    p.add_argument("--gpu", type=int, default=None, help="active GPU index for simulation (runtime override, no config edit)")
    p.add_argument("--stream-port", type=int, default=0,
                   help="enable WebRTC livestream on this port (0=off); connect with Omniverse Kit Remote")
    p.add_argument("--stream-address", default="",
                   help="public endpoint address advertised to the WebRTC client (default: 8.146.234.217)")
    p.add_argument("--stream-media-port", type=int, default=0,
                   help="pin the WebRTC media UDP port (e.g. 47998) so VSCode needs to forward only one UDP port")
    p.add_argument("--viewer-port", type=int, default=0,
                   help="start a Viser browser viewer on this HTTP port (VSCode-forward it, open in browser; no Kit Remote needed)")
    p.add_argument("--self-test", action="store_true", help="offline control-chain checks; no Isaac Sim")
    args = p.parse_args(argv)

    if args.self_test:
        controller_self_test()
        return
    if not args.config:
        p.error("--config is required unless --self-test is given")
    if args.arm not in ("left", "right"):
        p.error("--arm must be left or right")
    run(args)


if __name__ == "__main__":
    main()
