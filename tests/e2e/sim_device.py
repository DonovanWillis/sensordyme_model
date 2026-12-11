"""Run one virtual SensorDyme for the browser acceptance tests (tests/e2e/).

    python tests/e2e/sim_device.py --state-dir DIR --dashboard-port PORT \
        --factory FACTORY.json --device-index 0 [--role general] [--scenario drowsy] \
        [--backend http://127.0.0.1:PORT]

The real runtime (services/runtime.py via sim.device.VirtualDevice, the same
path as `python -m sim.virtual_device`) with a SIMULATED camera and scripted
perception: no real footage, no models beyond what the simulator itself loads.
What this adds over `python -m sim.virtual_device` is only what the journeys
need and that CLI does not expose:

  * --role: a device role other than config.yaml's (`general` lets the page's
    mode buttons switch module; the shipped `driver_safety` refuses them);
  * --device-index: which factory-provisioned device to be, so two devices can
    share one backend without sharing a device key;
  * nothing is printed about the device token. The test writes DIR/dashboard_token
    before starting this process and reads it from there.

Starting it again with the same --state-dir is a reboot (identity, mode and
pairing persist), as with sim.virtual_device.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tests/e2e/sim_device.py")
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--dashboard-port", type=int, required=True)
    parser.add_argument("--factory", required=True, help="factory.json written by `python -m sim.backend`")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--backend", default=None, help="backend URL (default: the factory's)")
    parser.add_argument("--role", default=None, help="device role override (core/roles.py)")
    parser.add_argument("--scenario", default="attentive")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from sim import scenario as scenarios
    from sim.device import VirtualDevice

    factory = json.loads(Path(args.factory).read_text())
    entry = factory["devices"][args.device_index]
    state_dir = Path(args.state_dir)
    first_boot = not (state_dir / "identity.json").exists()
    device = VirtualDevice(
        state_dir=state_dir,
        backend_url=args.backend or factory["backend_url"],
        scenario=scenarios.get(args.scenario),
        device_key=entry["device_key"] if first_boot else None,
        claim_code=entry["claim_code"] if first_boot else None,
        dashboard_port=args.dashboard_port,
        dashboard_host="127.0.0.1",
        log_level="warning",
        config_overrides={"role": args.role} if args.role else None,
    )
    # SIGTERM from the test is a normal power-off: the runtime installs its own
    # SIGTERM handler (systemd stop) and unwinds, closing the dashboard socket.
    print(f"e2e sim device: SIMULATED, scenario {args.scenario}, role {args.role or '(config)'}, "
          f"dashboard 127.0.0.1:{args.dashboard_port}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        device.run()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
