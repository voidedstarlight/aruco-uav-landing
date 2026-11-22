#!/usr/bin/env python3
"""Record the Pi 5's EXT5V_V input rail twice per second."""

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import time


INTERVAL = 0.5
CHANNEL = re.compile(r"^\s*EXT5V_V\s+volt\(\d+\)\s*=\s*(\d+(?:\.\d+)?)V\s*$", re.M)


def read_voltage(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=2)
    match = CHANNEL.search(result.stdout)
    if result.returncode or not match:
        detail = result.stderr.strip() or result.stdout.strip() or "empty response"
        raise RuntimeError(f"EXT5V_V read failed: {detail}")
    return match[1]


def main():
    command = ["/usr/bin/vcgencmd", "pmic_read_adc", "EXT5V_V"]
    if not os.access("/dev/vcio", os.R_OK | os.W_OK):
        command = ["/usr/bin/sudo", "-n", *command]

    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    directory = state / "pi-supply-voltage"
    directory.mkdir(parents=True, exist_ok=True)
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    with (directory / f"{boot_id}.csv").open("a", newline="", buffering=1) as log:
        writer = csv.writer(log)
        if log.tell() == 0:
            writer.writerow(["utc", "monotonic_s", "supply_v"])
        deadline = time.monotonic()
        while True:
            started = time.monotonic()
            utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            voltage = read_voltage(command)
            writer.writerow([utc, f"{started:.6f}", voltage])
            deadline += INTERVAL
            now = time.monotonic()
            if deadline < now:
                # Skip missed slots when the sensor stalls.
                deadline += (int((now - deadline) / INTERVAL) + 1) * INTERVAL
            time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
