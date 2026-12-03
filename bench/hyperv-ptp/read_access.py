import errno
import os
import stat
import sys
import time
from pathlib import Path


def report_error(stage, path, error):
    print(f"{stage} {path} errno={error.errno} "
          f"({errno.errorcode.get(error.errno, '?')}): {error.strerror}")


def main():
    status_fields = ("Uid:", "Gid:", "Groups:", "CapEff:", "NoNewPrivs:", "Seccomp:")
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(status_fields):
            print(line)

    for clock_name in sorted(Path("/sys/class/ptp").glob("ptp*/clock_name")):
        try:
            name = clock_name.read_text().strip()
        except OSError as error:
            report_error("read clock_name", clock_name, error)
            continue
        print(f"{clock_name}={name}")
        if name != "hyperv":
            continue

        device = Path("/dev") / clock_name.parent.name
        try:
            info = device.stat()
            print(f"{device} mode={stat.filemode(info.st_mode)} "
                  f"uid={info.st_uid} gid={info.st_gid} "
                  f"rdev={os.major(info.st_rdev)}:{os.minor(info.st_rdev)}")
        except OSError as error:
            report_error("stat", device, error)

        try:
            fd = os.open(device, os.O_RDONLY | os.O_CLOEXEC)
        except OSError as error:
            report_error("open O_RDONLY", device, error)
            return 1
        try:
            clock_id = ((~fd) << 3) | 3
            timestamp_ns = time.clock_gettime_ns(clock_id)
            print(f"clock_gettime device={device} clock_id={clock_id} "
                  f"timestamp_ns={timestamp_ns}")
            return 0
        except OSError as error:
            report_error("clock_gettime", device, error)
            return 1
        finally:
            os.close(fd)

    print("No clock_name=hyperv in /sys/class/ptp/ptp*/clock_name")
    return 2


if __name__ == "__main__":
    sys.exit(main())
