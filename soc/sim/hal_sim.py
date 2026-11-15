#!/usr/bin/env python3
"""HAL test in the emulated Zynq (#13): ARM Linux under QEMU, the accelerator as a SystemC model.

Boots the guest with the shared Xilinx QEMU (qemu-boot --cosim), attaches the SystemC platform,
logs in over the serial console, copies llama-cli, the driver, the model and
soc/tests/hal_transcript_test.sh into the guest over HTTP (the guest reaches the host at 10.0.2.2),
loads the driver and runs the transcript test (stock path vs HAL on vs HAL validate).
Exits 0 only if the test passes in the guest. Everything is cleaned up on exit.

Run on an LRC host. Build first: make -C soc/sim/part3/dot_product_dma platform driver
and cross-build llama-cli with -DGGML_SOC_ACCEL=ON and ultra96_toolchain.cmake (soc/sim/README.md).
"""
import argparse
import getpass
import http.server
import os
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QEMU_BOOT = "/home/projects/gerstl/ece382m/qemu-boot"
IMAGES = "/home/projects/gerstl/ece382m/images/linux"
# llama-cli writes to its controlling terminal (the serial console) when it has one, so give the test its own session
NO_TTY = "python3 -c 'import os,subprocess,sys; sys.exit(subprocess.call(sys.argv[1:], preexec_fn=os.setsid))'"
PASSWORD = "Sim-Pass-9x"  # set on first login; the disk image is a throwaway copy, so it is not a secret


class Console:
    """The guest's serial console: QEMU's stdin and stdout."""

    def __init__(self, proc, log):
        self.proc, self.log, self.buf = proc, log, bytearray()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            data = self.proc.stdout.read1(4096)
            if not data:
                return
            self.buf.extend(data)
            self.log.write(data)

    def send(self, text):
        self.proc.stdin.write(text.encode())
        self.proc.stdin.flush()

    def expect(self, pattern, timeout, start=0):
        rx = re.compile(pattern.encode() if isinstance(pattern, str) else pattern)
        end = time.time() + timeout
        while time.time() < end:
            m = rx.search(bytes(self.buf), start)
            if m:
                return m
            if self.proc.poll() is not None:
                raise RuntimeError("QEMU exited")
            time.sleep(0.5)
        raise TimeoutError("timeout waiting for %r; console tail: %r" % (pattern, bytes(self.buf)[-400:]))

    def run(self, cmd, timeout):
        """Run a shell command in the guest, return (exit code, output)."""
        start = len(self.buf)
        # the marker is built by the shell, so the echoed command line cannot match it
        self.send('%s; echo "__DONE_"$?"__"\n' % cmd)
        m = self.expect(r"__DONE_(\d+)__", timeout, start)
        out = bytes(self.buf)[start:m.start()].decode(errors="replace").replace("\r", "")
        return int(m.group(1)), out


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def serve(directory, port):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=directory, **k)

        def log_message(self, format, *args):
            pass

    handler = Quiet
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True, type=Path, help="ARM llama-cli built with -DGGML_SOC_ACCEL=ON")
    ap.add_argument("--model", required=True, type=Path, help="TinyStories Q8_0 GGUF (QEMU is slow, keep it small)")
    ap.add_argument("--driver", type=Path, default=HERE / "part3/dot_product_dma/driver/dp_accel_dma.ko")
    ap.add_argument("--platform", type=Path, default=HERE / "part3/dot_product_dma/bin/zynqmp_dma",
                    help="SystemC platform binary")
    ap.add_argument("--no-driver", action="store_true", help="do not load the driver: the HAL must fall back to the CPU")
    ap.add_argument("--tokens", type=int, default=10)
    ap.add_argument("--images", default=IMAGES)
    ap.add_argument("--workdir", type=Path, default=Path("/misc/scratch") / getpass.getuser() / "soc-sim" / time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--port", type=int, default=0, help="host HTTP port for file transfer (default: any free)")
    ap.add_argument("--boot-timeout", type=int, default=300)
    ap.add_argument("--test-timeout", type=int, default=3600)
    ap.add_argument("--keep-going", action="store_true", help="leave QEMU running after the test (debugging)")
    args = ap.parse_args()

    for p in (args.cli, args.model, args.platform) + (() if args.no_driver else (args.driver,)):
        if not p.is_file():
            sys.exit("hal_sim: missing %s" % p)
    wd = args.workdir
    (wd / "tmp").mkdir(parents=True)
    (wd / "images").mkdir()
    shutil.copytree(args.images, wd / "images/linux", symlinks=True, copy_function=lambda s, d, **k: (
        shutil.copy(s, d) if s.endswith(".wic") else os.symlink(os.path.realpath(s), d)))  # QEMU writes to the .wic
    stage = wd / "stage"
    stage.mkdir()
    for src, name in ((args.cli, "llama-cli"), (args.model, "model.gguf"), (args.driver, "dp_accel_dma.ko"),
                      (HERE.parent / "tests/hal_transcript_test.sh", "hal_transcript_test.sh")):
        if src.is_file():
            shutil.copy(src, stage / name)
    srv = serve(str(stage), args.port)
    port = srv.server_address[1]

    log = open(wd / "console.log", "wb", buffering=0)
    procs = []
    rc = 1
    try:
        q = subprocess.Popen([QEMU_BOOT, "--cosim", "1000000"], cwd=wd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(q)
        con = Console(q, log)
        sock = wd / "tmp/qemu-rport-_amba@0_cosim@0"
        end = time.time() + 60
        while not sock.exists() and time.time() < end:
            time.sleep(1)
        sc = subprocess.Popen([str(args.platform), "unix:./tmp/qemu-rport-_amba@0_cosim@0", "1000000"], cwd=wd,
                              stdout=open(wd / "systemc.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(sc)

        t0 = time.time()
        con.expect(r"login: ", args.boot_timeout)
        say("hal_sim: guest up after %.0f s" % (time.time() - t0))
        time.sleep(2)
        # first login of the petalinux user forces a password change (no initial password)
        con.send("petalinux\n")
        con.expect(r"New password: ", 20)
        con.send(PASSWORD + "\n")
        con.expect(r"Retype new password: ", 20)
        con.send(PASSWORD + "\n")
        con.expect(r"~\$ ", 90)  # a successful change logs the user straight in
        time.sleep(2)
        con.send("sudo -s\n")
        con.expect(r"[Pp]assword[^\n]*: ", 30)
        con.send(PASSWORD + "\n")
        time.sleep(3)
        code, out = con.run("id -u", 30)
        if out.split()[-1:] != ["0"]:
            raise RuntimeError("no root shell in the guest: %r" % out)

        code, out = con.run("cd /home/petalinux && for f in %s; do wget -q -O $f http://10.0.2.2:%d/$f || exit 1; done; chmod +x llama-cli hal_transcript_test.sh"
                            % ("llama-cli model.gguf hal_transcript_test.sh" + ("" if args.no_driver else " dp_accel_dma.ko"), port), 600)
        if code:
            raise RuntimeError("file transfer into the guest failed: " + out)
        if not args.no_driver:
            code, out = con.run("insmod dp_accel_dma.ko && ls -l /dev/accel_dma", 60)
            say(out.strip())
            if code:
                raise RuntimeError("insmod failed")

        say("hal_sim: running the transcript test in the guest (slow under QEMU)")
        # without the driver the HAL must fall back to the CPU, so the test expects no accelerator jobs
        code, out = con.run("OUT_DIR=/tmp/hal EXPECT_ACCEL=%d SOC_ACCEL_BACKEND=device %s sh ./hal_transcript_test.sh ./llama-cli ./model.gguf %d"
                            % (0 if args.no_driver else 1, NO_TTY, args.tokens), args.test_timeout)
        say(out.strip())
        _, counters = con.run("grep -a 'soc_accel: \\(backend\\|fallback\\)' /tmp/hal/*.err", 30)
        say(counters.strip())
        rc = code
        if code:
            say(con.run("tail -n 5 /tmp/hal/*.err", 30)[1].strip())
    except (RuntimeError, TimeoutError) as e:
        sys.stderr.write("hal_sim: FAILED: %s\n" % e)
        rc = 1
    finally:
        if not args.keep_going:
            for p in procs:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        srv.shutdown()
        say("hal_sim: logs in %s (console.log, systemc.log)" % wd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
