#!/usr/bin/env python3
"""#119: samples /proc while benchmark.py runs, to see which thread takes the CPU when a run turns slow.

    proc_sampler.py OUT.csv [INTERVAL_S]      (stop it with SIGTERM or SIGINT)
    proc_sampler.py --snapshot OUT.txt        one snapshot of every task on the system (kernel threads included):
                                              "pid tid comm utime stime" lines, then /proc/interrupts and
                                              /proc/softirqs; costs nothing between snapshots

It takes CPU from the one MRD core: at 0.1 s with a scan of /proc every sample it used 40% (#119). It now finds the
processes once every 5 s and reads only their threads; keep INTERVAL_S at 1 s or more for runs whose timing matters.

Every INTERVAL_S (default 1) it appends one row per thread of every llama-server and python3 process:
t (monotonic s), pid, tid, comm, utime, stime (clock ticks), minflt, majflt, plus one "system" row: the CPU's
user/system/idle/iowait/irq/softirq ticks, the interrupt and context-switch totals (/proc/stat), and MemAvailable
and CmaFree (kB). Counters are cumulative; the analysis takes differences. Reads /proc only, forks nothing.
"""
import os
import signal
import sys
import time

if sys.argv[1] == "--snapshot":
    with open(sys.argv[2], "w") as out:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                tids = os.listdir(f"/proc/{pid}/task")
            except OSError:
                continue
            for tid in tids:
                try:
                    with open(f"/proc/{pid}/task/{tid}/stat", "rb") as f:
                        s = f.read()
                except OSError:
                    continue
                r = s.rfind(b")")
                name = s[s.find(b"(") + 1:r].decode("utf-8", "replace").replace(" ", "_")
                fl = s[r + 2:].split()
                out.write(f"task {pid} {tid} {name} {fl[11].decode()} {fl[12].decode()}\n")
        for src in ("/proc/interrupts", "/proc/softirqs", "/proc/stat"):
            with open(src) as f:
                out.write(f"=== {src}\n" + f.read())
    sys.exit(0)

out_path = sys.argv[1]
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
RESCAN_S = 5.0
WATCH = (b"llama-server", b"python3")
stop = False


def on_signal(signum, frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGINT, on_signal)


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""


def targets():
    pids = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and read(f"/proc/{pid}/comm").strip() in WATCH:
            pids.append(pid)
    return pids


def threads(pids):
    for pid in pids:
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            s = read(f"/proc/{pid}/task/{tid}/stat")
            r = s.rfind(b")")
            if r < 0:
                continue
            name = s[s.find(b"(") + 1:r].decode("utf-8", "replace").replace(",", "_")
            f = s[r + 2:].split()
            # after ") ": state(0) ppid pgrp session tty tpgid flags minflt(7) cminflt majflt(9) cmajflt utime(11) stime(12)
            yield pid, tid, name, f[11].decode(), f[12].decode(), f[7].decode(), f[9].decode()


def system():
    st = read("/proc/stat").split(b"\n")
    cpu = st[0].split()[1:8]  # user nice system idle iowait irq softirq
    intr = ctxt = b"0"
    for line in st:
        if line.startswith(b"intr "):
            intr = line.split()[1]
        elif line.startswith(b"ctxt "):
            ctxt = line.split()[1]
    mem = {}
    for line in read("/proc/meminfo").split(b"\n"):
        k, _, v = line.partition(b":")
        if k in (b"MemAvailable", b"CmaFree"):
            mem[k] = v.split()[0]
    tail = [intr, ctxt, mem.get(b"MemAvailable", b"0"), mem.get(b"CmaFree", b"0")]
    return [x.decode() for x in cpu + tail]


with open(out_path, "w") as out:
    out.write("t,kind,pid,tid,comm,utime,stime,minflt,majflt,"
              "cpu_user,cpu_nice,cpu_system,cpu_idle,cpu_iowait,cpu_irq,cpu_softirq,intr,ctxt,mem_avail_kb,cma_free_kb\n")
    next_t = time.monotonic()
    pids, scanned = [], -RESCAN_S
    while not stop:
        t = time.monotonic()
        if t - scanned >= RESCAN_S:
            pids, scanned = targets(), t
        for row in threads(pids):
            out.write("%.3f,thread,%s,%s,%s,%s,%s,%s,%s,,,,,,,,,,,\n" % ((t,) + row))
        out.write("%.3f,system,,,,,,,,%s\n" % (t, ",".join(system())))
        out.flush()
        next_t += interval
        time.sleep(max(0.0, next_t - time.monotonic()))
