"""
00_collect.py - Collect our own intrusion-detection dataset from this computer.

Every few seconds it records the computer's own diagnostic readings (CPU, memory,
disk, network counters, open connections, processes) and writes one labelled row to a CSV.
Optionally it also records full network traffic to a PCAP file for CICFlowMeter.

Examples
    # Normal (benign) use of the laptop, runs until you press Ctrl+C
    python 00_collect.py --label BENIGN --session normal-use

    # During a logged attack run from the lab (e.g. an nmap port scan), 10 minutes
    python 00_collect.py --label PortScan --session portscan-run1 --minutes 10

    # Also capture packets for CICFlowMeter (tcpdump needs administrator rights)
    sudo .venv/bin/python 00_collect.py --label BENIGN --session normal-use --pcap

Output
    data/own/diag_<session>.csv          one row per interval (appended if the file exists)
    data/own/pcap/<session>_<time>.pcap  only with --pcap

Only collect on computers and networks you own. Run attacks only against your own
virtual machines on an isolated network.
"""
import argparse
import csv
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:
    sys.exit("psutil is not installed. Run:  pip install psutil")

STATES = ["ESTABLISHED", "SYN_SENT", "SYN_RECV", "TIME_WAIT", "CLOSE_WAIT", "FIN_WAIT", "LISTEN"]
FIELDS = (["timestamp", "session", "label", "interval_s",
           "cpu_percent", "load_1m", "mem_percent", "swap_percent",
           "disk_read_Bps", "disk_write_Bps", "disk_read_ops_s", "disk_write_ops_s",
           "net_sent_Bps", "net_recv_Bps", "net_pkts_sent_s", "net_pkts_recv_s",
           "net_err_in", "net_err_out", "net_drop_in", "net_drop_out",
           "conn_total", "conn_tcp", "conn_udp"]
          + [f"conn_{s.lower()}" for s in STATES]
          + ["remote_ips", "remote_ports", "local_ports_listening",
             "processes", "threads", "top_proc_cpu", "top_proc_name"])


# ---------- connections ----------
def connections_psutil():
    """Works on Linux, and on macOS when run with sudo."""
    rows = []
    for c in psutil.net_connections(kind="inet"):
        proto = "tcp" if c.type == 1 else "udp"
        state = (c.status or "NONE").upper()
        raddr = (c.raddr.ip, c.raddr.port) if c.raddr else None
        laddr = (c.laddr.ip, c.laddr.port) if c.laddr else None
        rows.append((proto, state, laddr, raddr))
    return rows


def _split_addr(a):
    """netstat on macOS prints 192.168.1.5.443 or *.80 or fe80::1%lo0.5353"""
    if a in ("*.*", "*"):
        return None
    host, _, port = a.rpartition(".")
    return (host, int(port)) if port.isdigit() else (host, 0)


def parse_netstat(text):
    """Parse `netstat -an` output (macOS/BSD format)."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or not parts[0].startswith(("tcp", "udp")):
            continue
        proto = "tcp" if parts[0].startswith("tcp") else "udp"
        if len(parts) < 5:
            continue
        laddr, raddr = _split_addr(parts[3]), _split_addr(parts[4])
        state = parts[5].upper() if proto == "tcp" and len(parts) > 5 else "NONE"
        state = {"SYN_RCVD": "SYN_RECV", "FIN_WAIT_1": "FIN_WAIT", "FIN_WAIT_2": "FIN_WAIT"}.get(state, state)
        rows.append((proto, state, laddr, raddr))
    return rows


def connections():
    try:
        return connections_psutil()
    except (psutil.AccessDenied, PermissionError):
        out = subprocess.run(["netstat", "-an"], capture_output=True, text=True, timeout=20).stdout
        return parse_netstat(out)


def connection_features(rows):
    states = Counter("FIN_WAIT" if s.startswith("FIN_WAIT") else s for _, s, _, _ in rows)
    remote = [r for _, _, _, r in rows if r and r[0] not in ("127.0.0.1", "::1", "*")]
    listening = {l[1] for p, s, l, _ in rows if s == "LISTEN" and l}
    f = {"conn_total": len(rows),
         "conn_tcp": sum(1 for p, *_ in rows if p == "tcp"),
         "conn_udp": sum(1 for p, *_ in rows if p == "udp"),
         "remote_ips": len({r[0] for r in remote}),
         "remote_ports": len({r[1] for r in remote}),
         "local_ports_listening": len(listening)}
    for s in STATES:
        f[f"conn_{s.lower()}"] = states.get(s, 0)
    return f


# ---------- processes ----------
def process_features():
    procs, threads, top = 0, 0, (0.0, "")
    for p in psutil.process_iter(["name", "num_threads", "cpu_percent"]):
        procs += 1
        threads += p.info.get("num_threads") or 0
        cpu = p.info.get("cpu_percent") or 0.0
        if cpu > top[0]:
            top = (cpu, p.info.get("name") or "")
    return {"processes": procs, "threads": threads,
            "top_proc_cpu": round(top[0], 1), "top_proc_name": top[1]}


# ---------- packet capture ----------
def default_interface():
    stats = psutil.net_if_stats()
    for name in ("en0", "eth0", "wlan0", "enp0s3"):
        if name in stats and stats[name].isup:
            return name
    up = [n for n, s in stats.items() if s.isup and not n.startswith(("lo", "utun", "awdl", "llw", "bridge", "docker"))]
    return up[0] if up else None


def start_pcap(session, iface, outdir):
    if not shutil.which("tcpdump"):
        sys.exit("tcpdump not found; run without --pcap.")
    if os.geteuid() != 0:
        sys.exit("--pcap needs administrator rights. Run:  sudo .venv/bin/python 00_collect.py ... --pcap")
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = outdir / f"{session}_{stamp}.pcap"
    proc = subprocess.Popen(["tcpdump", "-i", iface, "-n", "-U", "-w", str(path)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, path


# ---------- main loop ----------
def main():
    ap = argparse.ArgumentParser(description="Collect labelled diagnostic data from this computer.")
    ap.add_argument("--label", default="BENIGN", help="class label for every row, e.g. BENIGN, PortScan, BruteForce")
    ap.add_argument("--session", default="session", help="name used in file names, e.g. normal-use, portscan-run1")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between rows (default 5)")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = until Ctrl+C)")
    ap.add_argument("--pcap", action="store_true", help="also record packets with tcpdump (needs sudo)")
    ap.add_argument("--iface", default=None, help="network interface for --pcap (default: auto, usually en0)")
    ap.add_argument("--outdir", default="data/own")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"diag_{args.session}.csv"
    new_file = not csv_path.exists()

    pcap_proc = None
    if args.pcap:
        iface = args.iface or default_interface()
        pcap_proc, pcap_path = start_pcap(args.session, iface, outdir / "pcap")
        print(f"Recording packets on {iface} -> {pcap_path}")

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    psutil.cpu_percent(None)
    for p in psutil.process_iter():   # prime per-process CPU counters
        try: p.cpu_percent(None)
        except psutil.Error: pass
    prev_net, prev_disk, prev_t = psutil.net_io_counters(), psutil.disk_io_counters(), time.time()
    end_t = prev_t + args.minutes * 60 if args.minutes else None

    print(f"Collecting label={args.label!r} every {args.interval:g}s -> {csv_path}")
    print("Press Ctrl+C to stop.\n")
    n = 0
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        while not stop["now"]:
            slept = 0.0
            while slept < args.interval and not stop["now"]:
                time.sleep(0.25); slept += 0.25
            if stop["now"]:
                break
            now = time.time(); dt = max(now - prev_t, 1e-6)
            net, disk = psutil.net_io_counters(), psutil.disk_io_counters()
            row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "session": args.session, "label": args.label, "interval_s": round(dt, 2),
                   "cpu_percent": psutil.cpu_percent(None),
                   "load_1m": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else "",
                   "mem_percent": psutil.virtual_memory().percent,
                   "swap_percent": psutil.swap_memory().percent,
                   "net_sent_Bps": round((net.bytes_sent - prev_net.bytes_sent) / dt, 1),
                   "net_recv_Bps": round((net.bytes_recv - prev_net.bytes_recv) / dt, 1),
                   "net_pkts_sent_s": round((net.packets_sent - prev_net.packets_sent) / dt, 2),
                   "net_pkts_recv_s": round((net.packets_recv - prev_net.packets_recv) / dt, 2),
                   "net_err_in": net.errin - prev_net.errin, "net_err_out": net.errout - prev_net.errout,
                   "net_drop_in": net.dropin - prev_net.dropin, "net_drop_out": net.dropout - prev_net.dropout}
            if disk and prev_disk:
                row.update({"disk_read_Bps": round((disk.read_bytes - prev_disk.read_bytes) / dt, 1),
                            "disk_write_Bps": round((disk.write_bytes - prev_disk.write_bytes) / dt, 1),
                            "disk_read_ops_s": round((disk.read_count - prev_disk.read_count) / dt, 2),
                            "disk_write_ops_s": round((disk.write_count - prev_disk.write_count) / dt, 2)})
            row.update(connection_features(connections()))
            row.update(process_features())
            w.writerow(row); fh.flush()
            prev_net, prev_disk, prev_t = net, disk, now
            n += 1
            print(f"\r{n} rows | cpu {row['cpu_percent']:5.1f}% | recv {row['net_recv_Bps']/1024:8.1f} KB/s "
                  f"| conns {row['conn_total']:4d} | remote IPs {row['remote_ips']:3d}", end="", flush=True)
            if end_t and now >= end_t:
                break

    if pcap_proc:
        pcap_proc.terminate(); pcap_proc.wait(timeout=10)
    print(f"\n\nSaved {n} rows to {csv_path}" + (f" and packets to {pcap_path}" if pcap_proc else ""))
    print(f"System: {platform.system()} {platform.machine()}, Python {platform.python_version()}")


if __name__ == "__main__":
    main()
