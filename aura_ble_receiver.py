#!/usr/bin/env python3
"""
aura_ble_receiver.py - laptop side of the AURA BLE alarm demo.

  pip install bleak
  python aura_ble_receiver.py                 # listen for alarms
  python aura_ble_receiver.py --test          # also ask the device to send a TEST alarm
  python aura_ble_receiver.py --ping 40       # measure round-trip latency with 40 pings, then keep listening

Protocol (Nordic UART Service, newline-terminated ASCII) is documented in aura_ble.h.
Logs every message to aura_ble_log.csv with the laptop's own timestamps.
"""
import argparse
import asyncio
import csv
import statistics
import sys
import time

from bleak import BleakClient, BleakScanner

NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dca9ae"  # laptop -> device (write)
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dca9ae"  # device -> laptop (notify)
HB_TIMEOUT_S = 5.0


def beep():
    try:
        import winsound
        winsound.Beep(1000, 500)
    except Exception:
        sys.stdout.write("\a")
        sys.stdout.flush()


class Receiver:
    def __init__(self, log_path):
        self.buf = ""
        self.last_hb = time.perf_counter()
        self.sent = {}      # ping id -> perf_counter at send
        self.rtts = []      # seconds
        self.link_warned = False
        self.f = open(log_path, "a", newline="")
        self.w = csv.writer(self.f)
        if self.f.tell() == 0:
            self.w.writerow(["host_time", "type", "seq", "device_ms", "exit_step", "p_seiz", "cycles", "rtt_ms"])

    def on_notify(self, _sender, data: bytearray):
        # BLE packets can split a line (default ATT payload is 20 bytes), so reassemble on newline.
        self.buf += data.decode(errors="ignore")
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.strip()
            if line:
                self.handle(line, time.perf_counter())

    def handle(self, line, t):
        f = line.split(",")
        stamp = time.strftime("%H:%M:%S")
        kind = f[0]
        if kind == "HB":
            self.last_hb = t
            self.link_warned = False
        elif kind in ("ALARM", "TEST") and len(f) >= 6:
            seq, dev_ms, step, p, cyc = f[1], f[2], f[3], int(f[4]) / 1000.0, f[5]
            tag = "SEIZURE ALARM" if kind == "ALARM" else "TEST ALARM"
            print(f"\n{'!' * 60}\n[{stamp}] {tag}  seq={seq}  exit_step={step}  p_seizure={p:.3f}  cycles={cyc}\n{'!' * 60}\n")
            beep()
            self.w.writerow([stamp, kind, seq, dev_ms, step, f"{p:.3f}", cyc, ""])
            self.f.flush()
        elif kind == "PONG" and len(f) >= 3:
            t0 = self.sent.pop(f[1], None)
            if t0 is not None:
                rtt = t - t0
                self.rtts.append(rtt)
                self.w.writerow([stamp, "PONG", f[1], f[2], "", "", "", f"{rtt * 1000:.1f}"])
                self.f.flush()
        else:
            print(f"[{stamp}] ? {line}")

    def watchdog(self):
        if not self.link_warned and time.perf_counter() - self.last_hb > HB_TIMEOUT_S:
            self.link_warned = True
            print(f"[{time.strftime('%H:%M:%S')}] WARNING: no heartbeat for {HB_TIMEOUT_S:.0f}s - device out of range or off. "
                  "An alarm system must report link loss.")

    def report_latency(self):
        if not self.rtts:
            print("No PONG replies received.")
            return
        ms = sorted(r * 1000 for r in self.rtts)
        p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
        print(f"RTT over {len(ms)} pings: median {statistics.median(ms):.1f} ms, p95 {p95:.1f} ms, max {ms[-1]:.1f} ms "
              "(one-way is roughly half, but write and notify paths differ, so treat it as an estimate)")


async def pinger(client, rx, n):
    for i in range(n):
        key = str(i)
        rx.sent[key] = time.perf_counter()
        await client.write_gatt_char(NUS_RX, f"PING,{key}\n".encode(), response=False)
        await asyncio.sleep(0.5)
    await asyncio.sleep(1.0)
    rx.report_latency()


def is_aura(d, ad):
    if d.name and ("AURA" in d.name): return True
    if ad.local_name and ("AURA" in ad.local_name): return True
    if "6e400001-b5a3-f393-e0a9-e50e24dca9ae" in [u.lower() for u in ad.service_uuids]: return True
    return False


async def run(args):
    rx = Receiver(args.log)
    while True:
        print(f"Scanning for '{args.name}' ...", flush=True)
        dev = await BleakScanner.find_device_by_filter(is_aura, timeout=10)
        if dev is None:
            continue
        gone = asyncio.Event()
        try:
            async with BleakClient(dev, disconnected_callback=lambda _c: gone.set()) as client:
                print(f"Connected to {dev.address} ({dev.name}). Waiting for alarms (Ctrl+C to quit).", flush=True)
                rx.last_hb = time.perf_counter()
                await client.start_notify(NUS_TX, rx.on_notify)
                if args.test:
                    await client.write_gatt_char(NUS_RX, b"TEST\n", response=False)
                    args.test = False
                if args.ping:
                    asyncio.create_task(pinger(client, rx, args.ping))
                    args.ping = 0
                while not gone.is_set():
                    await asyncio.sleep(0.5)
                    rx.watchdog()
        except Exception as e:
            print(f"Link error: {type(e).__name__}: {repr(e)}")
        print("Disconnected. Reconnecting ...")
        await asyncio.sleep(1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="AURA-Demo")
    ap.add_argument("--log", default="aura_ble_log.csv")
    ap.add_argument("--test", action="store_true", help="ask the device to send a TEST alarm after connecting")
    ap.add_argument("--ping", type=int, default=0, help="send N pings to measure round-trip latency")
    try:
        asyncio.run(run(ap.parse_args()))
    except KeyboardInterrupt:
        print("\nBye.")
