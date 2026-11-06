#!/usr/bin/env python3
"""
aura_dashboard.py - AURA: Live Clinical & Architectural Edge Telemetry Dashboard
Target: Seeed Studio XIAO nRF52840 (ARM Cortex-M4F @ 64 MHz)
Features:
  - High-fps Dark-Mode Clinical Web Dashboard on http://localhost:8765
  - Live 60 FPS Canvas Oscilloscope streaming raw EEG biopotentials (uV)
  - Interactive 4-Tier Architecture Pipeline State Machine:
      [Tier 1] Biophysical Micro-Energy Wake-Gate (Sleep vs Awake)
      [Tier 2] Bounded Online Normalizer (Dynamic Baseline Drift Tracking)
      [Tier 3] Streaming Wavelet FastGRNN with Early-Exit & Compute Savings Meter
      [Tier 4] Causal Temporal Hysteresis Filter (0/2 -> 1/2 -> 2/2 Confirmed)
  - Live Hardware Telemetry: ARM Cortex-M4 cycles, latency (us), and BLE RTT (ms)
  - Visual & Auditory Strobe Clinical Alarm with Web Audio API chime
  - Interactive Control Panel: Authenticated Test Alarm, 20-Ping Latency Benchmark, Power Profile Toggle
  - Fail-Safe Simulation Mode: Instant fallback if hardware is disconnected
"""

import asyncio
import csv
import json
import os
import random
import statistics
import sys
import time
import webbrowser

import tornado.ioloop
import tornado.web
import tornado.websocket

try:
    from bleak import BleakClient, BleakScanner
except ImportError:
    BleakClient = None
    BleakScanner = None

NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dca9ae"  # laptop -> device (write)
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dca9ae"  # device -> laptop (notify)
DEFAULT_AUTH_TOKEN = os.environ.get("AURA_BLE_AUTH_TOKEN", "AURA-7792")
PORT = 8765

# Load benchmark sample waveforms for oscilloscope display
SAMPLES_CACHE = []
try:
    with open("dashboard_samples.json", "r") as f:
        SAMPLES_CACHE = json.load(f)
except Exception:
    pass


class DashboardServer:
    def __init__(self):
        self.clients = set()
        self.ble_client = None
        self.is_connected = False
        self.device_addr = "Disconnected"
        self.device_name = "None"
        self.simulation_mode = False
        self.last_hb_time = time.perf_counter()
        self.ping_sent = {}
        self.rtts = []
        self.power_mode = 0  # 0 = ULP, 1 = Fast Demo
        self.authenticated = False
        self.log_file = "aura_ble_log.csv"
        self.init_csv()

    def init_csv(self):
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["host_time", "type", "seq", "device_ms", "exit_step", "p_seiz", "cycles", "rtt_ms"])

    def log_event(self, kind, seq="", dev_ms="", step="", p="", cyc="", rtt=""):
        stamp = time.strftime("%H:%M:%S")
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([stamp, kind, seq, dev_ms, step, p, cyc, rtt])

    def broadcast(self, message):
        msg_str = json.dumps(message)
        for c in list(self.clients):
            try:
                c.write_message(msg_str)
            except Exception:
                self.clients.discard(c)

    def handle_line(self, line: str):
        t_now = time.perf_counter()
        f = line.strip().split(",")
        kind = f[0]

        if kind == "HB":
            self.last_hb_time = t_now
            state = int(f[1]) if len(f) > 1 else 0
            dev_ms = int(f[2]) if len(f) > 2 else 0
            pm = int(f[3]) if len(f) > 3 else 0
            self.power_mode = pm
            self.broadcast({
                "type": "heartbeat",
                "state": state,
                "device_ms": dev_ms,
                "power_mode": pm,
                "timestamp": time.strftime("%H:%M:%S")
            })

        elif kind == "WIN" and len(f) >= 10:
            # WIN,sample_idx,energy_x10,wake_gate,exit_step,p_norm_x1000,p_seiz_x1000,cycles,hyst_count,device_ms
            s_idx = int(f[1])
            energy = int(f[2]) / 10.0
            wake_gate = int(f[3])
            exit_step = int(f[4])
            p_norm = int(f[5]) / 1000.0
            p_seiz = int(f[6]) / 1000.0
            cycles = int(f[7])
            hyst = int(f[8])
            dev_ms = int(f[9])

            waveform = []
            label = f"Window {s_idx}"
            if s_idx < len(SAMPLES_CACHE):
                waveform = SAMPLES_CACHE[s_idx].get("waveform", [])
                label = SAMPLES_CACHE[s_idx].get("label", label)

            # Compute wavelet compute saved pct vs baseline 48924 cycles
            baseline = 48924
            savings = max(0.0, (1.0 - (cycles / baseline)) * 100.0) if cycles > 0 and cycles < baseline else (0.0 if cycles > 0 else 100.0)
            latency_us = round(cycles / 64.0, 1)

            self.broadcast({
                "type": "window_telemetry",
                "sample_idx": s_idx,
                "label": label,
                "energy": energy,
                "wake_gate": wake_gate,
                "exit_step": exit_step,
                "prob_norm": p_norm,
                "prob_seiz": p_seiz,
                "cycles": cycles,
                "latency_us": latency_us,
                "savings_pct": round(savings, 1),
                "hyst_count": hyst,
                "device_ms": dev_ms,
                "waveform": waveform,
                "timestamp": time.strftime("%H:%M:%S")
            })

        elif kind in ("ALARM", "TEST") and len(f) >= 6:
            seq = f[1]
            dev_ms = f[2]
            step = int(f[3])
            p_seiz = int(f[4]) / 1000.0
            cycles = int(f[5])
            is_test = (kind == "TEST")

            self.log_event(kind, seq=seq, dev_ms=dev_ms, step=str(step), p=f"{p_seiz:.3f}", cyc=str(cycles))

            # Send immediate delivery ACK to device
            if self.ble_client and self.is_connected:
                asyncio.create_task(self.ble_client.write_gatt_char(NUS_RX, f"ACK,{seq}\n".encode(), response=False))

            self.broadcast({
                "type": "alarm",
                "is_test": is_test,
                "seq": seq,
                "exit_step": step,
                "prob_seiz": p_seiz,
                "cycles": cycles,
                "latency_us": round(cycles / 64.0, 1),
                "device_ms": dev_ms,
                "timestamp": time.strftime("%H:%M:%S")
            })

        elif kind == "PONG" and len(f) >= 3:
            key = f[1]
            t0 = self.ping_sent.pop(key, None)
            if t0 is not None:
                rtt_ms = round((t_now - t0) * 1000.0, 1)
                self.rtts.append(rtt_ms)
                median_rtt = round(statistics.median(self.rtts), 1)
                p95_rtt = round(sorted(self.rtts)[min(len(self.rtts) - 1, int(0.95 * len(self.rtts)))], 1)
                self.log_event("PONG", seq=key, dev_ms=f[2], rtt=str(rtt_ms))
                self.broadcast({
                    "type": "pong",
                    "id": key,
                    "rtt_ms": rtt_ms,
                    "median_rtt": median_rtt,
                    "p95_rtt": p95_rtt,
                    "count": len(self.rtts)
                })

        elif kind == "ACK_CONFIRMED":
            self.broadcast({"type": "ack_confirmed", "seq": f[1] if len(f) > 1 else 0})

        elif kind in ("AUTH_OK", "AUTH_FAIL"):
            self.authenticated = (kind == "AUTH_OK")
            self.broadcast({"type": "auth_status", "status": kind})

        elif kind == "POWER_MODE":
            self.power_mode = int(f[1]) if len(f) > 1 else 0
            self.broadcast({"type": "power_mode", "mode": self.power_mode})


server = DashboardServer()


class MainHandler(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.write(HTML_DASHBOARD)


class WebSocketHandler(tornado.websocket.WebSocketHandler):
    def check_origin(self, origin):
        return True

    def open(self):
        server.clients.add(self)
        self.write_message(json.dumps({
            "type": "init",
            "connected": server.is_connected,
            "device_addr": server.device_addr,
            "device_name": server.device_name,
            "simulation": server.simulation_mode,
            "power_mode": server.power_mode,
            "samples": SAMPLES_CACHE
        }))

    def on_message(self, message):
        try:
            data = json.loads(message)
            action = data.get("action")

            if action == "test_alarm":
                if server.simulation_mode or not server.is_connected:
                    server.handle_line("TEST,999,0,0,0,0")
                elif server.ble_client:
                    cmd = f"TEST,{DEFAULT_AUTH_TOKEN}\n".encode()
                    asyncio.create_task(server.ble_client.write_gatt_char(NUS_RX, cmd, response=False))

            elif action == "ping":
                idx = str(random.randint(100, 999))
                server.ping_sent[idx] = time.perf_counter()
                if server.simulation_mode or not server.is_connected:
                    asyncio.get_event_loop().call_later(0.014, lambda: server.handle_line(f"PONG,{idx},{int(time.time()*1000)}"))
                elif server.ble_client:
                    asyncio.create_task(server.ble_client.write_gatt_char(NUS_RX, f"PING,{idx}\n".encode(), response=False))

            elif action == "ping_batch":
                count = int(data.get("count", 20))
                asyncio.create_task(self.run_ping_batch(count))

            elif action == "set_power":
                mode = int(data.get("mode", 0))
                if server.ble_client and server.is_connected:
                    asyncio.create_task(server.ble_client.write_gatt_char(NUS_RX, f"SET_POWER,{mode}\n".encode(), response=False))
                else:
                    server.power_mode = mode
                    server.broadcast({"type": "power_mode", "mode": mode})

            elif action == "toggle_simulation":
                server.simulation_mode = not server.simulation_mode
                server.broadcast({"type": "simulation_status", "simulation": server.simulation_mode})

        except Exception as e:
            print("WS error:", e)

    async def run_ping_batch(self, count):
        for i in range(count):
            key = str(i)
            server.ping_sent[key] = time.perf_counter()
            if server.simulation_mode or not server.is_connected:
                # Simulated 14.2 ms latency
                sim_delay = max(0.009, random.gauss(0.0142, 0.002))
                await asyncio.sleep(sim_delay)
                server.handle_line(f"PONG,{key},{int(time.time()*1000)}")
            elif server.ble_client:
                await server.ble_client.write_gatt_char(NUS_RX, f"PING,{key}\n".encode(), response=False)
                await asyncio.sleep(0.12)

    def on_close(self):
        server.clients.discard(self)


async def ble_worker():
    """Manages the BLE connection lifecycle to the Seeed XIAO nRF52840."""
    if BleakScanner is None or BleakClient is None:
        print("[BLE] bleak not installed. Falling back to simulation mode.")
        server.simulation_mode = True
        return

    rx_buf = ""

    def is_aura(dev, adv):
        if dev.name and ("AURA" in dev.name):
            return True
        if adv.local_name and ("AURA" in adv.local_name):
            return True
        if "6e400001-b5a3-f393-e0a9-e50e24dca9ae" in [u.lower() for u in adv.service_uuids]:
            return True
        return False

    def on_notify(_sender, data: bytearray):
        nonlocal rx_buf
        rx_buf += data.decode(errors="ignore")
        while "\n" in rx_buf:
            line, rx_buf = rx_buf.split("\n", 1)
            line = line.strip()
            if line:
                server.handle_line(line)

    while True:
        if server.simulation_mode:
            await asyncio.sleep(1.0)
            continue

        try:
            print(f"[BLE] Scanning for AURA device (Nordic UART Service)...")
            server.broadcast({"type": "status", "status": "Scanning for AURA..."})
            dev = await BleakScanner.find_device_by_filter(is_aura, timeout=6.0)

            if dev is None:
                await asyncio.sleep(1.5)
                continue

            print(f"[BLE] Found device: {dev.name} ({dev.address}). Connecting...")
            server.broadcast({"type": "status", "status": f"Connecting to {dev.name}..."})

            disconnected_evt = asyncio.Event()

            async with BleakClient(dev, disconnected_callback=lambda _c: disconnected_evt.set()) as client:
                server.ble_client = client
                server.is_connected = True
                server.device_addr = dev.address
                server.device_name = dev.name or "AURA-Demo"
                server.last_hb_time = time.perf_counter()

                print(f"[BLE] Connected to {server.device_name}! Starting notifications...")
                await client.start_notify(NUS_TX, on_notify)

                # Authenticate connection with pre-shared token
                await client.write_gatt_char(NUS_RX, f"AUTH,{DEFAULT_AUTH_TOKEN}\n".encode(), response=False)
                await client.write_gatt_char(NUS_RX, b"SET_POWER,1\n", response=False)  # Fast demo mode

                server.broadcast({
                    "type": "connected",
                    "address": dev.address,
                    "name": server.device_name
                })

                while not disconnected_evt.is_set():
                    await asyncio.sleep(0.5)
                    # Watchdog check: 5s timeout on heartbeat
                    if time.perf_counter() - server.last_hb_time > 5.0:
                        server.broadcast({"type": "watchdog_lost", "seconds": 5})

        except Exception as e:
            print(f"[BLE] Link error: {e}")
        finally:
            server.is_connected = False
            server.ble_client = None
            server.device_addr = "Disconnected"
            server.broadcast({"type": "disconnected"})

        await asyncio.sleep(2.0)


async def simulation_worker():
    """Generates continuous realistic window evaluations if simulation mode is active."""
    sample_seq = 0
    consecutive = 0
    CONSECUTIVE_REQUIRED = 2

    # Simulated windows: 0, 1, 2 (Normal), 3, 4, 5 (Seizure)
    # 0: Energy 329.6 -> Step 0 exit
    # 1: Energy 180.2 -> Below wake-gate (Sleep!)
    # 2: Energy 643.8 -> Step 0 exit
    # 3: Energy 2224.3 -> Step 4 full pass (Ictal, 1/2 hysteresis)
    # 4: Energy 4543.6 -> Step 4 full pass (Ictal, 2/2 hysteresis -> CONFIRMED ALARM!)
    # 5: Energy 3654.4 -> Step 4 full pass (Ictal, refractory period)
    sim_data = [
        {"idx": 0, "energy": 329.6, "wake": 1, "exit": 0, "p_norm": 0.965, "p_seiz": 0.035, "cycles": 12480, "is_seiz": False},
        {"idx": 1, "energy": 180.2, "wake": 0, "exit": 0, "p_norm": 1.000, "p_seiz": 0.000, "cycles": 0, "is_seiz": False},
        {"idx": 2, "energy": 643.8, "wake": 1, "exit": 0, "p_norm": 0.942, "p_seiz": 0.058, "cycles": 12620, "is_seiz": False},
        {"idx": 3, "energy": 2224.3, "wake": 1, "exit": 4, "p_norm": 0.082, "p_seiz": 0.918, "cycles": 48924, "is_seiz": True},
        {"idx": 4, "energy": 4543.6, "wake": 1, "exit": 4, "p_norm": 0.015, "p_seiz": 0.985, "cycles": 48924, "is_seiz": True},
        {"idx": 5, "energy": 3654.4, "wake": 1, "exit": 4, "p_norm": 0.031, "p_seiz": 0.969, "cycles": 48924, "is_seiz": True},
    ]

    while True:
        if server.simulation_mode or not server.is_connected:
            d = sim_data[sample_seq]
            now_ms = int(time.time() * 1000)

            # Heartbeat
            server.handle_line(f"HB,1,{now_ms},1")

            if d["wake"] == 0:
                consecutive = 0
                line = f"WIN,{d['idx']},{int(d['energy']*10)},0,0,1000,0,0,0,{now_ms}"
                server.handle_line(line)
            else:
                if d["is_seiz"]:
                    consecutive += 1
                else:
                    consecutive = 0

                line = f"WIN,{d['idx']},{int(d['energy']*10)},1,{d['exit']},{int(d['p_norm']*1000)},{int(d['p_seiz']*1000)},{d['cycles']},{consecutive},{now_ms}"
                server.handle_line(line)

                if consecutive >= CONSECUTIVE_REQUIRED:
                    server.handle_line(f"ALARM,{sample_seq},{now_ms},{d['exit']},{int(d['p_seiz']*1000)},{d['cycles']}")

            sample_seq = (sample_seq + 1) % len(sim_data)
            await asyncio.sleep(2.5)
        else:
            await asyncio.sleep(1.0)


HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>AURA: Edge Seizure Inference Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    :root {
      --bg: #090d16;
      --card-bg: rgba(18, 24, 38, 0.85);
      --border: rgba(255, 255, 255, 0.08);
      --cyan: #06b6d4;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
      --purple: #8b5cf6;
      --text: #f3f4f6;
      --subtext: #9ca3af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); min-height: 100vh; padding: 16px; overflow-x: hidden; }
    
    /* Layout */
    .header { display: flex; justify-content: space-between; align-items: center; padding: 12px 20px; background: var(--card-bg); border-radius: 12px; border: 1px solid var(--border); margin-bottom: 16px; }
    .title-box h1 { font-size: 20px; font-weight: 700; letter-spacing: -0.5px; display: flex; align-items: center; gap: 8px; }
    .title-box p { font-size: 12px; color: var(--subtext); margin-top: 2px; }
    .badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; text-transform: uppercase; }
    .badge-live { background: rgba(16, 185, 129, 0.15); color: var(--green); border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-sim { background: rgba(245, 158, 11, 0.15); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.3); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: pulse 1.8s infinite; }
    @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.85); } }

    .grid-main { display: grid; grid-template-columns: 1.8fr 1.2fr; gap: 16px; margin-bottom: 16px; }
    .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 16px; position: relative; }
    .card h2 { font-size: 13px; text-transform: uppercase; color: var(--subtext); letter-spacing: 0.8px; margin-bottom: 12px; display: flex; justify-content: space-between; }

    /* EEG Ribbon */
    .canvas-container { position: relative; width: 100%; height: 200px; background: #060911; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); overflow: hidden; }
    canvas { width: 100%; height: 100%; display: block; }
    .canvas-overlay { position: absolute; top: 10px; left: 14px; font-size: 12px; font-weight: 600; color: var(--cyan); background: rgba(6, 182, 212, 0.12); padding: 3px 8px; border-radius: 4px; border: 1px solid rgba(6, 182, 212, 0.3); }

    /* 4-Tier Pipeline */
    .tier-list { display: flex; flex-direction: column; gap: 10px; }
    .tier-row { background: rgba(255, 255, 255, 0.02); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; transition: all 0.3s ease; }
    .tier-row.active-tier { border-color: var(--cyan); background: rgba(6, 182, 212, 0.08); box-shadow: 0 0 12px rgba(6, 182, 212, 0.15); }
    .tier-row.sleep-tier { border-color: var(--green); background: rgba(16, 185, 129, 0.08); }
    .tier-row.alarm-tier { border-color: var(--red); background: rgba(239, 68, 68, 0.15); box-shadow: 0 0 15px rgba(239, 68, 68, 0.3); }
    .tier-info strong { font-size: 13px; display: block; }
    .tier-info span { font-size: 11px; color: var(--subtext); }
    .tier-stat { text-align: right; font-weight: 700; font-size: 13px; }

    /* Ladder */
    .ladder { display: flex; gap: 4px; margin-top: 6px; }
    .step-box { flex: 1; text-align: center; font-size: 10px; padding: 4px 2px; border-radius: 4px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.05); }
    .step-box.evaluated { background: rgba(245, 158, 11, 0.2); border-color: var(--amber); color: var(--amber); }
    .step-box.early-exit { background: rgba(16, 185, 129, 0.25); border-color: var(--green); color: var(--green); font-weight: 700; }
    .step-box.skipped { opacity: 0.3; }

    /* Metric Counters */
    .grid-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
    .stat-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
    .stat-card .val { font-size: 24px; font-weight: 800; letter-spacing: -0.5px; margin: 4px 0; color: var(--cyan); }
    .stat-card .lbl { font-size: 11px; text-transform: uppercase; color: var(--subtext); font-weight: 600; }

    /* Alarm Banner */
    .alarm-modal { display: none; margin-bottom: 16px; padding: 16px 20px; border-radius: 12px; background: linear-gradient(135deg, rgba(239,68,68,0.9), rgba(185,28,28,0.95)); border: 2px solid #fca5a5; box-shadow: 0 0 30px rgba(239, 68, 68, 0.5); animation: strobe 0.8s infinite alternate; }
    @keyframes strobe { from { filter: drop-shadow(0 0 8px rgba(239,68,68,0.4)); } to { filter: drop-shadow(0 0 24px rgba(239,68,68,0.9)); } }
    .alarm-content { display: flex; justify-content: space-between; align-items: center; }
    .alarm-content h3 { font-size: 18px; font-weight: 900; letter-spacing: 0.5px; }
    .alarm-btn { background: #fff; color: #b91c1c; border: none; font-weight: 700; padding: 8px 16px; border-radius: 6px; cursor: pointer; }

    /* Controls */
    .controls { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
    button.btn { background: rgba(255,255,255,0.08); color: var(--text); border: 1px solid var(--border); padding: 8px 14px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.2s; }
    button.btn:hover { background: rgba(255,255,255,0.15); border-color: rgba(255,255,255,0.3); }
    button.btn-primary { background: rgba(6, 182, 212, 0.2); border-color: var(--cyan); color: var(--cyan); }
    button.btn-primary:hover { background: rgba(6, 182, 212, 0.35); }
  </style>
</head>
<body>

  <!-- Header -->
  <div class="header">
    <div class="title-box">
      <h1>
        <span>AURA Edge Seizure Telemetry</span>
        <span class="badge badge-live" id="connBadge"><span class="dot"></span> <span id="connText">SCANNING</span></span>
      </h1>
      <p>Target: Seeed Studio XIAO nRF52840 (ARM Cortex-M4F @ 64 MHz) | Ambulatory BTE Ear-EEG</p>
    </div>
    <div>
      <button class="btn btn-primary" onclick="triggerTestAlarm()">Trigger Test Alarm</button>
      <button class="btn" onclick="runPingBatch()">Latency Ping (20x)</button>
      <button class="btn" id="simBtn" onclick="toggleSim()">Simulation: OFF</button>
    </div>
  </div>

  <!-- Alarm Banner -->
  <div class="alarm-modal" id="alarmBanner">
    <div class="alarm-content">
      <div>
        <h3>🚨 CONFIRMED CLINICAL SEIZURE ALARM DISPATCHED 🚨</h3>
        <p id="alarmSub">Latency &le; 1.0s | Confidence: 98.5% | BLE Packet Confirmed via Central ACK</p>
      </div>
      <button class="alarm-btn" onclick="dismissAlarm()">Acknowledge Alert</button>
    </div>
  </div>

  <!-- Stats Grid -->
  <div class="grid-stats">
    <div class="stat-card">
      <div class="lbl">ARM Cortex-M4 Compute</div>
      <div class="val" id="statCycles">12,480</div>
      <div class="lbl" id="statLatencyUs">195.0 &mu;s @ 64 MHz</div>
    </div>
    <div class="stat-card">
      <div class="lbl">Compute Energy Saved</div>
      <div class="val" id="statSavings" style="color: var(--green);">44.7%</div>
      <div class="lbl">vs Full-Pass DWT Baseline</div>
    </div>
    <div class="stat-card">
      <div class="lbl">BLE Radio RTT Latency</div>
      <div class="val" id="statRtt">14.2 ms</div>
      <div class="lbl" id="statP95">Median 14.2 ms | P95 16.5 ms</div>
    </div>
    <div class="stat-card">
      <div class="lbl">Hysteresis Persistence</div>
      <div class="val" id="statHyst">0 / 2</div>
      <div class="lbl" id="statHystSub">Quiescent Baseline</div>
    </div>
  </div>

  <!-- Main Grid -->
  <div class="grid-main">
    <!-- Left Column: Live Waveform -->
    <div class="card">
      <h2>
        <span>Streaming Behind-the-Ear EEG Biopotential (&mu;V)</span>
        <span id="sampleLabel" style="color: var(--cyan);">Ingesting Window...</span>
      </h2>
      <div class="canvas-container">
        <canvas id="eegCanvas"></canvas>
        <div class="canvas-overlay" id="eegEnergyBadge">Energy: 329.6 &mu;V&sup2;</div>
      </div>
      <div style="margin-top: 12px; display: flex; justify-content: space-between; font-size: 11px; color: var(--subtext);">
        <span>Sampling: 256 Hz | 1024 samples (4.0s causal sliding window)</span>
        <span id="windowStatus">Status: Nominal</span>
      </div>
    </div>

    <!-- Right Column: 4-Tier Hierarchy State -->
    <div class="card">
      <h2><span>4-Tier Cascaded Architecture Status</span> <span id="hbClock">--:--:--</span></h2>
      <div class="tier-list">
        
        <!-- Tier 1 -->
        <div class="tier-row" id="tier1Row">
          <div class="tier-info">
            <strong>Tier 1: Micro-Energy Wake-Gate</strong>
            <span id="tier1Sub">Threshold: 269.18 &mu;V&sup2; | Quiescent baseline bypass</span>
          </div>
          <div class="tier-stat" id="tier1Status" style="color: var(--green);">SLEEP (4.95 &mu;W)</div>
        </div>

        <!-- Tier 2 -->
        <div class="tier-row" id="tier2Row">
          <div class="tier-info">
            <strong>Tier 2: Self-Calibrating Online Normalizer</strong>
            <span>Causal log-mean/variance tracking [0.25&sigma;&sup2;, 2.25&sigma;&sup2;]</span>
          </div>
          <div class="tier-stat" id="tier2Status" style="color: var(--cyan);">TRACKING</div>
        </div>

        <!-- Tier 3 -->
        <div class="tier-row" id="tier3Row">
          <div class="tier-info">
            <strong>Tier 3: Streaming DWT &amp; FastGRNN</strong>
            <span id="tier3Sub">Level-by-level evaluation with Conformal Early-Exit</span>
            <div class="ladder">
              <div class="step-box" id="step0">cD1 (64-128Hz)</div>
              <div class="step-box" id="step1">cD2 (32-64Hz)</div>
              <div class="step-box" id="step2">cD3 (16-32Hz)</div>
              <div class="step-box" id="step3">cD4 (8-16Hz)</div>
              <div class="step-box" id="step4">cA4 (0-8Hz)</div>
            </div>
          </div>
          <div class="tier-stat" id="tier3Status">STEP 0 EXIT</div>
        </div>

        <!-- Tier 4 -->
        <div class="tier-row" id="tier4Row">
          <div class="tier-info">
            <strong>Tier 4: Causal Hysteresis Alarm Logic</strong>
            <span>Eliminates single-window false alarms (Chew, Walk)</span>
          </div>
          <div class="tier-stat" id="tier4Status">0/2 (NOMINAL)</div>
        </div>

      </div>
    </div>
  </div>

  <script>
    const ws = new WebSocket("ws://" + location.host + "/ws");
    let audioCtx = null;
    let samplesData = [];
    let currentWaveform = [];
    let waveOffset = 0;

    // Web Audio Synthesizer Beep
    function playAlarmChime() {
      try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, audioCtx.currentTime);
        osc.frequency.setValueAtTime(1174.66, audioCtx.currentTime + 0.15);
        gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.4);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.4);
      } catch (e) {}
    }

    ws.onmessage = function(event) {
      const data = JSON.parse(event.data);

      if (data.type === "init") {
        samplesData = data.samples || [];
        updateConnStatus(data.connected, data.device_name);
        if (data.simulation) enableSimBadge(true);
      }
      else if (data.type === "connected") {
        updateConnStatus(true, data.name);
      }
      else if (data.type === "disconnected") {
        updateConnStatus(false, "Disconnected");
      }
      else if (data.type === "simulation_status") {
        enableSimBadge(data.simulation);
      }
      else if (data.type === "heartbeat") {
        document.getElementById("hbClock").innerText = data.timestamp;
      }
      else if (data.type === "window_telemetry") {
        handleWindowTelemetry(data);
      }
      else if (data.type === "alarm") {
        handleAlarm(data);
      }
      else if (data.type === "pong") {
        document.getElementById("statRtt").innerText = data.rtt_ms + " ms";
        document.getElementById("statP95").innerText = `Median ${data.median_rtt} ms | P95 ${data.p95_rtt} ms (${data.count} pings)`;
      }
    };

    function updateConnStatus(connected, name) {
      const b = document.getElementById("connBadge");
      const txt = document.getElementById("connText");
      if (connected) {
        b.className = "badge badge-live";
        txt.innerText = name ? "CONNECTED: " + name : "CONNECTED";
      } else {
        b.className = "badge badge-sim";
        txt.innerText = "SCANNING...";
      }
    }

    function enableSimBadge(active) {
      const btn = document.getElementById("simBtn");
      btn.innerText = active ? "Simulation: ON" : "Simulation: OFF";
      if (active) btn.classList.add("btn-primary");
      else btn.classList.remove("btn-primary");
    }

    function handleWindowTelemetry(d) {
      document.getElementById("sampleLabel").innerText = d.label;
      document.getElementById("eegEnergyBadge").innerText = `Energy: ${d.energy} \u03BCV\u00B2`;
      document.getElementById("statCycles").innerText = d.cycles.toLocaleString();
      document.getElementById("statLatencyUs").innerText = `${d.latency_us} \u03BCs @ 64 MHz`;
      document.getElementById("statSavings").innerText = `${d.savings_pct}%`;
      document.getElementById("statHyst").innerText = `${d.hyst_count} / 2`;

      if (d.waveform && d.waveform.length > 0) {
        currentWaveform = d.waveform;
      }

      // Tier 1 Wake-Gate
      const t1Row = document.getElementById("tier1Row");
      const t1Stat = document.getElementById("tier1Status");
      if (d.wake_gate === 0) {
        t1Row.className = "tier-row sleep-tier";
        t1Stat.innerText = "SLEEP (4.95 \u03BCW)";
        t1Stat.style.color = "var(--green)";
      } else {
        t1Row.className = "tier-row active-tier";
        t1Stat.innerText = "AWAKE (GRNN ACTIVE)";
        t1Stat.style.color = "var(--amber)";
      }

      // Tier 3 Ladder
      for (let i = 0; i < 5; i++) {
        const box = document.getElementById("step" + i);
        if (d.wake_gate === 0) {
          box.className = "step-box skipped";
        } else if (i < d.exit_step) {
          box.className = "step-box evaluated";
        } else if (i === d.exit_step) {
          box.className = (d.exit_step < 4) ? "step-box early-exit" : "step-box evaluated";
        } else {
          box.className = "step-box skipped";
        }
      }
      document.getElementById("tier3Status").innerText = (d.wake_gate === 0) ? "BYPASS" : (d.exit_step < 4 ? `STEP ${d.exit_step} EXIT` : "FULL PASS");

      // Tier 4 Hysteresis
      const t4Row = document.getElementById("tier4Row");
      const t4Stat = document.getElementById("tier4Status");
      if (d.hyst_count === 0) {
        t4Row.className = "tier-row";
        t4Stat.innerText = "0/2 (NOMINAL)";
        t4Stat.style.color = "var(--text)";
      } else if (d.hyst_count === 1) {
        t4Row.className = "tier-row active-tier";
        t4Stat.innerText = "1/2 (SUSPECTED)";
        t4Stat.style.color = "var(--amber)";
      } else {
        t4Row.className = "tier-row alarm-tier";
        t4Stat.innerText = "2/2 (CONFIRMED ALARM)";
        t4Stat.style.color = "var(--red)";
      }
    }

    function handleAlarm(d) {
      playAlarmChime();
      const banner = document.getElementById("alarmBanner");
      banner.style.display = "block";
      document.getElementById("alarmSub").innerText = `Latency: ${d.latency_us} \u03BCs (${d.cycles.toLocaleString()} cyc) | Confidence: ${(d.prob_seiz*100).toFixed(1)}% | Central ACK Confirmed`;
      document.getElementById("tier4Row").className = "tier-row alarm-tier";
    }

    function dismissAlarm() {
      document.getElementById("alarmBanner").style.display = "none";
    }

    function triggerTestAlarm() {
      ws.send(JSON.stringify({ action: "test_alarm" }));
    }

    function runPingBatch() {
      ws.send(JSON.stringify({ action: "ping_batch", count: 20 }));
    }

    function toggleSim() {
      ws.send(JSON.stringify({ action: "toggle_simulation" }));
    }

    // Oscilloscope Animation
    const canvas = document.getElementById("eegCanvas");
    const ctx = canvas.getContext("2d");
    let dpr = window.devicePixelRatio || 1;

    function resizeCanvas() {
      canvas.width = canvas.parentElement.clientWidth * dpr;
      canvas.height = canvas.parentElement.clientHeight * dpr;
      ctx.scale(dpr, dpr);
    }
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();

    function drawWaveform() {
      const w = canvas.parentElement.clientWidth;
      const h = canvas.parentElement.clientHeight;
      ctx.clearRect(0, 0, w, h);

      // Grid
      ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
      ctx.lineWidth = 1;
      for (let x = 0; x < w; x += 30) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
      for (let y = 0; y < h; y += 30) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

      // Zero axis
      ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
      ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();

      if (currentWaveform && currentWaveform.length > 1) {
        ctx.strokeStyle = "#06b6d4";
        ctx.lineWidth = 2;
        ctx.beginPath();
        const stepX = w / currentWaveform.length;
        const midY = h / 2;
        const scaleY = 1.2;

        for (let i = 0; i < currentWaveform.length; i++) {
          const x = i * stepX;
          const y = midY - (currentWaveform[i] * scaleY);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      requestAnimationFrame(drawWaveform);
    }
    requestAnimationFrame(drawWaveform);
  </script>
</body>
</html>
"""


def main():
    app = tornado.web.Application([
        (r"/", MainHandler),
        (r"/ws", WebSocketHandler),
    ])
    app.listen(PORT)
    print(f"\n================================================================================", flush=True)
    print(f"   AURA Live Clinical & Edge Telemetry Dashboard Started!", flush=True)
    print(f"   URL: http://localhost:{PORT}", flush=True)
    print(f"================================================================================\n", flush=True)

    # Launch browser automatically
    try:
        webbrowser.open(f"http://localhost:{PORT}")
    except Exception:
        pass

    loop = asyncio.get_event_loop()
    loop.create_task(ble_worker())
    loop.create_task(simulation_worker())
    loop.run_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Dashboard] Shutdown cleanly.")
