"""
optimization/system_power_model.py

Physiological & System-Level Power Budget Model for Wearable Behind-the-Ear EEG.
Hardware Target: Nordic nRF52840 (ARM Cortex-M4F @ 64 MHz, 3.3V) + Low-Power Biopotential AFE.

Rigorous Power Accounting Across All Hardware Subsystems:
  1. Microcontroller Active Inference Power:
     P_mcu_act = 15.84 mW (4.8 mA @ 3.3V, 64 MHz Cortex-M4F)
     Execution time: ~0.76 ms per 1.0s window -> duty cycle = 0.076%
     Average compute power = ~12.1 uW
  2. Microcontroller Deep Sleep Power:
     P_mcu_sleep = 4.95 uW (System ON RTC retention, 1.5 uA @ 3.3V)
  3. Analog Front-End (AFE) Continuous Power:
     TI ADS1292R draws 335 uW PER CHANNEL at 3.0V/3.3V, 250 SPS (datasheet SBAS502B, p.7).
     For a 2-channel behind-the-ear wearable montage (e.g. Byteflies Sensor Dot: Left BTE + Cross BTE):
     P_afe = 2 * 335 uW = 670.0 uW (dominates 95-97% of total device energy).
  4. BLE Radio Transceiver (Nordic SoftDevice):
     - Background connection maintenance: P_ble_idle = 12.0 uW (ULP mode, 1s connection interval)
     - Alarm transmission burst: E_ble_alarm = 15.84 mW * 20 ms = 316.8 uJ per alarm packet

Key Architectural & Clinical Findings:
  1. Compute Energy Reality:
     Saving 18% of MCU compute (~2.2 uW) represents only ~0.31% of total system power (700 uW).
     Framing compute savings as "massive system-level battery savings" is physically invalid.
  2. Clinical Usability & Alarm Fatigue:
     The true technical contribution of AURA's bounded self-calibrating normalizer and causal persistence
     is solving clinical ALARM FATIGUE: reducing false alarms from 15.4/hr (370 false alerts/day) down to
     <1.0/hr (<24 alerts/day), converting an unwearable prototype into a clinically viable monitor.
  3. System-Level Energy Frontier: Front-End Power-State Throttling:
     The only path to massive system-level battery extension (>2x) is using the Tier 1 Wake-Gate
     to throttle the front-end (e.g. low-power standby / reduced sample rate during quiescent EEG),
     saving up to 335-500 uW of continuous AFE draw.
"""

import numpy as np


class SystemPowerModel:
    def __init__(
        self,
        v_supply=3.3,
        mcu_act_current_ma=4.8,
        mcu_sleep_current_ua=1.5,
        num_afe_channels=2,
        afe_per_channel_uw=335.0,
        ble_ulp_idle_uw=12.0,
        ble_fast_idle_uw=120.0,
        ble_tx_power_mw=15.84,
        ble_alarm_duration_ms=20.0,
        clock_freq_hz=64e6
    ):
        self.v_supply = v_supply
        self.p_mcu_act_mw = v_supply * mcu_act_current_ma
        self.p_mcu_sleep_uw = v_supply * mcu_sleep_current_ua
        self.num_afe_channels = num_afe_channels
        self.p_afe_uw = float(num_afe_channels * afe_per_channel_uw)
        self.p_ble_ulp_uw = ble_ulp_idle_uw
        self.p_ble_fast_uw = ble_fast_idle_uw
        self.e_ble_alarm_uj = ble_tx_power_mw * ble_alarm_duration_ms
        self.clock_freq_hz = clock_freq_hz

    def evaluate_system_power(
        self,
        wake_rate=0.08,
        avg_active_cycles=40042,
        false_alarms_per_hour=0.67,
        true_alarms_per_hour=0.05,
        stride_sec=1.0,
        ble_mode="ulp",
        afe_duty_cycled_power_uw=None
    ):
        """
        Computes average continuous system power in microwatts (uW).
        
        Args:
            wake_rate: Fraction of 1-second strides where Tier 1 Wake-Gate wakes the MCU.
            avg_active_cycles: Average Cortex-M4 cycles spent when awake.
            false_alarms_per_hour: Rate of false positive alarm transmissions.
            true_alarms_per_hour: Rate of true positive alarm transmissions.
            stride_sec: Stride duration between evaluation windows.
            ble_mode: 'ulp' (Ultra-Low-Power, 1s interval) or 'fast' (demo mode).
            afe_duty_cycled_power_uw: Optional throttled AFE power if wake-gate controls AFE.
        """
        # Active execution time when awake
        t_active_sec = avg_active_cycles / self.clock_freq_hz
        duty_cycle = (wake_rate * t_active_sec) / stride_sec
        duty_cycle = min(1.0, max(0.0, duty_cycle))

        # 1. MCU Power
        p_mcu_uw = duty_cycle * (self.p_mcu_act_mw * 1000.0) + (1.0 - duty_cycle) * self.p_mcu_sleep_uw

        # 2. AFE Power (2-channel ADS1292R default: 670 uW, or throttled if gated)
        p_afe_uw = self.p_afe_uw if afe_duty_cycled_power_uw is None else afe_duty_cycled_power_uw

        # 3. BLE Radio Power
        p_ble_base = self.p_ble_ulp_uw if ble_mode == "ulp" else self.p_ble_fast_uw
        total_alarms_per_hr = false_alarms_per_hour + true_alarms_per_hour
        e_alarm_hr_uj = total_alarms_per_hr * self.e_ble_alarm_uj
        p_ble_transmissions_uw = e_alarm_hr_uj / 3600.0
        p_ble_total_uw = p_ble_base + p_ble_transmissions_uw

        total_system_power_uw = p_mcu_uw + p_afe_uw + p_ble_total_uw

        # 150 mAh 3.7V battery (555 mWh = 555,000 uWh)
        battery_energy_uwh = 150.0 * 3.7 * 1000.0
        battery_life_days = (battery_energy_uwh / total_system_power_uw) / 24.0

        return {
            "p_mcu_uw": float(p_mcu_uw),
            "p_afe_uw": float(p_afe_uw),
            "p_ble_uw": float(p_ble_total_uw),
            "p_ble_transmissions_uw": float(p_ble_transmissions_uw),
            "total_system_power_uw": float(total_system_power_uw),
            "mcu_duty_cycle_pct": float(duty_cycle * 100.0),
            "battery_life_days": float(battery_life_days),
            "compute_pct_of_total": float((p_mcu_uw / total_system_power_uw) * 100.0)
        }

    def compare_configurations(self):
        """
        System-level comparison with honest wearable SeizeIT2 parameters:
        1. Always-On Monolithic Baseline (No wake gate, full DWT + RNN, uncalibrated high FA rate: 15.4/hr)
        2. Compute Early-Exit Only (Always-on MCU, but early exits at Step 2, uncalibrated FA rate: 15.4/hr)
        3. Full AURA Edge System (Wake-gate + Bounded Norm + Early Exit, FA rate: 0.67/hr)
        4. AURA with Front-End Throttling (Wake-gate duty-cycles AFE low-power standby during quiescent EEG)
        """
        # Baseline: wake_rate=1.0 (always on), 48,924 cycles, FA=15.4/hr (SeizeIT2 uncalibrated)
        base = self.evaluate_system_power(
            wake_rate=1.0, avg_active_cycles=48924, false_alarms_per_hour=15.4, ble_mode="ulp"
        )
        # Compute Early Exit alone: wake_rate=1.0, 40,042 cycles, FA=15.4/hr
        ee_only = self.evaluate_system_power(
            wake_rate=1.0, avg_active_cycles=40042, false_alarms_per_hour=15.4, ble_mode="ulp"
        )
        # Full AURA Edge System: wake_rate=0.08, 40,042 cycles, FA=0.67/hr (bounded self-calibrating norm)
        aura = self.evaluate_system_power(
            wake_rate=0.08, avg_active_cycles=40042, false_alarms_per_hour=0.67, ble_mode="ulp"
        )
        # Future Hardware Co-Design: AURA controlling AFE power state (throttles AFE to 250 uW during quiet EEG)
        aura_gated_afe = self.evaluate_system_power(
            wake_rate=0.08, avg_active_cycles=40042, false_alarms_per_hour=0.67, ble_mode="ulp",
            afe_duty_cycled_power_uw=280.0
        )

        return {
            "Monolithic Baseline (Always-On, Uncalibrated)": base,
            "Compute Early-Exit Only (Always-On)": ee_only,
            "Full AURA Edge System (Wake-Gate + Bounded Norm)": aura,
            "AURA Co-Design (Wake-Gate Throttled Front-End)": aura_gated_afe
        }

    def print_sensitivity_analysis(self):
        """Prints parametric sensitivity sweeps across wake rates and AFE power modes."""
        print("\n" + "=" * 80)
        print("  PARAMETRIC SENSITIVITY SWEEP: SYSTEM POWER VS WAKE RATE & AFE MODES")
        print("=" * 80)
        print(f"{'Wake Rate':<12} | {'MCU Power (uW)':<15} | {'Total @ 670uW AFE':<18} | {'Total @ 335uW AFE':<18} | {'Battery Days':<12}")
        print("-" * 80)
        for wr in [0.01, 0.05, 0.08, 0.15, 0.30, 0.50, 1.00]:
            res_670 = self.evaluate_system_power(wake_rate=wr, avg_active_cycles=40042, false_alarms_per_hour=1.0)
            res_335 = SystemPowerModel(num_afe_channels=1, afe_per_channel_uw=335.0).evaluate_system_power(
                wake_rate=wr, avg_active_cycles=40042, false_alarms_per_hour=1.0
            )
            print(f"{wr*100:6.1f}%      | {res_670['p_mcu_uw']:12.2f} uW | {res_670['total_system_power_uw']:15.1f} uW | {res_335['total_system_power_uw']:15.1f} uW | {res_670['battery_life_days']:8.1f} d")
        print("-" * 80)


if __name__ == "__main__":
    model = SystemPowerModel(num_afe_channels=2, afe_per_channel_uw=335.0)
    comp = model.compare_configurations()
    print("=" * 85)
    print("  AURA SYSTEM-LEVEL PHYSIOLOGICAL POWER & CLINICAL FATIGUE MODEL (2-Channel BTE)")
    print("=" * 85)
    for name, res in comp.items():
        print(f"\nConfiguration: {name}")
        print(f"  MCU Compute Power: {res['p_mcu_uw']:6.2f} uW (Duty Cycle: {res['mcu_duty_cycle_pct']:.3f}%, {res['compute_pct_of_total']:.2f}% of total)")
        print(f"  AFE Power (2-Ch) : {res['p_afe_uw']:6.1f} uW")
        print(f"  BLE Radio Power  : {res['p_ble_uw']:6.2f} uW (Alarm TX: {res['p_ble_transmissions_uw']:.3f} uW)")
        print(f"  Total System     : {res['total_system_power_uw']:6.1f} uW")
        print(f"  Battery Life     : {res['battery_life_days']:6.1f} days (150 mAh LiPo)")

    model.print_sensitivity_analysis()
