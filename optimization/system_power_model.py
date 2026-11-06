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
  3. Analog Front-End (AFE) Continuous Power (TI ADS1292R, SBAS502C):
     - Table 7.5 (p. 7): 335 uW per channel at 3.0V AVDD / 1.8V DVDD, 250 SPS.
     - For 2-channel behind-the-ear wearable montage (Left BTE + Cross BTE):
       P_afe = 2 * 335 uW = 670.0 uW (>95% of total device baseline draw).
     - Standby Mode (SBAS502C Section 8.4.1, Section 8.5.1):
       P_standby = 160.0 uW typical (AVDD=3.0V, DVDD=1.8V, internal ref ON, RLD off).
       Registers ARE PRESERVED. Wakeup opcode 02h takes 4 t_CLK (<8 us) + 3 t_DR (12.0 ms) sinc filter settling.
     - Deep Power-Down Mode (SBAS502C Section 8.5.2, Table 7.5):
       P_pwdn = 1.0 uW (1.8V DVDD) to 4.0 uW (3.3V DVDD).
       Registers ARE RESET. Wakeup requires 33-150 ms ref cap charge + 12 ms filter settling + SPI register reload.
  4. Tier 0 Trigger Reality (Biophysical Limits):
     - Scalp/BTE EEG is 5-50 uV with +/-300 mV DC half-cell offset and 50/60 Hz mains interference.
     - A bare nano-power comparator has +/-1-5 mV offset and cannot resolve microvolt EEG.
     - A physically credible analog wake-gate requires an ultra-low-power instrumentation amplifier
       and bandpass filter (0.5-30 Hz) with >90 dB CMRR, drawing >= 20 uA (65.0 uW @ 3.3V) due to
       fundamental thermal noise limits (noise propto 1/sqrt(I_bias)).
     - Accelerometer as wake trigger misses non-motor focal seizures (>60% of cases) and wakes constantly
       during normal walking; motion sensing is effective as a false-alarm VETO, not an EEG wake trigger.
  5. BLE Radio Transceiver (Nordic SoftDevice):
     - Background connection maintenance: P_ble_idle = 12.0 uW (ULP mode, 1s connection interval)
     - Alarm transmission burst: E_ble_alarm = 15.84 mW * 20 ms = 316.8 uJ per alarm packet
  6. Battery Capacity & Regulation Basis:
     - 150 mAh LiPo cell at 3.7V nominal = 555.0 mWh = 555,000 uWh chemical energy.
     - Via 3.3V low-quiescent LDO (eta = 3.3/3.7 = 89.2%): 495,000 uWh usable energy.
     - Internal battery self-discharge (~2%/month) adds ~7.5 uW continuous leakage floor.
"""

import numpy as np


class SystemPowerModel:
    def __init__(
        self,
        v_supply=3.3,
        v_battery_nominal=3.7,
        battery_capacity_mah=150.0,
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
        self.v_battery_nominal = v_battery_nominal
        self.battery_capacity_mah = battery_capacity_mah
        self.battery_energy_nominal_uwh = battery_capacity_mah * v_battery_nominal * 1000.0  # 555,000 uWh
        self.ldo_efficiency = v_supply / v_battery_nominal  # 89.19%
        self.battery_energy_ldo_uwh = battery_capacity_mah * v_supply * 1000.0  # 495,000 uWh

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
        afe_duty_cycled_power_uw=None,
        tier0_trigger_power_uw=0.0,
        include_self_discharge=False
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
            tier0_trigger_power_uw: Continuous power of Tier 0 analog wake circuit.
            include_self_discharge: If True, adds 7.5 uW self-discharge floor.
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

        # 4. Tier 0 Trigger & Self-Discharge
        p_t0_uw = tier0_trigger_power_uw
        p_self_discharge_uw = 7.5 if include_self_discharge else 0.0

        total_system_power_uw = p_mcu_uw + p_afe_uw + p_ble_total_uw + p_t0_uw + p_self_discharge_uw

        # Battery Life across both voltage bases
        battery_days_nominal_3v7 = (self.battery_energy_nominal_uwh / total_system_power_uw) / 24.0
        battery_days_ldo_3v3 = (self.battery_energy_ldo_uwh / total_system_power_uw) / 24.0

        return {
            "tier0_trigger_uw": float(p_t0_uw),
            "p_mcu_uw": float(p_mcu_uw),
            "p_afe_uw": float(p_afe_uw),
            "p_ble_uw": float(p_ble_total_uw),
            "p_ble_transmissions_uw": float(p_ble_transmissions_uw),
            "total_system_power_uw": float(total_system_power_uw),
            "mcu_duty_cycle_pct": float(duty_cycle * 100.0),
            "battery_life_days_nominal_3v7": float(battery_days_nominal_3v7),
            "battery_life_days_ldo_3v3": float(battery_days_ldo_3v3),
            "compute_pct_of_total": float((p_mcu_uw / total_system_power_uw) * 100.0)
        }

    def compare_configurations(self):
        """
        System-level comparison across biopotential front-ends and architectures:
        1. Always-On Monolithic Baseline (ADS1292R, uncalibrated FA rate: 15.4/hr)
        2. Compute Early-Exit Only (ADS1292R, always-on MCU)
        3. Full AURA Edge System (ADS1292R Continuous AFE, Low FA: 0.67/hr)
        4. AURA Standby-Gated System (ADS1292R Standby + 65 uW Bio-Amp Trigger)
        5. Dual AD8232 Analog Front-End (2x 170 uA @ 3.3V = 1122 uW + 18 uW SAADC DMA)
        6. Dual AD8232 with SDN Shutdown (Off-body power-down: 6.6 uW total AFE)
        """
        # 1. Monolithic Baseline: wake_rate=1.0, 48,924 cycles, FA=15.4/hr
        base = self.evaluate_system_power(
            wake_rate=1.0, avg_active_cycles=48924, false_alarms_per_hour=15.4, ble_mode="ulp"
        )
        # 2. Compute Early Exit alone: wake_rate=1.0, 39,674 cycles, FA=15.4/hr
        ee_only = self.evaluate_system_power(
            wake_rate=1.0, avg_active_cycles=39674, false_alarms_per_hour=15.4, ble_mode="ulp"
        )
        # 3. Full AURA Edge System: wake_rate=0.08, 40,042 cycles, FA=0.67/hr (Continuous ADS1292R AFE)
        aura = self.evaluate_system_power(
            wake_rate=0.08, avg_active_cycles=40042, false_alarms_per_hour=0.67, ble_mode="ulp"
        )
        # 4. AURA Standby-Gated: 65 uW analog pre-amp, 160 uW AFE standby (SBAS502C), wake_rate=0.08
        aura_standby = self.evaluate_system_power(
            wake_rate=0.08, avg_active_cycles=40042, false_alarms_per_hour=0.67, ble_mode="ulp",
            afe_duty_cycled_power_uw=160.0, tier0_trigger_power_uw=65.0
        )
        # 5. Dual AD8232 Analog Front-End (2x 561 uW = 1122 uW continuous + 18 uW SAADC DMA)
        # AD8232 draws 170 uA per module @ 3.3V = 561 uW per channel; 2 channels = 1122 uW.
        p_ad8232_continuous_uw = 2.0 * 561.0 + 18.0
        aura_ad8232_active = self.evaluate_system_power(
            wake_rate=0.08, avg_active_cycles=40042, false_alarms_per_hour=0.67, ble_mode="ulp",
            afe_duty_cycled_power_uw=p_ad8232_continuous_uw
        )
        # 6. Dual AD8232 with SDN Pin Shutdown (Off-body standby: 2x 1.0 uA = 6.6 uW)
        p_ad8232_shutdown_uw = 2.0 * (1.0 * 3.3)
        aura_ad8232_sdn = self.evaluate_system_power(
            wake_rate=0.00, avg_active_cycles=0, false_alarms_per_hour=0.0, ble_mode="ulp",
            afe_duty_cycled_power_uw=p_ad8232_shutdown_uw
        )

        return {
            "Monolithic Baseline (ADS1292R Always-On, Uncalibrated)": base,
            "Compute Early-Exit Only (ADS1292R Always-On)": ee_only,
            "Full AURA Edge System (ADS1292R Continuous AFE)": aura,
            "AURA Standby-Gated System (ADS1292R Standby Trigger)": aura_standby,
            "Dual AD8232 Analog Front-End (Continuous 1.14 mW)": aura_ad8232_active,
            "Dual AD8232 with SDN Pin Shutdown (Off-Body Standby)": aura_ad8232_sdn
        }

    def print_sensitivity_analysis(self):
        """Prints parametric sensitivity sweeps across wake rates and AFE power modes."""
        print("\n" + "=" * 115)
        print("  PARAMETRIC SENSITIVITY SWEEP: SYSTEM POWER VS WAKE RATE, ADS1292R & AD8232 AFE MODES")
        print("=" * 115)
        print(f"{'Wake Rate':<10} | {'MCU Power':<12} | {'ADS1292R (670uW)':<18} | {'Dual AD8232 (1140uW)':<22} | {'Days ADS1292R':<14} | {'Days AD8232'}")
        print("-" * 115)
        for wr in [0.01, 0.05, 0.08, 0.15, 0.30, 0.50, 1.00]:
            res_ads = self.evaluate_system_power(wake_rate=wr, avg_active_cycles=40042, false_alarms_per_hour=1.0)
            res_ad8232 = self.evaluate_system_power(
                wake_rate=wr, avg_active_cycles=40042, false_alarms_per_hour=1.0,
                afe_duty_cycled_power_uw=1140.0
            )
            print(f"{wr*100:5.1f}%     | {res_ads['p_mcu_uw']:9.2f} uW | {res_ads['total_system_power_uw']:15.1f} uW | "
                  f"{res_ad8232['total_system_power_uw']:18.1f} uW | {res_ads['battery_life_days_ldo_3v3']:10.1f} d   | "
                  f"{res_ad8232['battery_life_days_ldo_3v3']:8.1f} d")
        print("-" * 115)


if __name__ == "__main__":
    model = SystemPowerModel(num_afe_channels=2, afe_per_channel_uw=335.0)
    comp = model.compare_configurations()
    print("=" * 115)
    print("  AURA SYSTEM-LEVEL PHYSIOLOGICAL POWER & BATTERY LIFE MODEL: ADS1292R VS AD8232 (150 mAh LiPo)")
    print("=" * 115)
    for name, res in comp.items():
        print(f"\nConfiguration: {name}")
        print(f"  Tier 0 Trigger   : {res['tier0_trigger_uw']:6.2f} uW")
        print(f"  MCU Compute Power: {res['p_mcu_uw']:6.2f} uW (Duty Cycle: {res['mcu_duty_cycle_pct']:.3f}%, {res['compute_pct_of_total']:.2f}% of total)")
        print(f"  AFE Power (2-Ch) : {res['p_afe_uw']:6.1f} uW")
        print(f"  BLE Radio Power  : {res['p_ble_uw']:6.2f} uW (Alarm TX: {res['p_ble_transmissions_uw']:.3f} uW)")
        print(f"  Total System     : {res['total_system_power_uw']:6.1f} uW")
        print(f"  Battery Life     : {res['battery_life_days_nominal_3v7']:6.1f} days (3.7V Nominal, 555 mWh) | "
              f"{res['battery_life_days_ldo_3v3']:6.1f} days (3.3V LDO Regulated, 495 mWh)")

    model.print_sensitivity_analysis()

