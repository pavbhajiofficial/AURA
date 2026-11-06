"""
tests/generate_ad8232_golden_vectors.py

Generates and exports deterministic golden test vectors for the C/C++ firmware harness:
1. 1024-sample synthetic biopotential window (4.0s @ 256 Hz).
2. Reference 5-level db4 DWT sub-band line-lengths from PyWavelets (finest_first=True):
   - cD1 (64-128 Hz, len 515)
   - cD2 (32-64 Hz, len 261)
   - cD3 (16-32 Hz, len 134)
   - cD4 (8-16 Hz, len 70)
   - cA4 (0-8 Hz, len 70)
3. Running P^2 streaming median and MAD updates across 10 sequential scalar observations.
4. Electrode contact state machine transition sequence (settling, calibrating, lead-off, rail saturation).
"""

import os
import sys
import json
import numpy as np
import pywt

sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from features import dwt_features_sequential
from streaming_calibration import P2QuantileEstimator, StreamingRobustNormalizer, ElectrodeContactStateMachine


def generate_golden_vectors():
    np.random.seed(42)

    # 1. Generate 1024-sample synthetic biopotential test window (uV scale centered at 0)
    t = np.arange(1024) / 256.0
    sig_clean = (
        25.0 * np.sin(2 * np.pi * 3.0 * t) +   # 3 Hz delta
        15.0 * np.sin(2 * np.pi * 10.0 * t) +  # 10 Hz alpha
        8.0 * np.sin(2 * np.pi * 22.0 * t) +   # 22 Hz beta
        5.0 * np.sin(2 * np.pi * 75.0 * t)     # 75 Hz high-gamma
    )
    # Add deterministic pseudorandom noise
    noise = np.random.normal(0.0, 3.0, size=1024)
    window_uV = sig_clean + noise

    # Map to 12-bit ADC counts around mid-supply (1.65V = 2048 counts, ~0.732 uV/count LSB)
    # Gain = 1100 V/V, LSB = (3.3 / 4096) / 1100 = 0.732421875 uV
    lsb_uv = (3.3 / 4096.0 / 1100.0) * 1e6
    adc_counts = np.clip(np.round(2048.0 + (window_uV / lsb_uv)), 0, 4095).astype(np.int16)

    # Reconstruct input-referred microvolts from ADC counts (integer ADC input)
    reconstructed_uv = (adc_counts.astype(np.float64) - 2048.0) * lsb_uv

    # 2. Extract reference 5-level db4 DWT sub-band line-lengths from PyWavelets
    coeffs = pywt.wavedec(reconstructed_uv, "db4", level=4, mode="symmetric")
    bands = coeffs[::-1]  # finest_first: [cD1, cD2, cD3, cD4, cA4]
    
    subband_lengths = [len(b) for b in bands]
    expected_subband_ll = [float(np.sum(np.abs(np.diff(b)))) for b in bands]
    expected_max_ll = float(np.max(expected_subband_ll))

    # 3. P^2 Estimator Golden Sequence
    p2_med = P2QuantileEstimator(p=0.5)
    test_stream = [12.5, 18.2, 9.4, 25.1, 14.8, 30.2, 11.0, 16.5, 22.0, 15.3]
    p2_progression = []
    for x in test_stream:
        est = p2_med.update(x)
        p2_progression.append({
            "input": x,
            "median_estimate": round(float(est), 4),
            "marker_heights": [round(float(q), 4) for q in p2_med.q],
            "marker_positions": list(p2_med.n)
        })

    # 4. Electrode Contact State Machine Golden Progression
    # States: 0=LEAD_OFF, 1=FAST_RESTORE, 2=SETTLING, 3=CALIBRATING, 4=ACTIVE_MONITORING, 5=RAIL_SATURATED
    sm = ElectrodeContactStateMachine(warmup_windows=4, settle_windows=2)
    # Test sequence of events: normal, lead-off, restored, settling, calibrated, rail-saturation
    sm_events = [
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 1: settling (counter 2->1)
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 2: settling (counter 1->0 -> CALIBRATING)
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 3: calibrating (1/4)
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 4: calibrating (2/4)
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 5: calibrating (3/4)
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 6: calibrating (4/4 -> ACTIVE_MONITORING)
        {"lo_plus": True,  "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 7: LEAD_OFF
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 8: FAST_RESTORE
        {"lo_plus": False, "lo_minus": False, "min_adc": 1900, "max_adc": 2200},  # tick 9: SETTLING
        {"lo_plus": False, "lo_minus": False, "min_adc": 50,   "max_adc": 2200},  # tick 10: RAIL_SATURATED (min_adc <= 124)
    ]
    sm_progression = []
    for ev in sm_events:
        res = sm.step(
            lo_plus=ev["lo_plus"],
            lo_minus=ev["lo_minus"],
            min_adc_count=ev["min_adc"],
            max_adc_count=ev["max_adc"]
        )
        sm_progression.append({
            "inputs": ev,
            "state_name": res["state_name"],
            "state_id": sm.state,
            "freeze_baseline": res["freeze_baseline"],
            "allow_alarm": res["allow_alarm"],
            "assert_fr_pulse": res["assert_fr_pulse"],
            "is_window_valid": res["is_window_valid"]
        })

    golden_data = {
        "description": "Deterministic Golden Test Vectors for AURA AD8232 C/C++ Firmware Parity",
        "parameters": {
            "sample_rate_hz": 256.0,
            "window_samples": 1024,
            "stride_samples": 256,
            "lsb_uv": round(lsb_uv, 9),
            "subband_lengths": subband_lengths
        },
        "test_window_adc_samples": [int(v) for v in adc_counts],
        "expected_dwt_subband_line_length": [round(x, 4) for x in expected_subband_ll],
        "expected_max_dwt_line_length": round(expected_max_ll, 4),
        "p2_streaming_progression": p2_progression,
        "state_machine_progression": sm_progression
    }

    out_json = "tests/golden_vectors_ad8232.json"
    os.makedirs("tests", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(golden_data, f, indent=2)

    print(f"Generated and saved golden test vectors to: {out_json}")
    print(f"  Subband lengths: {subband_lengths}")
    print(f"  Expected DWT LL: {[round(x, 2) for x in expected_subband_ll]}")
    print(f"  Expected Max LL: {expected_max_ll:.2f}")


if __name__ == "__main__":
    generate_golden_vectors()
