"""
data_pipeline/simple_edf.py

Lightweight, pure-Python / NumPy European Data Format (EDF/EDF+) reader.
Provides zero-dependency EDF reading when MNE-Python is not installed in the host environment.
"""

import os
import re
import numpy as np


class SimpleEDFReader:
    """
    Standard EDF (European Data Format) binary parser with zero external dependencies beyond NumPy.
    Complies with 1992 Kemp et al. specification (Electroencephalogr Clin Neurophysiol 82: 400-401).
    """

    def __init__(self, file_path):
        self.file_path = file_path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"EDF file not found: {file_path}")

        with open(file_path, "rb") as f:
            header_bytes = f.read(256)
            if len(header_bytes) < 256:
                raise ValueError(f"Corrupt EDF header in {file_path}")

            self.version = header_bytes[0:8].decode("ascii", errors="ignore").strip()
            self.patient_id = header_bytes[8:88].decode("ascii", errors="ignore").strip()
            self.recording_id = header_bytes[88:168].decode("ascii", errors="ignore").strip()
            self.start_date = header_bytes[168:176].decode("ascii", errors="ignore").strip()
            self.start_time = header_bytes[176:184].decode("ascii", errors="ignore").strip()
            self.header_bytes_count = int(header_bytes[184:192].decode("ascii", errors="ignore").strip())
            self.reserved = header_bytes[192:236].decode("ascii", errors="ignore").strip()
            self.num_records = int(header_bytes[236:244].decode("ascii", errors="ignore").strip())
            self.record_duration = float(header_bytes[244:252].decode("ascii", errors="ignore").strip())
            self.num_channels = int(header_bytes[252:256].decode("ascii", errors="ignore").strip())

            ns = self.num_channels
            # Signal header parsing
            raw_labels = f.read(ns * 16).decode("ascii", errors="ignore")
            self.ch_names = [raw_labels[i*16:(i+1)*16].strip() for i in range(ns)]
            
            f.read(ns * 80) # Transducer type
            raw_units = f.read(ns * 8).decode("ascii", errors="ignore")
            self.units = [raw_units[i*8:(i+1)*8].strip() for i in range(ns)]

            raw_phys_min = f.read(ns * 8).decode("ascii", errors="ignore")
            self.phys_min = np.array([float(raw_phys_min[i*8:(i+1)*8].strip()) for i in range(ns)])

            raw_phys_max = f.read(ns * 8).decode("ascii", errors="ignore")
            self.phys_max = np.array([float(raw_phys_max[i*8:(i+1)*8].strip()) for i in range(ns)])

            raw_dig_min = f.read(ns * 8).decode("ascii", errors="ignore")
            self.dig_min = np.array([float(raw_dig_min[i*8:(i+1)*8].strip()) for i in range(ns)])

            raw_dig_max = f.read(ns * 8).decode("ascii", errors="ignore")
            self.dig_max = np.array([float(raw_dig_max[i*8:(i+1)*8].strip()) for i in range(ns)])

            f.read(ns * 80) # Prefiltering
            raw_n_samples = f.read(ns * 8).decode("ascii", errors="ignore")
            self.samples_per_record = np.array([int(raw_n_samples[i*8:(i+1)*8].strip()) for i in range(ns)])
            f.read(ns * 32) # Reserved per signal

            self.sampling_rates = self.samples_per_record / max(1e-6, self.record_duration)

            # Precalculate digital-to-physical scaling factors
            dig_range = self.dig_max - self.dig_min
            dig_range[dig_range == 0] = 1.0
            self.scale = (self.phys_max - self.phys_min) / dig_range
            self.offset = self.phys_min - self.scale * self.dig_min

    def get_sampling_rate(self, ch_idx=0):
        return float(self.sampling_rates[ch_idx])

    def read_channels(self, target_channels=None):
        """
        Reads requested channels into a numpy array (n_channels, n_samples).
        target_channels: list of channel names (case-insensitive) or integer indices.
        """
        if target_channels is None:
            ch_indices = list(range(self.num_channels))
        else:
            ch_indices = []
            for target in target_channels:
                if isinstance(target, int):
                    ch_indices.append(target)
                else:
                    target_clean = target.strip().lower()
                    found = False
                    for i, name in enumerate(self.ch_names):
                        if name.lower() == target_clean:
                            ch_indices.append(i)
                            found = True
                            break
                    if not found:
                        raise ValueError(f"Channel '{target}' not found in EDF (available: {self.ch_names})")

        total_record_samples = int(np.sum(self.samples_per_record))
        bytes_per_record = total_record_samples * 2

        with open(self.file_path, "rb") as f:
            f.seek(self.header_bytes_count)
            raw_bytes = f.read()

        n_actual_records = len(raw_bytes) // bytes_per_record
        if n_actual_records == 0:
            return np.zeros((len(ch_indices), 0), dtype=np.float32)

        data_int16 = np.frombuffer(raw_bytes[:n_actual_records * bytes_per_record], dtype="<i2")
        records = data_int16.reshape((n_actual_records, total_record_samples))

        offsets = np.concatenate([[0], np.cumsum(self.samples_per_record)[:-1]])
        out_signals = []

        for ch in ch_indices:
            start_off = offsets[ch]
            n_samp = self.samples_per_record[ch]
            ch_blocks = records[:, start_off:start_off + n_samp]
            ch_flat = ch_blocks.flatten().astype(np.float32)
            # Convert to physical units (usually uV in EEG)
            phys_signal = ch_flat * self.scale[ch] + self.offset[ch]
            out_signals.append(phys_signal)

        return np.array(out_signals, dtype=np.float32), [self.ch_names[i] for i in ch_indices], self.sampling_rates[ch_indices[0]]
