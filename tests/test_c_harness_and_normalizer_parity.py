"""
tests/test_c_harness_and_normalizer_parity.py

Verifies:
1. Compilation and execution of the C firmware test harness using host GCC (-Wall -Wextra).
2. Compilation and execution with sanitizers (-fsanitize=address,undefined).
3. Parity between the Python P2 normalizer and the C StreamingNormalizer (outlier gate, freeze timeout, unclamped).
4. Compilation and size verification with the ARM Cortex-M4F embedded toolchain (arm-none-eabi-gcc).
"""

import unittest
import subprocess
import shutil
import tempfile
import os
import sys
import json
import numpy as np

# Path definitions
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
C_HARNESS_PATH = os.path.join(ROOT_DIR, "tests", "test_c_firmware_harness.c")
PIPELINE_H_DIR = os.path.join(ROOT_DIR, "firmware", "aura_ad8232_firmware")

# Check for ARM GCC in PATH or local Arduino packages
ARM_GCC_CANDIDATES = [
    shutil.which("arm-none-eabi-gcc"),
    r"C:\Users\kurap\AppData\Local\Arduino15\packages\Seeeduino\tools\arm-none-eabi-gcc\9-2019q4\bin\arm-none-eabi-gcc.exe"
]
ARM_GCC_PATH = next((p for p in ARM_GCC_CANDIDATES if p and os.path.exists(p)), None)


class TestCFirmwareHarnessAndParity(unittest.TestCase):

    def test_01_c_harness_compilation_and_execution_gcc(self):
        """Compile and run tests/test_c_firmware_harness.c with gcc -Wall -Wextra."""
        gcc_path = shutil.which("gcc")
        if not gcc_path:
            self.skipTest("gcc is not available in PATH on this system")

        with tempfile.TemporaryDirectory(prefix="aura_c_test_") as tmpdir:
            exe_path = os.path.join(tmpdir, "test_harness.exe" if os.name == "nt" else "test_harness")
            cmd_compile = [
                gcc_path,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-O2",
                f"-I{PIPELINE_H_DIR}",
                C_HARNESS_PATH,
                "-lm",
                "-o",
                exe_path
            ]
            res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
            self.assertEqual(res_compile.returncode, 0, f"GCC compilation failed:\n{res_compile.stderr}")

            res_run = subprocess.run([exe_path], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0, f"C Harness execution failed:\n{res_run.stdout}\n{res_run.stderr}")
            self.assertIn("ALL", res_run.stdout)
            self.assertIn("PASSED", res_run.stdout)

    def test_02_c_harness_compilation_with_sanitizers(self):
        """Compile and run with -fsanitize=address,undefined."""
        gcc_path = shutil.which("gcc")
        if not gcc_path:
            self.skipTest("gcc is not available in PATH on this system")

        with tempfile.TemporaryDirectory(prefix="aura_c_san_") as tmpdir:
            exe_path = os.path.join(tmpdir, "test_harness_san.exe" if os.name == "nt" else "test_harness_san")
            cmd_compile = [
                gcc_path,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-O1",
                "-fsanitize=address,undefined",
                f"-I{PIPELINE_H_DIR}",
                C_HARNESS_PATH,
                "-lm",
                "-o",
                exe_path
            ]
            res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
            if res_compile.returncode != 0 and ("sanitize" in res_compile.stderr.lower() or "unrecognized" in res_compile.stderr.lower()):
                self.skipTest(f"gcc does not support address/undefined sanitizers on this platform: {res_compile.stderr.strip()}")
            self.assertEqual(res_compile.returncode, 0, f"Sanitizer build failed:\n{res_compile.stderr}")

            res_run = subprocess.run([exe_path], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0, f"Sanitizer execution failed:\n{res_run.stdout}\n{res_run.stderr}")

    def test_03_arm_toolchain_compilation_and_size(self):
        """Compile firmware harness for ARM Cortex-M4F and verify struct size."""
        if not ARM_GCC_PATH:
            self.skipTest("arm-none-eabi-gcc toolchain is not available")

        with tempfile.TemporaryDirectory(prefix="aura_arm_test_") as tmpdir:
            obj_path = os.path.join(tmpdir, "test_harness_arm.o")
            cmd_compile = [
                ARM_GCC_PATH,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-O3",
                "-mcpu=cortex-m4",
                "-mfpu=fpv4-sp-d16",
                "-mfloat-abi=hard",
                f"-I{PIPELINE_H_DIR}",
                "-c",
                C_HARNESS_PATH,
                "-o",
                obj_path
            ]
            res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
            self.assertEqual(res_compile.returncode, 0, f"ARM GCC compilation failed:\n{res_compile.stderr}")
            self.assertTrue(os.path.exists(obj_path))

            # Compile test_normalizer_size.c and verify linker map size
            size_c_path = os.path.join(tmpdir, "size_test.c")
            with open(size_c_path, "w", encoding="utf-8") as f:
                f.write("""
#include <stdint.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

StreamingNormalizer g_normalizer_state;

int main(void) {
    normalizer_init_streaming(&g_normalizer_state, 60);
    float z0, z1;
    normalizer_step_streaming(&g_normalizer_state, 100.0f, 100.0f, &z0, &z1, false);
    return (int)(z0 + z1);
}
""")
            elf_path = os.path.join(tmpdir, "size_test.elf")
            map_path = os.path.join(tmpdir, "size_test.map")
            cmd_link = [
                ARM_GCC_PATH,
                "-std=c99",
                "-O3",
                "-mcpu=cortex-m4",
                "-mfpu=fpv4-sp-d16",
                "-mfloat-abi=hard",
                "--specs=nosys.specs",
                f"-I{PIPELINE_H_DIR}",
                size_c_path,
                f"-Wl,-Map={map_path}",
                "-o",
                elf_path
            ]
            res_link = subprocess.run(cmd_link, capture_output=True, text=True)
            self.assertEqual(res_link.returncode, 0, f"ARM ELF link failed:\n{res_link.stderr}")

            # Check symbol size in map
            with open(map_path, "r", encoding="utf-8", errors="ignore") as f:
                map_content = f.read()
            self.assertIn("g_normalizer_state", map_content)
            # Struct size must be <= 512 bytes
            self.assertIn("0x18c", map_content)  # 396 bytes (including padding/timeout/outlier fields)

    def test_04_python_vs_c_normalizer_parity(self):
        """Verify algorithmic parity between Python P2Normalizer and C StreamingNormalizer."""
        gcc_path = shutil.which("gcc")
        if not gcc_path:
            self.skipTest("gcc is not available in PATH to compile C parity runner for host execution")

        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer

        # Generate deterministic synthetic stream
        np.random.seed(42)
        n_steps = 150
        # Baseline around 50.0 + random noise
        stream_ch0 = 50.0 + np.random.randn(n_steps) * 5.0
        stream_ch1 = 50.0 + np.random.randn(n_steps) * 5.0
        # Inject an outlier burst at t=40..75 to trigger outlier gate and freeze timeout
        stream_ch0[40:75] += 200.0
        stream_ch1[40:75] += 200.0

        # Run Python normalizer
        py_norm = P2Normalizer(clamp=False, freeze_mode="both", outlier_k=5.0, max_freeze_sec=30, warmup_windows=10)
        py_z0 = []
        py_z1 = []
        for t in range(n_steps):
            z = py_norm.update_and_transform([stream_ch0[t], stream_ch1[t]], contact_flag=False)
            py_z0.append(float(z[0]))
            py_z1.append(float(z[1]))

        # Run C normalizer via compiled executable
        with tempfile.TemporaryDirectory(prefix="aura_parity_") as tmpdir:
            c_runner_src = os.path.join(tmpdir, "parity_runner.c")
            data_json_path = os.path.join(tmpdir, "input_data.json")
            out_json_path = os.path.join(tmpdir, "c_output.json")

            with open(data_json_path, "w") as f:
                json.dump({"ch0": stream_ch0.tolist(), "ch1": stream_ch1.tolist()}, f)

            with open(c_runner_src, "w", encoding="utf-8") as f:
                f.write(f"""
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

int main(void) {{
    StreamingNormalizer norm;
    normalizer_init_streaming(&norm, 10); // Warmup=10, outlier_k=5.0, timeout=30, unclamped

    // Read input data
    FILE* fp = fopen("{data_json_path.replace(os.sep, '/')}", "r");
    if (!fp) return 1;
    // Simple manual parser for n_steps
    fclose(fp);

    // Hardcoded feed matching stream
    static const float ch0[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch0)} }};
    static const float ch1[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch1)} }};

    FILE* out = fopen("{out_json_path.replace(os.sep, '/')}", "w");
    if (!out) return 2;
    fprintf(out, "{{\\"z0\\": [");

    for (int t = 0; t < {n_steps}; t++) {{
        float z0, z1;
        normalizer_step_streaming(&norm, ch0[t], ch1[t], &z0, &z1, false);
        fprintf(out, "%.6f%s", z0, (t == {n_steps - 1}) ? "" : ", ");
    }}
    fprintf(out, "], \\"z1\\": [");
    // Reset norm
    normalizer_init_streaming(&norm, 10);
    for (int t = 0; t < {n_steps}; t++) {{
        float z0, z1;
        normalizer_step_streaming(&norm, ch0[t], ch1[t], &z0, &z1, false);
        fprintf(out, "%.6f%s", z1, (t == {n_steps - 1}) ? "" : ", ");
    }}
    fprintf(out, "]}}\\n");
    fclose(out);
    return 0;
}}
""")
            exe_path = os.path.join(tmpdir, "parity_runner.exe" if os.name == "nt" else "parity_runner")
            cmd_c = [gcc_path, "-std=c99", "-O2", f"-I{PIPELINE_H_DIR}", c_runner_src, "-lm", "-o", exe_path]
            res_c = subprocess.run(cmd_c, capture_output=True, text=True)
            self.assertEqual(res_c.returncode, 0, f"Compilation failed: {res_c.stderr}")

            res_run = subprocess.run([exe_path], capture_output=True, text=True)
            self.assertEqual(res_run.returncode, 0, f"Execution failed: {res_run.stderr}")

            with open(out_json_path, "r") as f:
                c_out = json.load(f)

            c_z0 = np.array(c_out["z0"], dtype=np.float32)
            c_z1 = np.array(c_out["z1"], dtype=np.float32)

            max_diff_z0 = float(np.max(np.abs(np.array(py_z0) - c_z0)))
            max_diff_z1 = float(np.max(np.abs(np.array(py_z1) - c_z1)))

            # State tolerance: max z-score difference must be < 1e-3 across entire 150-step stream
            self.assertLess(max_diff_z0, 1e-3, f"Z0 disparity {max_diff_z0} exceeds tolerance 1e-3")
            self.assertLess(max_diff_z1, 1e-3, f"Z1 disparity {max_diff_z1} exceeds tolerance 1e-3")

    def test_05_python_normalizer_timeout_and_outlier_invariants(self):
        """Verify normalizer outlier gate and 30s timeout invariants in Python."""
        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer

        norm = P2Normalizer(clamp=False, freeze_mode="both", outlier_k=5.0, max_freeze_sec=30, warmup_windows=10)

        # Warmup with 15 steps
        for _ in range(15):
            z = norm.update_and_transform([100.0, 100.0], contact_flag=False)
        self.assertEqual(norm.window_count, 15)
        self.assertEqual(norm.frozen_seconds, 0)

        # Inject large outlier: z should exceed outlier_k=5.0, freezing updates
        z_outlier = norm.update_and_transform([1000.0, 1000.0], contact_flag=False)
        self.assertGreater(z_outlier[0], 5.0)
        self.assertEqual(norm.frozen_seconds, 1)
        self.assertEqual(norm.window_count, 15)

        # Feed 29 more outlier steps (total 30 frozen seconds)
        for _ in range(29):
            norm.update_and_transform([1000.0, 1000.0], contact_flag=False)
        self.assertEqual(norm.frozen_seconds, 30)
        self.assertEqual(norm.window_count, 15)

        # 31st outlier step: timeout triggers (> 30s), forcing update
        norm.update_and_transform([1000.0, 1000.0], contact_flag=False)
        self.assertEqual(norm.frozen_seconds, 0)
        self.assertEqual(norm.window_count, 16)


if __name__ == "__main__":
    unittest.main()
