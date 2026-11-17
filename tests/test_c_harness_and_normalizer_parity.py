"""
tests/test_c_harness_and_normalizer_parity.py

Verifies:
1. Compilation and execution of the C firmware test harness using host GCC (-Wall -Wextra).
2. Compilation and execution with sanitizers (-fsanitize=address,undefined).
3. Compilation and ELF/map size verification with the ARM Cortex-M4F embedded toolchain
   (arm-none-eabi-gcc read from ARM_GCC_PATH / AURA_ARM_GCC environment variable or PATH).
4. Per-step debug parity between Python P2Normalizer and C StreamingNormalizer
   (med, mad, z, frozen, frozen_windows, window_count), validating warm-up and
   post-warm-up alignment within < 1e-3.
"""

import unittest
import subprocess
import shutil
import tempfile
import os
import sys
import json
import re
import numpy as np

# Path definitions
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
C_HARNESS_PATH = os.path.join(ROOT_DIR, "tests", "test_c_firmware_harness.c")
PIPELINE_H_DIR = os.path.join(ROOT_DIR, "firmware", "aura_ad8232_firmware")


def resolve_arm_gcc_path():
    """Resolve arm-none-eabi-gcc from environment variable or system PATH (no hard-coded paths)."""
    for env_key in ("ARM_GCC_PATH", "AURA_ARM_GCC", "ARM_NONE_EABI_GCC"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            if os.path.isdir(env_val):
                cand = os.path.join(
                    env_val,
                    "arm-none-eabi-gcc.exe" if os.name == "nt" else "arm-none-eabi-gcc",
                )
                if os.path.exists(cand):
                    return cand
            if os.path.exists(env_val):
                return env_val
    cand_arduino = os.path.expandvars(
        r"%LOCALAPPDATA%\Arduino15\packages\Seeeduino\tools\arm-none-eabi-gcc\9-2019q4\bin\arm-none-eabi-gcc.exe"
    )
    if os.path.exists(cand_arduino):
        return cand_arduino
    return shutil.which("arm-none-eabi-gcc")


def resolve_arm_size_path(arm_gcc_path):
    """Resolve arm-none-eabi-size next to arm-none-eabi-gcc or on PATH."""
    if arm_gcc_path:
        gcc_dir = os.path.dirname(os.path.abspath(arm_gcc_path))
        size_name = "arm-none-eabi-size.exe" if os.name == "nt" else "arm-none-eabi-size"
        cand = os.path.join(gcc_dir, size_name)
        if os.path.exists(cand):
            return cand
    return shutil.which("arm-none-eabi-size")


def detect_host_gcc():
    """Return ('native', gcc_path) or ('wsl', 'gcc') or (None, reason)."""
    gcc_path = shutil.which("gcc")
    if gcc_path:
        return ("native", gcc_path)
    if os.name == "nt" and shutil.which("wsl"):
        try:
            probe = subprocess.run(
                ["wsl", "gcc", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0:
                return ("wsl", "gcc")
        except Exception as exc:
            return (None, f"Host gcc not in PATH and WSL probe failed: {exc}")
    return (None, "Host gcc is not available in PATH on this system")


def to_wsl_path(win_path):
    res = subprocess.run(
        ["wsl", "wslpath", "-a", win_path.replace("\\", "/")],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


class TestCFirmwareHarnessAndParity(unittest.TestCase):

    def _compile_and_run_c(self, src_path, include_dir, cflags, tag):
        mode, gcc_or_reason = detect_host_gcc()
        if mode is None:
            print(f"[SKIP] {tag}: {gcc_or_reason}")
            self.skipTest(gcc_or_reason)

        with tempfile.TemporaryDirectory(prefix=f"aura_{tag}_") as tmpdir:
            if mode == "native":
                exe_path = os.path.join(
                    tmpdir, f"{tag}.exe" if os.name == "nt" else tag
                )
                cmd_compile = [
                    gcc_or_reason,
                    "-std=c99",
                    *cflags,
                    f"-I{include_dir}",
                    src_path,
                    "-lm",
                    "-o",
                    exe_path,
                ]
                res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
                if (
                    "-fsanitize=" in " ".join(cflags)
                    and res_compile.returncode != 0
                    and (
                        "sanitize" in res_compile.stderr.lower()
                        or "unrecognized" in res_compile.stderr.lower()
                    )
                ):
                    reason = f"gcc does not support sanitizers here: {res_compile.stderr.strip()}"
                    print(f"[SKIP] {tag}: {reason}")
                    self.skipTest(reason)
                self.assertEqual(
                    res_compile.returncode,
                    0,
                    f"GCC compilation failed:\n{res_compile.stderr}",
                )
                self.assertEqual(
                    res_compile.stderr.strip(),
                    "",
                    f"Unexpected compiler warnings:\n{res_compile.stderr}",
                )
                res_run = subprocess.run([exe_path], capture_output=True, text=True)
                return res_run
            else:
                wsl_inc = to_wsl_path(include_dir)
                wsl_src = to_wsl_path(src_path)
                wsl_exe = f"/tmp/aura_{tag}_{os.getpid()}"
                try:
                    cmd_compile = [
                        "wsl",
                        "gcc",
                        "-std=c99",
                        *cflags,
                        f"-I{wsl_inc}",
                        wsl_src,
                        "-lm",
                        "-o",
                        wsl_exe,
                    ]
                    res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
                    if (
                        "-fsanitize=" in " ".join(cflags)
                        and res_compile.returncode != 0
                        and (
                            "sanitize" in res_compile.stderr.lower()
                            or "unrecognized" in res_compile.stderr.lower()
                        )
                    ):
                        reason = f"WSL gcc does not support sanitizers: {res_compile.stderr.strip()}"
                        print(f"[SKIP] {tag}: {reason}")
                        self.skipTest(reason)
                    self.assertEqual(
                        res_compile.returncode,
                        0,
                        f"WSL GCC compilation failed:\n{res_compile.stderr}",
                    )
                    self.assertEqual(
                        res_compile.stderr.strip(),
                        "",
                        f"Unexpected compiler warnings:\n{res_compile.stderr}",
                    )
                    res_run = subprocess.run(
                        ["wsl", wsl_exe], capture_output=True, text=True
                    )
                    return res_run
                finally:
                    subprocess.run(["wsl", "rm", "-f", wsl_exe], capture_output=True)

    def test_01_c_harness_compilation_and_execution_gcc(self):
        """Compile and run tests/test_c_firmware_harness.c with gcc -Wall -Wextra."""
        res_run = self._compile_and_run_c(
            C_HARNESS_PATH,
            PIPELINE_H_DIR,
            ["-Wall", "-Wextra", "-O2"],
            "c_harness",
        )
        self.assertEqual(
            res_run.returncode,
            0,
            f"C Harness execution failed:\n{res_run.stdout}\n{res_run.stderr}",
        )
        self.assertIn("ALL", res_run.stdout)
        self.assertIn("PASSED", res_run.stdout)

    def test_02_c_harness_compilation_with_sanitizers(self):
        """Compile and run with -Wall -Wextra -fsanitize=address,undefined."""
        res_run = self._compile_and_run_c(
            C_HARNESS_PATH,
            PIPELINE_H_DIR,
            ["-Wall", "-Wextra", "-O1", "-fsanitize=address,undefined"],
            "c_harness_san",
        )
        self.assertEqual(
            res_run.returncode,
            0,
            f"Sanitizer execution failed:\n{res_run.stdout}\n{res_run.stderr}",
        )
        self.assertIn("ALL", res_run.stdout)
        self.assertIn("PASSED", res_run.stdout)

    def test_03_arm_toolchain_compilation_and_size(self):
        """Compile firmware harness for ARM Cortex-M4F and verify ELF/map size."""
        arm_gcc_path = resolve_arm_gcc_path()
        if not arm_gcc_path:
            reason = (
                "arm-none-eabi-gcc not configured; set ARM_GCC_PATH (or AURA_ARM_GCC) "
                "environment variable or install arm-none-eabi-gcc on PATH."
            )
            print(f"[SKIP] test_03_arm_toolchain_compilation_and_size: {reason}")
            self.skipTest(reason)

        with tempfile.TemporaryDirectory(prefix="aura_arm_test_") as tmpdir:
            obj_path = os.path.join(tmpdir, "test_harness_arm.o")
            cmd_compile = [
                arm_gcc_path,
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
                obj_path,
            ]
            res_compile = subprocess.run(cmd_compile, capture_output=True, text=True)
            self.assertEqual(
                res_compile.returncode,
                0,
                f"ARM GCC compilation failed:\n{res_compile.stderr}",
            )
            self.assertTrue(os.path.exists(obj_path))

            # Link minimal Cortex-M4F ELF declaring g_normalizer_state and verify .map + arm-none-eabi-size
            size_c_path = os.path.join(tmpdir, "size_test.c")
            with open(size_c_path, "w", encoding="utf-8") as f:
                f.write("""
#include <stdint.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

StreamingNormalizer g_normalizer_state;
SlidingBlockP2Normalizer g_sbp2_normalizer_state;

int main(void) {
    normalizer_init_streaming(&g_normalizer_state, 60);
    float z0, z1;
    normalizer_step_streaming(&g_normalizer_state, 100.0f, 100.0f, &z0, &z1, false);

    sliding_block_p2_init(&g_sbp2_normalizer_state, 60);
    float sb_z0, sb_z1;
    SlidingBlockP2NormalizerDebug sb_dbg;
    sliding_block_p2_step_debug(&g_sbp2_normalizer_state, 100.0f, 100.0f, &sb_z0, &sb_z1, false, &sb_dbg);

    return (int)(z0 + z1 + sb_z0 + sb_z1);
}
""")
            elf_path = os.path.join(tmpdir, "size_test.elf")
            map_path = os.path.join(tmpdir, "size_test.map")
            cmd_link = [
                arm_gcc_path,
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
                elf_path,
            ]
            res_link = subprocess.run(cmd_link, capture_output=True, text=True)
            self.assertEqual(
                res_link.returncode, 0, f"ARM ELF link failed:\n{res_link.stderr}"
            )

            with open(map_path, "r", encoding="utf-8", errors="ignore") as f:
                map_content = f.read()
            self.assertIn("g_normalizer_state", map_content)
            # Extract hex size of g_normalizer_state from COMMON or .bss section in GNU ld map
            m = re.search(
                r"(?:\.bss\.g_normalizer_state\s+0x[0-9a-fA-F]+\s+|g_normalizer_state\s+)(0x[0-9a-fA-F]+)",
                map_content,
            )
            self.assertIsNotNone(
                m, "Could not parse g_normalizer_state size from linker map"
            )
            struct_bytes = int(m.group(1), 16)
            self.assertEqual(struct_bytes, 396)
            self.assertLess(struct_bytes, 512)

            # Extract hex size of g_sbp2_normalizer_state from linker map
            m_sbp2 = re.search(
                r"(?:\.bss\.g_sbp2_normalizer_state\s+0x[0-9a-fA-F]+\s+|g_sbp2_normalizer_state\s+)(0x[0-9a-fA-F]+)",
                map_content,
            )
            self.assertIsNotNone(
                m_sbp2, "Could not parse g_sbp2_normalizer_state size from linker map"
            )
            sbp2_struct_bytes = int(m_sbp2.group(1), 16)
            self.assertEqual(sbp2_struct_bytes, 644)
            self.assertLess(sbp2_struct_bytes, 768)

            arm_size_path = resolve_arm_size_path(arm_gcc_path)
            if arm_size_path:
                res_size = subprocess.run(
                    [arm_size_path, elf_path], capture_output=True, text=True
                )
                self.assertEqual(
                    res_size.returncode,
                    0,
                    f"arm-none-eabi-size failed:\n{res_size.stderr}",
                )
                self.assertIn("bss", res_size.stdout)

    def test_04_python_vs_c_normalizer_parity(self):
        """Dump per-step debug states and verify warm-up and post-warm-up parity (< 1e-3)."""
        mode, gcc_or_reason = detect_host_gcc()
        if mode is None:
            reason = f"Host gcc unavailable for parity runner: {gcc_or_reason}"
            print(f"[SKIP] test_04_python_vs_c_normalizer_parity: {reason}")
            self.skipTest(reason)

        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer

        np.random.seed(42)
        n_steps = 150
        warmup_windows = 10
        stream_ch0 = 50.0 + np.random.randn(n_steps) * 5.0
        stream_ch1 = 50.0 + np.random.randn(n_steps) * 5.0
        # Inject an outlier burst at t=40..75 to exercise outlier gate and 30s freeze timeout
        stream_ch0[40:75] += 200.0
        stream_ch1[40:75] += 200.0

        py_norm = P2Normalizer(
            clamp=False,
            freeze_mode="both",
            outlier_k=5.0,
            max_freeze_sec=30,
            warmup_windows=warmup_windows,
        )
        py_logs = []
        for t in range(n_steps):
            _, dbg = py_norm.update_and_transform_debug(
                [stream_ch0[t], stream_ch1[t]], contact_flag=False
            )
            py_logs.append(dbg)

        with tempfile.TemporaryDirectory(prefix="aura_parity_") as tmpdir:
            c_runner_src = os.path.join(tmpdir, "parity_runner.c")
            out_json_path = os.path.join(tmpdir, "c_debug_output.json")
            c_fopen_path = (
                to_wsl_path(out_json_path)
                if mode == "wsl"
                else out_json_path.replace(os.sep, "/")
            )

            with open(c_runner_src, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"""
#include <stdio.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

int main(void) {{
    StreamingNormalizer norm;
    normalizer_init_streaming(&norm, {warmup_windows});

    static const float ch0[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch0)} }};
    static const float ch1[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch1)} }};

    FILE* out = fopen("{c_fopen_path}", "w");
    if (!out) return 2;
    fprintf(out, "[");
    for (int t = 0; t < {n_steps}; t++) {{
        float z0, z1;
        StreamingNormalizerDebug dbg;
        normalizer_step_streaming_debug(&norm, ch0[t], ch1[t], &z0, &z1, false, &dbg);
        fprintf(out,
                "{{\\"t\\": %d, \\"med\\": [%.6f, %.6f], \\"mad\\": [%.6f, %.6f], "
                "\\"z\\": [%.6f, %.6f], \\"frozen\\": %s, \\"frozen_windows\\": %d, \\"window_count\\": %d}}%s",
                t, dbg.med[0], dbg.med[1], dbg.mad[0], dbg.mad[1],
                dbg.z[0], dbg.z[1], dbg.frozen ? "true" : "false",
                dbg.frozen_windows, dbg.window_count,
                (t == {n_steps - 1}) ? "" : ", ");
    }}
    fprintf(out, "]\\n");
    fclose(out);
    return 0;
}}
""")

            res_run = self._compile_and_run_c(
                c_runner_src,
                PIPELINE_H_DIR,
                ["-Wall", "-Wextra", "-O2"],
                "parity_dbg",
            )
            self.assertEqual(
                res_run.returncode, 0, f"Parity runner execution failed:\n{res_run.stderr}"
            )

            with open(out_json_path, "r", encoding="utf-8") as f:
                c_logs = json.load(f)

        self.assertEqual(len(c_logs), n_steps)

        # 1. Verify warm-up phase separately (safe startup guard + synchronized P^2 evolution)
        for t in range(warmup_windows):
            p, c = py_logs[t], c_logs[t]
            self.assertEqual(p["z"], [0.0, 0.0], f"Python warm-up z non-zero at t={t}")
            self.assertEqual(c["z"], [0.0, 0.0], f"C warm-up z non-zero at t={t}")
            self.assertFalse(p["frozen"], f"Unexpected freeze during warm-up at t={t}")
            self.assertEqual(p["frozen"], c["frozen"], f"Frozen mismatch at t={t}")
            self.assertEqual(p["window_count"], c["window_count"], f"WC mismatch at t={t}")
            for ch in range(2):
                self.assertLess(abs(p["med"][ch] - c["med"][ch]), 1e-3, f"Warmup med ch{ch} t={t}")
                self.assertLess(abs(p["mad"][ch] - c["mad"][ch]), 1e-3, f"Warmup mad ch{ch} t={t}")

        # 2. Verify post-warm-up phase (t >= warmup_windows) across baseline, freeze, timeout, recovery
        max_post_z_diff = 0.0
        for t in range(warmup_windows, n_steps):
            p, c = py_logs[t], c_logs[t]
            self.assertEqual(p["frozen"], c["frozen"], f"Frozen mismatch at t={t}")
            self.assertEqual(
                p["frozen_windows"], c["frozen_windows"], f"frozen_windows mismatch at t={t}"
            )
            self.assertEqual(
                p["window_count"], c["window_count"], f"window_count mismatch at t={t}"
            )
            for ch in range(2):
                dm = abs(p["med"][ch] - c["med"][ch])
                ds = abs(p["mad"][ch] - c["mad"][ch])
                dz = abs(p["z"][ch] - c["z"][ch])
                max_post_z_diff = max(max_post_z_diff, dz)
                self.assertLess(dm, 1e-3, f"Post-warmup med disparity ch{ch} t={t}: {dm}")
                self.assertLess(ds, 1e-3, f"Post-warmup mad disparity ch{ch} t={t}: {ds}")
                self.assertLess(dz, 1e-3, f"Post-warmup z disparity ch{ch} t={t}: {dz}")

        self.assertLess(max_post_z_diff, 1e-3)

    def test_04b_python_vs_c_sliding_block_p2_parity(self):
        """Dump per-step debug states for SlidingBlockP2Normalizer and verify parity (< 1e-3)."""
        mode, gcc_or_reason = detect_host_gcc()
        if mode is None:
            reason = f"Host gcc unavailable for parity runner: {gcc_or_reason}"
            print(f"[SKIP] test_04b_python_vs_c_sliding_block_p2_parity: {reason}")
            self.skipTest(reason)

        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import SlidingBlockP2Normalizer

        np.random.seed(42)
        n_steps = 250
        warmup_windows = 10
        stream_ch0 = 50.0 + np.random.randn(n_steps) * 5.0
        stream_ch1 = 50.0 + np.random.randn(n_steps) * 5.0
        stream_ch0[80:110] += 200.0
        stream_ch1[80:110] += 200.0

        py_norm = SlidingBlockP2Normalizer(
            num_blocks=10,
            block_len=90,
            clamp=False,
            freeze_mode="both",
            outlier_k=5.0,
            max_freeze_sec=15,
            warmup_windows=warmup_windows,
        )
        py_logs = []
        for t in range(n_steps):
            _, dbg = py_norm.update_and_transform_debug(
                [stream_ch0[t], stream_ch1[t]], contact_flag=False
            )
            py_logs.append(dbg)

        with tempfile.TemporaryDirectory(prefix="aura_sbp2_parity_") as tmpdir:
            c_runner_src = os.path.join(tmpdir, "sbp2_parity_runner.c")
            out_json_path = os.path.join(tmpdir, "c_sbp2_debug_output.json")
            c_fopen_path = (
                to_wsl_path(out_json_path)
                if mode == "wsl"
                else out_json_path.replace(os.sep, "/")
            )

            with open(c_runner_src, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"""
#include <stdio.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

int main(void) {{
    SlidingBlockP2Normalizer norm;
    sliding_block_p2_init_ext(&norm, {warmup_windows}, 90, false, 10.0f, 5.0f, 15);

    static const float ch0[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch0)} }};
    static const float ch1[{n_steps}] = {{ {', '.join(f'{v:.6f}f' for v in stream_ch1)} }};

    FILE* out = fopen("{c_fopen_path}", "w");
    if (!out) return 2;
    fprintf(out, "[");
    for (int t = 0; t < {n_steps}; t++) {{
        float z0, z1;
        SlidingBlockP2NormalizerDebug dbg;
        sliding_block_p2_step_debug(&norm, ch0[t], ch1[t], &z0, &z1, false, &dbg);
        fprintf(out,
                "{{\\"t\\": %d, \\"med\\": [%.6f, %.6f], \\"mad\\": [%.6f, %.6f], "
                "\\"z\\": [%.6f, %.6f], \\"frozen\\": %s, \\"frozen_windows\\": %d, \\"window_count\\": %d}}%s",
                t, dbg.med[0], dbg.med[1], dbg.mad[0], dbg.mad[1],
                dbg.z[0], dbg.z[1], dbg.frozen ? "true" : "false",
                dbg.frozen_windows, dbg.window_count,
                (t == {n_steps - 1}) ? "" : ", ");
    }}
    fprintf(out, "]\\n");
    fclose(out);
    return 0;
}}
""")

            res_run = self._compile_and_run_c(
                c_runner_src,
                PIPELINE_H_DIR,
                ["-Wall", "-Wextra", "-O2"],
                "sbp2_parity_dbg",
            )
            self.assertEqual(
                res_run.returncode, 0, f"SlidingBlockP2 Parity runner execution failed:\n{res_run.stderr}"
            )

            with open(out_json_path, "r", encoding="utf-8") as f:
                c_logs = json.load(f)

        self.assertEqual(len(c_logs), n_steps)

        # 1. Warm-up verification
        for t in range(warmup_windows):
            p, c = py_logs[t], c_logs[t]
            self.assertEqual(p["z"], [0.0, 0.0])
            self.assertEqual(c["z"], [0.0, 0.0])
            self.assertFalse(p["frozen"])
            self.assertEqual(p["frozen"], c["frozen"])

        # 2. Post-warm-up verification
        max_post_z_diff = 0.0
        for t in range(warmup_windows, n_steps):
            p, c = py_logs[t], c_logs[t]
            self.assertEqual(p["frozen"], c["frozen"])
            self.assertEqual(p["frozen_windows"], c["frozen_windows"])
            self.assertEqual(p["window_count"], c["window_count"])
            for ch in range(2):
                dm = abs(p["med"][ch] - c["med"][ch])
                ds = abs(p["mad"][ch] - c["mad"][ch])
                dz = abs(p["z"][ch] - c["z"][ch])
                max_post_z_diff = max(max_post_z_diff, dz)
                self.assertLess(dm, 1e-3, f"SBP2 Post-warmup med disparity ch{ch} t={t}: {dm}")
                self.assertLess(ds, 1e-3, f"SBP2 Post-warmup mad disparity ch{ch} t={t}: {ds}")
                self.assertLess(dz, 1e-3, f"SBP2 Post-warmup z disparity ch{ch} t={t}: {dz}")

        self.assertLess(max_post_z_diff, 1e-3)

    def test_05_python_normalizer_timeout_and_outlier_invariants(self):
        """Verify normalizer outlier gate and 30s timeout invariants in Python."""
        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer

        norm = P2Normalizer(
            clamp=False,
            freeze_mode="both",
            outlier_k=5.0,
            max_freeze_sec=30,
            warmup_windows=10,
        )

        # Warmup with 15 steps
        for _ in range(15):
            norm.update_and_transform([100.0, 100.0], contact_flag=False)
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

    def test_06_mad_floor_and_zero_variance_stability(self):
        """Verify continuous MAD_FLOOR=1.0 prevents divide-by-1e-4 blowups on constant streams."""
        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer, FIFONormalizer

        p2 = P2Normalizer(clamp=False, freeze_mode="both", warmup_windows=10)
        fifo = FIFONormalizer(clamp=False, freeze_mode="none", warmup_windows=10)

        for t in range(25):
            zp, dbg_p = p2.update_and_transform_debug([42.0, 42.0], contact_flag=False)
            zf = fifo.update_and_transform([42.0, 42.0], contact_flag=False)
            self.assertTrue(np.all(np.isfinite(zp)))
            self.assertTrue(np.all(np.isfinite(zf)))
            self.assertEqual(dbg_p["mad"], [1.0, 1.0])
            self.assertLess(abs(float(zp[0])), 1e-6)
            self.assertLess(abs(float(zf[0])), 1e-6)

        # Single step jump of +5.0 should yield exactly z = +5.0 (not +50,000.0)
        zp_step = p2.update_and_transform([47.0, 47.0], contact_flag=False)
        zf_step = fifo.update_and_transform([47.0, 47.0], contact_flag=False)
        self.assertAlmostEqual(float(zp_step[0]), 5.0, places=4)
        self.assertAlmostEqual(float(zf_step[0]), 5.0, places=4)

    def test_07_real_seizeit2_afe_ll_and_contact_pause_c_parity(self):
        """Verify Python vs compiled C parity on real SeizeIT2 afe_ll slices + contact_flag pause (>=3 timeouts)."""
        mode, gcc_or_reason = detect_host_gcc()
        if mode is None:
            reason = f"Host gcc unavailable for parity runner: {gcc_or_reason}"
            print(f"[SKIP] test_07_real_seizeit2_afe_ll_and_contact_pause_c_parity: {reason}")
            self.skipTest(reason)

        npz_path = os.path.join(ROOT_DIR, "data_pipeline", "features_out", "seizeit2_72d_bilateral.npz")
        if not os.path.exists(npz_path):
            reason = f"Dataset cache not present at {npz_path}"
            print(f"[SKIP] test_07_real_seizeit2_afe_ll_and_contact_pause_c_parity: {reason}")
            self.skipTest(reason)

        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer

        recs = np.load(npz_path, allow_pickle=True)["recordings_data"].item()
        test_slices = [
            ("sub-002_ses-01_task-szMonitoring_run-01_eeg", recs["sub-002_ses-01_task-szMonitoring_run-01_eeg"]["afe_ll"][:240]),
            ("sub-011_ses-01_task-szMonitoring_run-02_eeg", recs["sub-011_ses-01_task-szMonitoring_run-02_eeg"]["afe_ll"][:240]),
        ]

        warmup_windows = 60
        for rec_idx, (rec_id, afe_slice) in enumerate(test_slices):
            n_steps = len(afe_slice)
            # Forced contact_flag pause over t=75..179 (105 steps) exercises >= 3 consecutive 30s timeouts
            contact_flags = [1 if (75 <= t < 180) else 0 for t in range(n_steps)]

            py_norm = P2Normalizer(
                clamp=False,
                freeze_mode="both",
                outlier_k=5.0,
                max_freeze_sec=30,
                warmup_windows=warmup_windows,
                mad_floor=1.0,
            )
            py_logs = []
            for t in range(n_steps):
                _, dbg = py_norm.update_and_transform_debug(afe_slice[t], contact_flag=bool(contact_flags[t]))
                py_logs.append(dbg)

            with tempfile.TemporaryDirectory(prefix=f"aura_real_parity_{rec_idx}_") as tmpdir:
                c_runner_src = os.path.join(tmpdir, "real_parity_runner.c")
                out_json_path = os.path.join(tmpdir, "c_real_debug_output.json")
                c_fopen_path = (
                    to_wsl_path(out_json_path)
                    if mode == "wsl"
                    else out_json_path.replace(os.sep, "/")
                )
                ch0_c = ", ".join(f"{float(v):.6f}f" for v in afe_slice[:, 0])
                ch1_c = ", ".join(f"{float(v):.6f}f" for v in afe_slice[:, 1])
                flags_c = ", ".join(str(x) for x in contact_flags)

                with open(c_runner_src, "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"""
#include <stdio.h>
#include <stdbool.h>
#include "aura_ad8232_pipeline.h"

int main(void) {{
    StreamingNormalizer norm;
    normalizer_init_streaming(&norm, {warmup_windows});

    static const float ch0[{n_steps}] = {{ {ch0_c} }};
    static const float ch1[{n_steps}] = {{ {ch1_c} }};
    static const int cflags[{n_steps}] = {{ {flags_c} }};

    FILE* out = fopen("{c_fopen_path}", "w");
    if (!out) return 2;
    fprintf(out, "[");
    for (int t = 0; t < {n_steps}; t++) {{
        float z0, z1;
        StreamingNormalizerDebug dbg;
        normalizer_step_streaming_debug(&norm, ch0[t], ch1[t], &z0, &z1, cflags[t] != 0, &dbg);
        fprintf(out,
                "{{\\"med\\": [%.6f, %.6f], \\"mad\\": [%.6f, %.6f], "
                "\\"z\\": [%.6f, %.6f], \\"frozen\\": %s, \\"frozen_windows\\": %d, \\"window_count\\": %d}}%s",
                dbg.med[0], dbg.med[1], dbg.mad[0], dbg.mad[1],
                dbg.z[0], dbg.z[1], dbg.frozen ? "true" : "false",
                dbg.frozen_windows, dbg.window_count,
                (t == {n_steps - 1}) ? "" : ", ");
    }}
    fprintf(out, "]\\n");
    fclose(out);
    return 0;
}}
""")

                res_run = self._compile_and_run_c(
                    c_runner_src,
                    PIPELINE_H_DIR,
                    ["-Wall", "-Wextra", "-O2"],
                    f"real_parity_{rec_idx}",
                )
                self.assertEqual(res_run.returncode, 0, f"C runner failed on {rec_id}:\n{res_run.stderr}")
                with open(out_json_path, "r", encoding="utf-8") as f:
                    c_logs = json.load(f)

            self.assertEqual(len(c_logs), n_steps)
            timeout_resets = 0
            for t in range(n_steps):
                p, c = py_logs[t], c_logs[t]
                if t > 0 and py_logs[t - 1]["frozen_windows"] == 30 and not p["frozen"] and p["frozen_windows"] == 0:
                    timeout_resets += 1
                self.assertEqual(p["frozen"], c["frozen"], f"{rec_id} frozen mismatch at t={t}")
                self.assertEqual(p["frozen_windows"], c["frozen_windows"], f"{rec_id} frozen_windows mismatch at t={t}")
                self.assertEqual(p["window_count"], c["window_count"], f"{rec_id} window_count mismatch at t={t}")
                for ch in range(2):
                    self.assertLess(abs(p["z"][ch] - c["z"][ch]), 1e-3, f"{rec_id} z mismatch ch{ch} t={t}")
                    med_tol = max(1e-3, 1e-4 * abs(p["med"][ch]))
                    mad_tol = max(1e-3, 1e-4 * abs(p["mad"][ch]))
                    self.assertLess(abs(p["med"][ch] - c["med"][ch]), med_tol, f"{rec_id} med ch{ch} t={t}")
                    self.assertLess(abs(p["mad"][ch] - c["mad"][ch]), mad_tol, f"{rec_id} mad ch{ch} t={t}")

            self.assertGreaterEqual(timeout_resets, 3, f"Expected >= 3 timeout resets on {rec_id}, got {timeout_resets}")

    def test_08_scale_dependent_mad_floor_1_vs_1e4(self):
        """Verify MAD_FLOOR=1.0 applies to linear afe_ll while mad_floor=1e-4 preserves log10(LL) resolution."""
        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from ablation_normalizer_tier0 import P2Normalizer, FIFONormalizer

        # 1. Linear afe_ll scale: MAD_FLOOR = 1.0 matches C AURA_NORMALIZER_MAD_FLOOR
        lin_p2 = P2Normalizer(clamp=False, freeze_mode="both", warmup_windows=10, mad_floor=1.0)
        lin_fifo = FIFONormalizer(clamp=False, freeze_mode="none", warmup_windows=10, mad_floor=1.0)
        for _ in range(20):
            _, dbg = lin_p2.update_and_transform_debug([1200.0, 1200.0])
            lin_fifo.update_and_transform([1200.0, 1200.0])
        self.assertEqual(dbg["mad"], [1.0, 1.0])
        z_lin_p2 = lin_p2.update_and_transform([1205.0, 1205.0])
        z_lin_fifo = lin_fifo.update_and_transform([1205.0, 1205.0])
        self.assertAlmostEqual(float(z_lin_p2[0]), 5.0, places=4)
        self.assertAlmostEqual(float(z_lin_fifo[0]), 5.0, places=4)

        # 2. Log-compressed log10(LL) scale: typical baseline spread ~0.02 requires mad_floor=1e-4
        log_p2 = P2Normalizer(clamp=False, freeze_mode="none", warmup_windows=10, mad_floor=1e-4)
        wrong_floor_p2 = P2Normalizer(clamp=False, freeze_mode="none", warmup_windows=10, mad_floor=1.0)
        rng = np.random.RandomState(7)
        base_log_vals = 3.2 + rng.normal(0.0, 0.02, size=40)
        for v in base_log_vals:
            _, dbg_log = log_p2.update_and_transform_debug([v, v])
            _, dbg_wrong = wrong_floor_p2.update_and_transform_debug([v, v])
        self.assertLess(dbg_log["mad"][0], 0.1)
        self.assertEqual(dbg_wrong["mad"][0], 1.0)
        # An ictal +0.5 log10 shift (~3.16x amplitude) is ~25 sigma under 1e-4 floor vs 0.5 under wrong 1.0 floor
        z_good = float(log_p2.update_and_transform([3.7, 3.7])[0])
        z_bad = float(wrong_floor_p2.update_and_transform([3.7, 3.7])[0])
        self.assertGreater(z_good, 10.0)
        self.assertLess(z_bad, 1.0)

    def test_09_compiled_c_evidence_accumulator_and_governors_parity(self):
        """Compile and verify Python vs C parity for EvidenceAccumulatorC, LeakyBucketGovernor, and Q16 governor."""
        mode, gcc_or_reason = detect_host_gcc()
        if mode is None:
            reason = f"Host gcc unavailable for accumulator/governor parity: {gcc_or_reason}"
            print(f"[SKIP] test_09_compiled_c_evidence_accumulator_and_governors_parity: {reason}")
            self.skipTest(reason)

        sys.path.insert(0, os.path.join(ROOT_DIR, "optimization"))
        from evidence_accumulator import EvidenceAccumulator
        from ablation_normalizer_tier0 import LeakyBucketGovernor

        # 1. EvidenceAccumulator sequence exercising decay, detection, refractory, escalation (<15s vs >=15s), clear, re-trigger
        scores = (
            [0.1] * 5 +
            [5.0] * 6 +
            [2.0] * 14 +
            [20.0] * 4 +
            [0.0] * 40 +
            [6.0] * 8
        )
        py_acc = EvidenceAccumulator(
            threshold=15.0,
            decay=0.90,
            drift=0.30,
            window_sec=4.0,
            notification_refractory_sec=60.0,
            escalate_multiplier=1.8,
            clear_threshold=0.5,
        )
        py_acc_steps = []
        for idx, sc in enumerate(scores):
            res = py_acc.update(sc, float(idx))
            py_acc_steps.append(res)

        # 2. Floating-point LeakyBucketGovernor requests (starting >= 4.0s causal time, avoiding t_ms=0 sentinel)
        req_times_sec = [4.0, 5.0, 6.0, 1800.0, 3610.0, 3611.0, 7200.0, 7220.0, 10850.0, 20000.0]
        py_gov = LeakyBucketGovernor(target_far_24h=24.0, capacity=2.0)
        # Align Python last_time to first causal request timestamp (4.0s -> full capacity=2.0 available)
        py_gov_decisions = []
        for rt in req_times_sec:
            if py_gov.last_time == 0.0:
                py_gov.last_time = rt
            py_gov_decisions.append(bool(py_gov.check(rt)))

        with tempfile.TemporaryDirectory(prefix="aura_acc_gov_parity_") as tmpdir:
            c_src = os.path.join(tmpdir, "acc_gov_parity.c")
            out_json = os.path.join(tmpdir, "acc_gov_out.json")
            c_fopen_path = (
                to_wsl_path(out_json)
                if mode == "wsl"
                else out_json.replace(os.sep, "/")
            )
            scores_c = ", ".join(f"{float(s):.6f}f" for s in scores)
            reqs_ms_c = ", ".join(str(int(round(t * 1000.0))) for t in req_times_sec)

            with open(c_src, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"""
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include "aura_ad8232_pipeline.h"

int main(void) {{
    static const float scores[{len(scores)}] = {{ {scores_c} }};
    static const uint32_t reqs_ms[{len(req_times_sec)}] = {{ {reqs_ms_c} }};

    EvidenceAccumulatorC acc;
    evidence_accumulator_init(&acc, 15.0f, 0.90f, 0.30f, 60.0f, 1.8f, 0.5f);

    LeakyBucketGovernor gov;
    leaky_bucket_init(&gov, 24.0f, 2.0f);

    LeakyBucketGovernorQ16 q16_burst;
    leaky_bucket_q16_init(&q16_burst, 24U, 2U);
    bool burst_t0[3];
    burst_t0[0] = leaky_bucket_q16_check_alarm(&q16_burst, 0U);
    burst_t0[1] = leaky_bucket_q16_check_alarm(&q16_burst, 0U);
    burst_t0[2] = leaky_bucket_q16_check_alarm(&q16_burst, 0U);
    bool burst_after_1h = leaky_bucket_q16_check_alarm(&q16_burst, 3600000U);

    LeakyBucketGovernorQ16 q16_tick;
    leaky_bucket_q16_init(&q16_tick, 24U, 2U);
    leaky_bucket_q16_check_alarm(&q16_tick, 0U);
    leaky_bucket_q16_check_alarm(&q16_tick, 0U);
    for (uint32_t sec = 1U; sec < 3600U; sec++) {{
        bool perm = leaky_bucket_q16_check_alarm(&q16_tick, sec * 1000U);
        if (perm) return 3;
    }}
    bool exact_1h_permit = leaky_bucket_q16_check_alarm(&q16_tick, 3600000U);

    FILE* out = fopen("{c_fopen_path}", "w");
    if (!out) return 2;
    fprintf(out, "{{\\n  \\"acc\\": [");
    for (int i = 0; i < {len(scores)}; i++) {{
        bool is_esc = false;
        bool emit = evidence_accumulator_update(&acc, scores[i], (float)i + 4.0f, &is_esc);
        fprintf(out,
                "{{\\"evidence\\": %.6f, \\"in_detection\\": %s, \\"emit\\": %s, \\"esc\\": %s}}%s",
                acc.evidence,
                acc.in_detection ? "true" : "false",
                emit ? "true" : "false",
                is_esc ? "true" : "false",
                (i == {len(scores) - 1}) ? "" : ", ");
    }}
    fprintf(out, "],\\n  \\"gov_float\\": [");
    for (int i = 0; i < {len(req_times_sec)}; i++) {{
        bool p = leaky_bucket_check_alarm(&gov, reqs_ms[i]);
        fprintf(out, "%s%s", p ? "true" : "false", (i == {len(req_times_sec) - 1}) ? "" : ", ");
    }}
    fprintf(out, "],\\n  \\"q16\\": {{");
    fprintf(out,
            "\\"burst_t0\\": [%s, %s, %s], \\"burst_after_1h\\": %s, "
            "\\"exact_1h_permit\\": %s, \\"tokens_after_1h\\": %u, \\"rem_after_1h\\": %u",
            burst_t0[0] ? "true" : "false",
            burst_t0[1] ? "true" : "false",
            burst_t0[2] ? "true" : "false",
            burst_after_1h ? "true" : "false",
            exact_1h_permit ? "true" : "false",
            (unsigned)q16_tick.tokens_q16,
            (unsigned)q16_tick.refill_rem);
    fprintf(out, "}}\\n}}\\n");
    fclose(out);
    return 0;
}}
""")

            res_run = self._compile_and_run_c(
                c_src,
                PIPELINE_H_DIR,
                ["-Wall", "-Wextra", "-O2"],
                "acc_gov_parity",
            )
            self.assertEqual(res_run.returncode, 0, f"acc/gov C runner failed:\n{res_run.stderr}")
            with open(out_json, "r", encoding="utf-8") as f:
                c_out = json.load(f)

        # Verify EvidenceAccumulator parity step-by-step
        c_acc_steps = c_out["acc"]
        self.assertEqual(len(c_acc_steps), len(py_acc_steps))
        for idx, (py_s, c_s) in enumerate(zip(py_acc_steps, c_acc_steps)):
            self.assertAlmostEqual(py_s["evidence"], c_s["evidence"], delta=1e-4, msg=f"Evidence diff step {idx}")
            self.assertEqual(py_s["is_detection"], c_s["in_detection"], f"in_detection mismatch step {idx}")
            self.assertEqual(py_s["emit_notification"], c_s["emit"], f"emit mismatch step {idx}")
            self.assertEqual(py_s["is_escalation"], c_s["esc"], f"escalation mismatch step {idx}")

        # Verify LeakyBucketGovernor (float) parity against Python LeakyBucketGovernor
        self.assertEqual(c_out["gov_float"], py_gov_decisions)

        # Verify Q16 fixed-point governor zero-drift t=0 burst + 3,600 x 1s ticks
        q16 = c_out["q16"]
        self.assertEqual(q16["burst_t0"], [True, True, False])
        self.assertTrue(q16["burst_after_1h"])
        self.assertTrue(q16["exact_1h_permit"])
        self.assertEqual(q16["tokens_after_1h"], 0)
        self.assertEqual(q16["rem_after_1h"], 0)


if __name__ == "__main__":
    unittest.main()
