#!/usr/bin/env python3
"""Build script for the Inkling-2-Small SM121 (GB10) Megakernel Suite.

Compiles:
  - mega_nvfp4_moe.cu
  - mega_mxfp8_moe.cu
  - mega_dense_router.cu
  - mega_layer_glue.cu
  - mega_markov_draft.cu
into `patches/spark_megakernel_sm121.so` (or `--out <path>`) using:
  /usr/local/cuda/bin/nvcc -arch=sm_121a -O3 -Xptxas -v --shared -Xcompiler -fPIC -std=c++17

NOTE: Deliberately omits `--use_fast_math` so NVFP4 / MXFP8 / capped-SwiGLU / logsigmoid
      numerics remain exact and IEEE-compliant where required.

Usage:
  python3 build_megakernel.py
  python3 build_megakernel.py --out /path/to/spark_megakernel_sm121.so --dump-sass
  python3 build_megakernel.py --check-only
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_OUT = REPO_ROOT / "patches" / "spark_megakernel_sm121.so"
DEFAULT_NVCC = "/usr/local/cuda/bin/nvcc"
DEFAULT_CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump"
MAX_SMEM_BYTES = 101376  # GB10 / SM121 per-block opt-in shared memory limit (99 KB)

SOURCES = (
    "mega_nvfp4_moe.cu",
    "mega_mxfp8_moe.cu",
    "mega_dense_router.cu",
    "mega_layer_glue.cu",
    "mega_markov_draft.cu",
)

EXPECTED_SYMBOLS = (
    "mega_nvfp4_moe_workspace_bytes",
    "mega_mxfp8_moe_workspace_bytes",
    "mega_router_workspace_bytes",
    "mega_layer_glue_workspace_bytes",
    "mega_nvfp4_moe_phase1",
    "mega_nvfp4_moe_phase2",
    "mega_mxfp8_moe_fused",
    "mega_p12_linear",
    "mega_router_topk",
    "mega_post_attn_glue",
    "mega_post_moe_glue",
    "mega_markov_rnn_step",
    "mega_markov_fold_logits",
    "mega_draft_kv_mix_norm",
    "mega_draft_kv_rope_nvfp4_store",
)


@dataclass
class KernelStats:
    name: str
    arch: str = ""
    registers: int = 0
    barriers: int = 0
    smem_bytes: int = 0
    cmem_bytes: int = 0
    stack_frame: int = 0
    spill_stores: int = 0
    spill_loads: int = 0

    @property
    def total_spill_bytes(self) -> int:
        return self.stack_frame + self.spill_stores + self.spill_loads


_RE_COMPILING = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_PROPS_FOR = re.compile(r"Function properties for (\S+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_USED = re.compile(
    r"Used\s+(\d+)\s+registers"
    r"(?:,\s+used\s+(\d+)\s+barriers)?"
    r"(?:,\s+(\d+)\s+bytes smem)?"
    r"(?:,\s+(\d+)\s+bytes cmem\[0\])?"
)


def parse_ptxas_output(text: str) -> list[KernelStats]:
    """Parse `nvcc -Xptxas -v` stderr/stdout into per-kernel resource statistics."""
    stats_by_name: dict[str, KernelStats] = {}
    order: list[str] = []
    current: KernelStats | None = None

    def get_or_create(name: str, arch: str = "") -> KernelStats:
        if name not in stats_by_name:
            stats_by_name[name] = KernelStats(name=name, arch=arch)
            order.append(name)
        elif arch and not stats_by_name[name].arch:
            stats_by_name[name].arch = arch
        return stats_by_name[name]

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m = _RE_COMPILING.search(line)
        if m:
            current = get_or_create(m.group(1), m.group(2))
            continue

        m = _RE_PROPS_FOR.search(line)
        if m:
            current = get_or_create(m.group(1))
            continue

        m = _RE_SPILLS.search(line)
        if m and current is not None:
            current.stack_frame = max(current.stack_frame, int(m.group(1)))
            current.spill_stores = max(current.spill_stores, int(m.group(2)))
            current.spill_loads = max(current.spill_loads, int(m.group(3)))
            continue

        m = _RE_USED.search(line)
        if m and current is not None:
            current.registers = int(m.group(1))
            if m.group(2) is not None:
                current.barriers = int(m.group(2))
            if m.group(3) is not None:
                current.smem_bytes = int(m.group(3))
            if m.group(4) is not None:
                current.cmem_bytes = int(m.group(4))
            continue

    return [stats_by_name[n] for n in order]


def demangle_names(names: list[str]) -> dict[str, str]:
    """Demangle C++ symbol names using c++filt if available."""
    cxxfilt = shutil.which("c++filt")
    if not cxxfilt or not names:
        return {n: n for n in names}
    try:
        proc = subprocess.run(
            [cxxfilt],
            input="\n".join(names) + "\n",
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            if len(lines) == len(names):
                return dict(zip(names, lines))
    except OSError:
        pass
    return {n: n for n in names}


def format_stats_table(stats: list[KernelStats]) -> str:
    if not stats:
        return "(no ptxas kernel statistics parsed)"
    demangled = demangle_names([s.name for s in stats])
    lines = [
        f"{'Kernel':<52} {'Regs':>5} {'Bar':>4} {'SMEM(B)':>9} {'Stack':>6} {'SpSt':>6} {'SpLd':>6}",
        "-" * 95,
    ]
    for s in stats:
        label = demangled.get(s.name, s.name)
        if "(" in label:
            label = label.split("(", 1)[0]
        if len(label) > 51:
            label = "..." + label[-48:]
        lines.append(
            f"{label:<52} {s.registers:>5d} {s.barriers:>4d} {s.smem_bytes:>9d} "
            f"{s.stack_frame:>6d} {s.spill_stores:>6d} {s.spill_loads:>6d}"
        )
    return "\n".join(lines)


def check_ptxas_constraints(stats: list[KernelStats], max_smem: int = MAX_SMEM_BYTES) -> list[str]:
    """Return a list of constraint violations (0 spill bytes, SMEM <= max_smem)."""
    violations: list[str] = []
    if not stats:
        violations.append("ptxas reported 0 compiled kernels (unexpected empty build)")
        return violations
    demangled = demangle_names([s.name for s in stats])
    for s in stats:
        short = demangled.get(s.name, s.name).split("(", 1)[0]
        if s.total_spill_bytes > 0:
            violations.append(
                f"{short}: non-zero spill/stack "
                f"(stack={s.stack_frame}B, spill_stores={s.spill_stores}B, spill_loads={s.spill_loads}B)"
            )
        if s.smem_bytes > max_smem:
            violations.append(f"{short}: static SMEM {s.smem_bytes}B > limit {max_smem}B")
    return violations


def check_exported_symbols(so_path: Path) -> list[str]:
    """Verify all expected C ABI symbols are exported by the compiled shared library."""
    nm = shutil.which("nm")
    if not nm:
        return []
    proc = subprocess.run([nm, "-D", "--defined-only", str(so_path)], text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        return [f"nm -D failed ({proc.returncode}): {proc.stderr.strip()}"]
    defined = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            defined.add(parts[2])
    return [sym for sym in EXPECTED_SYMBOLS if sym not in defined]


_SASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("e2m1 (FP4 convert)", re.compile(r"E2M1", re.IGNORECASE)),
    ("e4m3 (FP8 convert)", re.compile(r"E4M3", re.IGNORECASE)),
    ("LDG.E.128 (128-bit vector load)", re.compile(r"\bLDG\.E(?:\.[A-Z0-9_]+)*\.128\b")),
    ("TANH (hardware MUFU.TANH)", re.compile(r"\b(?:MUFU\.)?TANH\b")),
    ("HFMA2 (FP16x2 FMA)", re.compile(r"\bHFMA2\b")),
    ("FFMA (FP32 FMA)", re.compile(r"\bFFMA\b")),
    ("SHFL (warp shuffle)", re.compile(r"\bSHFL\b")),
    ("STG (global store)", re.compile(r"\bSTG(?:\.[A-Z0-9_]+)*\b")),
    ("ATOM (atomic op)", re.compile(r"\bATOM[A-Z0-9_.]*\b")),
)


def dump_sass_summary(so_path: Path, cuobjdump: str, sass_out: Path | None = None) -> int:
    """Run cuobjdump --dump-sass and print a summary of SM121 hardware instructions."""
    if not os.path.isfile(cuobjdump):
        found = shutil.which("cuobjdump")
        if not found:
            print("[build_megakernel] ERROR: cuobjdump not found", file=sys.stderr)
            return 1
        cuobjdump = found

    proc = subprocess.run(
        [cuobjdump, "--dump-sass", str(so_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"[build_megakernel] cuobjdump failed ({proc.returncode}): {proc.stderr}", file=sys.stderr)
        return proc.returncode

    sass = proc.stdout
    if sass_out is not None:
        sass_out.write_text(sass)
        print(f"[build_megakernel] Wrote raw SASS ({len(sass):,} bytes) to {sass_out}")

    # Split per function block for fine-grained breakdown.
    func_re = re.compile(r"Function\s*:\s*(\S+)")
    per_func: list[tuple[str, dict[str, int], int]] = []
    totals: dict[str, int] = {label: 0 for label, _ in _SASS_PATTERNS}
    total_insns = 0

    cur_name: str | None = None
    cur_counts: dict[str, int] = {}
    cur_insns = 0

    def flush() -> None:
        if cur_name is not None:
            per_func.append((cur_name, cur_counts, cur_insns))

    for line in sass.splitlines():
        m = func_re.search(line)
        if m:
            flush()
            cur_name = m.group(1)
            cur_counts = {label: 0 for label, _ in _SASS_PATTERNS}
            cur_insns = 0
            continue
        if cur_name is None:
            continue
        # SASS instruction lines carry a hex offset comment like /*0010*/
        if "/*" in line and "*/" in line:
            cur_insns += 1
            total_insns += 1
            for label, pat in _SASS_PATTERNS:
                if pat.search(line):
                    cur_counts[label] += 1
                    totals[label] += 1
    flush()

    print("\n=== SM121 SASS Instruction Summary ===")
    print(f"Total SASS instructions across {len(per_func)} functions: {total_insns:,}")
    for label, _ in _SASS_PATTERNS:
        print(f"  {label:<34}: {totals[label]:>7d}")

    demangled = demangle_names([name for name, _, _ in per_func])
    print("\nPer-kernel SASS highlights:")
    print(
        f"{'Kernel':<44} {'Insns':>6} {'e2m1':>5} {'e4m3':>5} "
        f"{'LDG128':>6} {'TANH':>5} {'HFMA2':>6} {'SHFL':>5}"
    )
    print("-" * 88)
    for name, counts, insns in per_func:
        short = demangled.get(name, name).split("(", 1)[0]
        if len(short) > 43:
            short = "..." + short[-40:]
        print(
            f"{short:<44} {insns:>6d} "
            f"{counts['e2m1 (FP4 convert)']:>5d} "
            f"{counts['e4m3 (FP8 convert)']:>5d} "
            f"{counts['LDG.E.128 (128-bit vector load)']:>6d} "
            f"{counts['TANH (hardware MUFU.TANH)']:>5d} "
            f"{counts['HFMA2 (FP16x2 FMA)']:>6d} "
            f"{counts['SHFL (warp shuffle)']:>5d}"
        )
    return 0


def resolve_nvcc(nvcc_arg: str) -> str:
    if os.path.isfile(nvcc_arg):
        return nvcc_arg
    found = shutil.which("nvcc")
    if found:
        return found
    raise FileNotFoundError(f"nvcc not found at {nvcc_arg!r} or in PATH")


def build_command(nvcc: str, arch: str, src_paths: list[Path], out_path: Path) -> list[str]:
    # Exact required flags; deliberately NO --use_fast_math.
    # Use -gencode arch=compute_121a,code=sm_121a so CUDA 13.0 does not emit a non-a compute_121 pass
    # (which rejects sm_121a PTX cvt.*.e2m1x2 instructions).
    compute_arch = arch.replace("sm_", "compute_", 1) if arch.startswith("sm_") else arch
    return [
        nvcc,
        "-gencode",
        f"arch={compute_arch},code={arch}",
        "-O3",
        "-Xptxas",
        "-v",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-std=c++17",
        f"-I{HERE}",
        *[str(p) for p in src_paths],
        "-o",
        str(out_path),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the Inkling-2-Small SM121 (GB10) Megakernel Suite shared library."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output .so path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--arch",
        default="sm_121a",
        help="CUDA target architecture passed to nvcc -arch=... (default: sm_121a)",
    )
    parser.add_argument(
        "--nvcc",
        default=DEFAULT_NVCC,
        help=f"Path to nvcc binary (default: {DEFAULT_NVCC})",
    )
    parser.add_argument(
        "--cuobjdump",
        default=DEFAULT_CUOBJDUMP,
        help=f"Path to cuobjdump binary (default: {DEFAULT_CUOBJDUMP})",
    )
    parser.add_argument(
        "--dump-sass",
        action="store_true",
        help="Run cuobjdump --dump-sass on the built .so and print SM121 instruction summary",
    )
    parser.add_argument(
        "--sass-out",
        type=Path,
        default=None,
        help="Optional path to save full cuobjdump --dump-sass output (implies --dump-sass)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Compile to a temporary .so and verify ptxas reports 0 spill bytes and "
            f"SMEM <= {MAX_SMEM_BYTES} bytes (does not overwrite --out)"
        ),
    )
    parser.add_argument(
        "--max-smem",
        type=int,
        default=MAX_SMEM_BYTES,
        help=f"Maximum allowed static SMEM bytes per kernel for --check-only (default: {MAX_SMEM_BYTES})",
    )
    args = parser.parse_args(argv)
    if args.sass_out is not None:
        args.dump_sass = True

    src_paths = [HERE / name for name in SOURCES]
    missing_src = [str(p) for p in src_paths if not p.is_file()]
    if missing_src:
        print(f"[build_megakernel] ERROR: missing CUDA source files: {', '.join(missing_src)}", file=sys.stderr)
        return 1

    try:
        nvcc = resolve_nvcc(args.nvcc)
    except FileNotFoundError as exc:
        print(f"[build_megakernel] ERROR: {exc}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="mega_sm121_build_") as tmpdir:
        tmp_so = Path(tmpdir) / "spark_megakernel_sm121.so"
        cmd = build_command(nvcc, args.arch, src_paths, tmp_so)
        assert "--use_fast_math" not in cmd and "-use_fast_math" not in cmd
        print("[build_megakernel] Running:", " ".join(cmd))

        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            print(combined, file=sys.stderr)
            print(f"[build_megakernel] ERROR: nvcc failed with exit code {proc.returncode}", file=sys.stderr)
            return proc.returncode

        stats = parse_ptxas_output(combined)
        print("\n=== ptxas Resource Report ===")
        print(format_stats_table(stats))

        violations = check_ptxas_constraints(stats, max_smem=args.max_smem)
        missing_syms = check_exported_symbols(tmp_so)
        if missing_syms:
            violations.append(f"missing exported C ABI symbols: {', '.join(missing_syms)}")

        if args.dump_sass:
            rc = dump_sass_summary(tmp_so, args.cuobjdump, sass_out=args.sass_out)
            if rc != 0:
                return rc

        if violations:
            print("\n[build_megakernel] CONSTRAINT CHECK FAILED:", file=sys.stderr)
            for v in violations:
                print(f"  - {v}", file=sys.stderr)
            if args.check_only:
                return 1
            print("[build_megakernel] WARNING: proceeding to write .so despite check warnings", file=sys.stderr)
        else:
            print(
                f"\n[build_megakernel] PASS: {len(stats)} kernels checked — "
                f"0 spill bytes, all SMEM <= {args.max_smem} B, all {len(EXPECTED_SYMBOLS)} C ABI symbols exported."
            )

        if args.check_only:
            print("[build_megakernel] --check-only complete (output not written).")
            return 0

        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        staged = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        shutil.copy2(tmp_so, staged)
        os.replace(staged, out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"[build_megakernel] Built {out_path} ({size_kb:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
