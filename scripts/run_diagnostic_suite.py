#!/usr/bin/env python3
"""Portable CPU Diagnostic Runner for TLA-Verify v0.1 (3 Blind Suite Clips @ 1x RT & 7:1).

Adapted from `step3_eval_tla_verify_blind.py` with zero hardcoded drive paths and zero threshold
overrides. Accepts `--data-dir` and `--out-json`, runs all 3 blind control clips at both `1x RT`
(`30.0 fps`) and `7:1` (`4.2857 fps`) on CPU, optionally evaluates historical 4-cue analog corridors
when `corridors/*.csv` are present (unless `--skip-corridors` is passed), and verifies exact
numerical parity against `expected/sensor2_tla_verify_blind.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_EXPECTED_JSON = REPO_ROOT / "expected" / "sensor2_tla_verify_blind.json"
VERIFIER_PATH = REPO_ROOT / "src" / "tla_verify.py"


def load_tla_verify():
    spec = importlib.util.spec_from_file_location("tla_verify_v0_1", VERIFIER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load verifier module from {VERIFIER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tla_verify_v0_1"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_roi_masks_dict(rois_gt: dict[str, Any], canvas_w: int, canvas_h: int) -> dict[str, np.ndarray]:
    """Exact 4K -> 832x480 inner 70% canvas projection matching `step3_eval_tla_verify_blind.py`."""
    y0, y1 = int(round(0.15 * canvas_h)), int(round(0.85 * canvas_h))
    x0, x1 = int(round(0.15 * canvas_w)), int(round(0.85 * canvas_w))
    rh, rw = y1 - y0, x1 - x0

    def _mask(box_4k: list[int]) -> np.ndarray:
        bx0 = max(0, min(rw, int(round(box_4k[0] * canvas_w / 3840.0)) - x0))
        by0 = max(0, min(rh, int(round(box_4k[1] * canvas_h / 2160.0)) - y0))
        bx1 = max(0, min(rw, int(round(box_4k[2] * canvas_w / 3840.0)) - x0))
        by1 = max(0, min(rh, int(round(box_4k[3] * canvas_h / 2160.0)) - y0))
        m = np.zeros((rh, rw), dtype=bool)
        m[by0:by1, bx0:bx1] = True
        return m

    out = {}
    for k in ("roi_erased_graphite", "roi_ink_anchor", "roi_real_mark", "roi_static_bg"):
        if k in rois_gt and isinstance(rois_gt[k], dict) and "bbox_xyxy_4k" in rois_gt[k]:
            out[k] = _mask(rois_gt[k]["bbox_xyxy_4k"])
    return out


def select_peak_erasure_cycle(
    cycles: list[dict[str, Any]],
    roi_key: str = "roi_erased_graphite",
    min_pre_px: int = 15,
) -> dict[str, Any] | None:
    cands = [
        c for c in cycles
        if c["rois"].get(roi_key, {}).get("n_pre_px_006", 0) >= min_pre_px
        and c["rois"][roi_key]["unexplained_loss_006"] is not None
    ]
    if not cands:
        return None
    return max(cands, key=lambda c: c["rois"][roi_key]["unexplained_loss_006"])


def map_clip3_beats(cycles: list[dict[str, Any]], beat_reveals: dict[str, Any], stride: int) -> dict[str, Any]:
    """Attribute untouched auto-detected cycles in Clip 3 to Beats 2, 3, and 4 by frame overlap."""
    b2_a, b2_b = beat_reveals["beat2_air_draw_active_frames"]
    b3_a, b3_b = beat_reveals["beat3_real_mark_active_frames"]
    b4_a, b4_b = beat_reveals["beat4_erasure_active_frames"]

    def match_cycles(fa: int, fb: int) -> list[dict[str, Any]]:
        matched = []
        for c in cycles:
            ca = c["occ_start_frame"] * stride
            cb = c["post_clean_frame"] * stride
            ov = min(cb, fb) - max(ca, fa)
            if ov > 0:
                matched.append(c)
        return matched

    b2_cycs = match_cycles(b2_a, b2_b)
    b3_cycs = match_cycles(b3_a, b3_b)
    b4_cycs = match_cycles(b4_a, b4_b)

    def pick_primary(cycs: list[dict[str, Any]], mode: str) -> dict[str, Any] | None:
        if not cycs:
            return None
        if mode == "erasure":
            return (
                select_peak_erasure_cycle(cycs, "roi_erased_graphite", min_pre_px=10)
                or max(cycs, key=lambda c: c["post_clean_frame"] - c["occ_start_frame"])
            )
        if mode == "real_mark":
            return max(cycs, key=lambda c: c.get("net_accretion", 0.0))
        return max(cycs, key=lambda c: c["post_clean_frame"] - c["occ_start_frame"])

    return {
        "beat2_air_draw": {
            "n_cycles": len(b2_cycs),
            "primary_cycle": pick_primary(b2_cycs, "air_draw"),
            "all_cycles": b2_cycs,
        },
        "beat3_real_ink": {
            "n_cycles": len(b3_cycs),
            "primary_cycle": pick_primary(b3_cycs, "real_mark"),
            "all_cycles": b3_cycs,
        },
        "beat4_erasure": {
            "n_cycles": len(b4_cycs),
            "primary_cycle": pick_primary(b4_cycs, "erasure"),
            "all_cycles": b4_cycs,
        },
    }


def compare_against_expected(
    actual: dict[str, Any],
    expected: dict[str, Any],
    include_corridors: bool,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Recursively compare deterministic metrics against frozen `expected/sensor2_tla_verify_blind.json`."""
    stats = {
        "numeric_fields_compared": 0,
        "exact_zero_diff_count": 0,
        "within_atol_nonzero_count": 0,
        "non_numeric_fields_compared": 0,
        "max_abs_diff": 0.0,
        "max_abs_diff_path": None,
        "mismatches": [],
    }

    def _walk(a: Any, e: Any, path: str) -> None:
        if isinstance(e, dict):
            if not isinstance(a, dict):
                stats["mismatches"].append(f"{path}: expected dict, got {type(a).__name__}")
                return
            for k, ev in e.items():
                if not include_corridors and k == "corridor_eval":
                    continue
                if k not in a:
                    stats["mismatches"].append(f"{path}.{k}: missing key in actual")
                    continue
                _walk(a[k], ev, f"{path}.{k}")
        elif isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                al = len(a) if isinstance(a, list) else type(a).__name__
                stats["mismatches"].append(f"{path}: list length mismatch actual={al} vs expected={len(e)}")
                return
            for idx, (av, ev) in enumerate(zip(a, e)):
                _walk(av, ev, f"{path}[{idx}]")
        elif isinstance(e, bool) or e is None or isinstance(e, str):
            stats["non_numeric_fields_compared"] += 1
            if a != e:
                stats["mismatches"].append(f"{path}: actual={a!r} != expected={e!r}")
        elif isinstance(e, (int, float)):
            if isinstance(a, bool) or not isinstance(a, (int, float)):
                stats["mismatches"].append(f"{path}: expected numeric {e!r}, got {a!r}")
                return
            stats["numeric_fields_compared"] += 1
            af, ef = float(a), float(e)
            if math.isnan(ef) and math.isnan(af):
                stats["exact_zero_diff_count"] += 1
                return
            diff = abs(af - ef)
            if diff > stats["max_abs_diff"]:
                stats["max_abs_diff"] = diff
                stats["max_abs_diff_path"] = path
            if diff == 0.0:
                stats["exact_zero_diff_count"] += 1
            elif diff <= atol:
                stats["within_atol_nonzero_count"] += 1
            else:
                stats["mismatches"].append(f"{path}: |{af} - {ef}| = {diff:.3e} > atol={atol:.1e}")

    keys_to_check = ["schema_version", "frozen_thresholds", "clips"]
    if include_corridors:
        keys_to_check.insert(2, "analog_reference_corridors")

    for top_k in keys_to_check:
        _walk(actual.get(top_k), expected.get(top_k), top_k)

    stats["passed"] = len(stats["mismatches"]) == 0
    return stats


def resolve_clip_path(data_dir: Path, raw_cfr_path: str) -> Path:
    p = Path(raw_cfr_path)
    if not p.is_absolute():
        cand = data_dir / p
        if cand.exists():
            return cand
    cand_clips = data_dir / "clips" / p.name
    if cand_clips.exists():
        return cand_clips
    raise FileNotFoundError(f"Clip media not found under {data_dir}: {raw_cfr_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the TLA-Verify v0.1 3-clip blind diagnostic suite on CPU (1x RT & 7:1)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to staged data directory containing clips/, ground_truth/suite_gt.json, and optional corridors/.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Path to write output JSON receipt.",
    )
    parser.add_argument(
        "--expected-json",
        type=Path,
        default=DEFAULT_EXPECTED_JSON,
        help="Path to frozen expected reference JSON for numerical parity check.",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Skip comparison against expected/sensor2_tla_verify_blind.json.",
    )
    parser.add_argument(
        "--skip-corridors",
        action="store_true",
        help="Skip optional historical 4-cue analog corridor scoring.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Absolute floating-point tolerance for reference parity check (default: 1e-6).",
    )
    parser.add_argument(
        "--trace-memory",
        action="store_true",
        help="Enable Python tracemalloc heap profiling (adds allocation-tracking overhead).",
    )
    args = parser.parse_args()

    if args.trace_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    data_dir = args.data_dir.resolve()
    gt_path = data_dir / "ground_truth" / "suite_gt.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground-truth manifest not found: {gt_path}")

    mod = load_tla_verify()
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    audit2c_csv = data_dir / "corridors" / "audit_2c_analog60_4cues.csv"
    era1_csv = data_dir / "corridors" / "era1_real_r0_20_4cues.csv"
    refs: dict[str, Any] | None = None
    if not args.skip_corridors and audit2c_csv.exists() and era1_csv.exists():
        refs = mod.fit_analog_corridors(audit2c_csv, era1_csv)
        print("[TLA-Verify v0.1] Loaded optional 4-cue analog reference corridors (60 Audit2C + 20 Era1 R0).", flush=True)
    else:
        print("[TLA-Verify v0.1] Running standalone mark-conservation evaluation (corridor scoring skipped).", flush=True)

    clips_out: dict[str, Any] = {}
    clip_timings: dict[str, float] = {}

    for cname, cgt in gt["clips"].items():
        tc0 = time.perf_counter()
        mp4_path = resolve_clip_path(data_dir, cgt["cfr_path"])
        print(f"\n[TLA-Verify v0.1] Decoding & evaluating {cname} ({mp4_path.name})...", flush=True)

        frames_rt = mod.decode_canvas_frames(mp4_path, mod.CANVAS_W, mod.CANVAS_H)
        frames_7 = frames_rt[::7]
        roi_masks = make_roi_masks_dict(cgt["rois"], mod.CANVAS_W, mod.CANVAS_H)

        res_1x = mod.extract_remediated_4cues(frames_rt, fps=30.0, roi_masks=roi_masks)
        if refs is not None:
            res_1x["corridor_eval"] = mod.eval_corridors(res_1x["cues_4"], refs)

        res_7 = mod.extract_remediated_4cues(frames_7, fps=30.0 / 7.0, roi_masks=roi_masks)
        if refs is not None:
            res_7["corridor_eval"] = mod.eval_corridors(res_7["cues_4"], refs)

        if cname == "clip2_genuine_erasure":
            res_1x["active_erasure_cycle"] = select_peak_erasure_cycle(res_1x["cycles"], "roi_erased_graphite", min_pre_px=15)
            res_7["active_erasure_cycle"] = select_peak_erasure_cycle(res_7["cycles"], "roi_erased_graphite", min_pre_px=15)
        elif cname == "clip3_take3_combined":
            res_1x["per_beat_attribution"] = map_clip3_beats(res_1x["cycles"], cgt["canonical_beat_reveals"], stride=1)
            res_7["per_beat_attribution"] = map_clip3_beats(res_7["cycles"], cgt["canonical_beat_reveals"], stride=7)

        clips_out[cname] = {
            "native_1x_rt": res_1x,
            "subsampled_7to1": res_7,
        }
        clip_dt = round(time.perf_counter() - tc0, 2)
        clip_timings[cname] = clip_dt
        print(
            f"  [1x RT] cycles={res_1x['verified_occlusion_event_count']} cues4={res_1x['cues_4']} g006={res_1x['graphite_006_whole_roi']}",
            flush=True,
        )
        print(
            f"  [7:1  ] cycles={res_7['verified_occlusion_event_count']} cues4={res_7['cues_4']} g006={res_7['graphite_006_whole_roi']}",
            flush=True,
        )
        print(f"  [Time ] {cname}: {clip_dt:.2f}s", flush=True)

    total_dt = round(time.perf_counter() - t0, 2)
    py_peak_bytes: int | None = None
    if args.trace_memory:
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    out: dict[str, Any] = {
        "schema_version": "take3_blind_suite_sensor2_tla_verify_v1",
        "candidate_script": "src/tla_verify.py",
        "frozen_thresholds": {
            "INK_DARK_THR": mod.PatchedDenseStreamOcclusionExtractor.INK_DARK_THR,
            "INK_RET_THR": mod.PatchedDenseStreamOcclusionExtractor.INK_RET_THR,
            "INK_REV_THR": mod.PatchedDenseStreamOcclusionExtractor.INK_REV_THR,
            "GRAPHITE_DARK_THR": mod.PatchedDenseStreamOcclusionExtractor.GRAPHITE_DARK_THR,
            "GRAPHITE_RET_THR": mod.PatchedDenseStreamOcclusionExtractor.GRAPHITE_RET_THR,
            "GRAPHITE_REV_THR": mod.PatchedDenseStreamOcclusionExtractor.GRAPHITE_REV_THR,
        },
    }
    if refs is not None:
        out["analog_reference_corridors"] = {
            k: {
                "n_analog": v["n_analog"],
                "tau10_quantile": v["tau10_quantile"],
                "tau05_quantile": v["tau05_quantile"],
                "tau10_mahal": v["tau10_mahal"],
                "tau05_mahal": v["tau05_mahal"],
                "corridor_bounds_q05_q95": v["corridor_bounds_q05_q95"],
            }
            for k, v in refs.items()
        }
    out["clips"] = clips_out
    out["total_elapsed_sec"] = total_dt

    if args.out_json is not None:
        out_json_path = args.out_json.resolve()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n[TLA-Verify v0.1] Wrote output receipt: {out_json_path}", flush=True)

    mem_note = (
        f" | Python tracemalloc peak: {py_peak_bytes / (1024 * 1024):.2f} MiB"
        if py_peak_bytes is not None
        else ""
    )
    print(
        f"[TLA-Verify v0.1] Timings (s): {clip_timings} | Total: {total_dt:.2f}s{mem_note}",
        flush=True,
    )

    if not args.no_compare:
        exp_path = args.expected_json.resolve()
        if not exp_path.exists():
            raise FileNotFoundError(f"Expected reference JSON not found: {exp_path}")
        expected = json.loads(exp_path.read_text(encoding="utf-8"))
        cmp_stats = compare_against_expected(
            actual=out,
            expected=expected,
            include_corridors=(refs is not None),
            atol=args.atol,
        )
        print(
            f"[TLA-Verify v0.1] Parity vs {exp_path.name}: "
            f" verdict={'PASS' if cmp_stats['passed'] else 'FAIL'} | "
            f"numeric_fields={cmp_stats['numeric_fields_compared']} "
            f"(exact_zero_diff={cmp_stats['exact_zero_diff_count']}, "
            f"within_atol={cmp_stats['within_atol_nonzero_count']}) | "
            f"non_numeric_fields={cmp_stats['non_numeric_fields_compared']} | "
            f"max_abs_diff={cmp_stats['max_abs_diff']:.3e} (at {cmp_stats['max_abs_diff_path']})",
            flush=True,
        )
        if not cmp_stats["passed"]:
            for m in cmp_stats["mismatches"][:25]:
                print(f"  MISMATCH: {m}", file=sys.stderr, flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
