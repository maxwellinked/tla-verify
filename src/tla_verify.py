#!/usr/bin/env python3
"""TLA-Verify v0.1 — Standalone Deterministic Mark-Conservation & 4-Cue Corridor Verifier.

Decoupled, path-free CPU diagnostic release derived from frozen `tla_verify_candidate.py`
(SHA-256 `58e5661dcc48119f69ea3eb110d6092b42b7774afc4257b7e484af6553589460`) with zero
hardcoded drive paths and zero algorithmic or threshold changes:

  1. Patched `is_frame_clean_stationary` clean-paper gate:
     - Requires BOTH low inter-frame motion (`step_motion < 0.010`, `motion_or_rb_frac < 0.015`)
       AND verified absence of:
         (a) illumination-invariant paper-relative skin (`paper_relative_skin_mask`, compensating
             automatically for both LED white and warm incandescent paper),
         (b) localized broad cast-shadow depressions in the flat-field paper envelope relative to
             the clean sheet baseline (`env_res < -26`, ignoring global lighting shifts > 35% with no skin),
         (c) newly appeared thick opaque foreign objects (pen barrel/sleeve: 9x9 opened dark blob
             confirmed by local envelope depression `env_res < -14`, preventing false triggers on
             flat drawn ink strokes).
     - Adds hysteresis clean-exit thresholds while `in_occlusion` plus fps-aware occlusion timeout
       (`max(48, round(60 * fps))`) and clean-entry/exit buffering (`clean_buf_len`, `exit_settle_req`)
       so paused mid-air hands at 1x RT (30 fps) or 7:1 (4.29 fps) never register as clean paper
       and never contaminate `pre_occ_norm`.
     - Excludes foreign/occluded pixels from motion-to-accretion window ink accumulation so
       hovering hands/pens cannot fabricate fake ink accretion efficiency.
  2. Dual-threshold mark conservation (ink + graphite-sensitive):
     - Retains canonical ink threshold (`dark > 0.20`, `retained > 0.14`, `reverted < 0.08`) for
       exact backwards compatibility with historical 4-cue analog corridors.
     - Adds graphite-sensitive darkness threshold (`dark > 0.06`, `retained > 0.04`, `reverted < 0.025`)
       across both whole occluded union and optional diagnostic ROIs so faint graphite removal is
       cleanly flagged rather than masked out.
  3. Inlined deterministic inner-ROI Sauvola + 256-LUT Zhang-Suen skeleton forward-persistence
     helpers so no external repository path is required.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import GroupKFold

CANVAS_W, CANVAS_H = 832, 480
ROI_Y0_FRAC = 0.15
ROI_Y1_FRAC = 0.85
ROI_X0_FRAC = 0.15
ROI_X1_FRAC = 0.85

SAUVOLA_WINDOW = 31
SAUVOLA_K = 0.20
SAUVOLA_R = 128.0
MIN_COMPONENT_PX = 4
DILATION_TOLERANCE_PX = 3

MORPH_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
MORPH_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_KERN_POW2 = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.uint8)
_DILATE_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (2 * DILATION_TOLERANCE_PX + 1, 2 * DILATION_TOLERANCE_PX + 1)
)

CUES_4 = [
    "l3_forward_persistence_all20_ungated",
    "l3_pre_occlusion_mark_retention_rate",
    "l3_occlusion_unexplained_loss_rate",
    "l3_motion_to_accretion_efficiency",
]


# ---------------------------------------------------------------------------
# Inlined Layer 3 Deterministic Inner-ROI Sauvola & Zhang-Suen Helpers
# ---------------------------------------------------------------------------
def _build_zhang_suen_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact 256-entry boolean deletion lookup tables for Zhang & Suen (1984)."""
    lut1 = np.zeros(256, dtype=bool)
    lut2 = np.zeros(256, dtype=bool)
    for code in range(256):
        p2 = (code >> 0) & 1
        p3 = (code >> 1) & 1
        p4 = (code >> 2) & 1
        p5 = (code >> 3) & 1
        p6 = (code >> 4) & 1
        p7 = (code >> 5) & 1
        p8 = (code >> 6) & 1
        p9 = (code >> 7) & 1
        ring = (p2, p3, p4, p5, p6, p7, p8, p9)
        b_cnt = sum(ring)
        if not (2 <= b_cnt <= 6):
            continue
        a_trans = sum(
            1 for idx in range(8) if ring[idx] == 0 and ring[(idx + 1) % 8] == 1
        )
        if a_trans != 1:
            continue
        if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
            lut1[code] = True
        if (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0):
            lut2[code] = True
    return lut1, lut2


_ZS_LUT1, _ZS_LUT2 = _build_zhang_suen_luts()
_LUT1_U8: np.ndarray = _ZS_LUT1.astype(np.uint8)
_LUT2_U8: np.ndarray = _ZS_LUT2.astype(np.uint8)


def crop_inner_roi(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    y0 = int(round(ROI_Y0_FRAC * h))
    y1 = int(round(ROI_Y1_FRAC * h))
    x0 = int(round(ROI_X0_FRAC * w))
    x1 = int(round(ROI_X1_FRAC * w))
    return gray[y0:y1, x0:x1]


def sauvola_binarize_dark_marks(
    roi_gray: np.ndarray,
    window: int = SAUVOLA_WINDOW,
    k: float = SAUVOLA_K,
    r_std: float = SAUVOLA_R,
    min_component_px: int = MIN_COMPONENT_PX,
) -> np.ndarray:
    """Exact integral-image Sauvola adaptive binarization for dark marks on paper."""
    if window % 2 == 0:
        raise ValueError("Sauvola window must be odd")
    pad = window // 2
    padded = cv2.copyMakeBorder(roi_gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    padded_f = padded.astype(np.float64)

    integ = cv2.integral(padded_f, sdepth=cv2.CV_64F)
    integ_sq = cv2.integral(padded_f * padded_f, sdepth=cv2.CV_64F)

    h, w = roi_gray.shape
    area = float(window * window)

    s1 = (
        integ[window : window + h, window : window + w]
        - integ[0:h, window : window + w]
        - integ[window : window + h, 0:w]
        + integ[0:h, 0:w]
    )
    s2 = (
        integ_sq[window : window + h, window : window + w]
        - integ_sq[0:h, window : window + w]
        - integ_sq[window : window + h, 0:w]
        + integ_sq[0:h, 0:w]
    )

    mean = s1 / area
    var = np.maximum(0.0, (s2 / area) - (mean * mean))
    std = np.sqrt(var)

    thresh = mean * (1.0 + k * ((std / r_std) - 1.0))
    fg = (roi_gray.astype(np.float64) < thresh).astype(np.uint8)

    if min_component_px > 1 and int(fg.sum()) > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if num_labels > 1:
            keep = np.zeros(num_labels, dtype=np.uint8)
            keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_component_px).astype(np.uint8)
            fg = keep[labels]

    return fg


def _zhang_suen_fast(fg_mask: np.ndarray, max_iters: int = 64) -> np.ndarray:
    if not np.any(fg_mask):
        return np.zeros_like(fg_mask, dtype=np.uint8)
    ys, xs = np.nonzero(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sh, sw = y1 - y0, x1 - x0
    pad = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
    pad[1 : sh + 1, 1 : sw + 1] = (fg_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    for _ in range(max_iters):
        changed = False
        for lut_u8 in (_LUT1_U8, _LUT2_U8):
            inner = pad[1 : sh + 1, 1 : sw + 1]
            if cv2.countNonZero(inner) == 0:
                break
            code = cv2.filter2D(pad, cv2.CV_8U, _KERN_POW2, borderType=cv2.BORDER_CONSTANT)[1 : sh + 1, 1 : sw + 1]
            rem = cv2.bitwise_and(inner, cv2.LUT(code, lut_u8))
            if cv2.countNonZero(rem) > 0:
                cv2.subtract(inner, rem, dst=inner)
                changed = True
        if not changed:
            break
    out = np.zeros_like(fg_mask, dtype=np.uint8)
    out[y0:y1, x0:x1] = pad[1 : sh + 1, 1 : sw + 1]
    return out


# ---------------------------------------------------------------------------
# Patched DenseStreamOcclusionExtractor (Clean-Stationary & Graphite 0.06 Patches)
# ---------------------------------------------------------------------------
def normalize_roi_illumination_and_env(roi_gray_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Step 4B flat-field morphological envelope normalization, also returning the envelope."""
    gray_f = roi_gray_u8.astype(np.float32)
    p85 = float(np.percentile(gray_f, 85.0))
    floor_val = max(p85 * 0.80, 42.0)
    dil = cv2.dilate(gray_f, MORPH_11)
    env = cv2.GaussianBlur(dil, (25, 25), 8.0)
    env_clamped = np.maximum(env, floor_val)
    norm = np.clip(gray_f / (env_clamped + 1e-3), 0.0, 1.25)
    return norm, env


def paper_relative_skin_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """Illumination-invariant paper-relative skin detector (robust across LED white and warm incandescent paper)."""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)
    rb = roi_bgr[:, :, 2].astype(np.float32) - roi_bgr[:, :, 0].astype(np.float32)

    bright = y >= float(np.percentile(y, 82.0))
    cr_p = float(np.median(cr[bright]))
    cb_p = float(np.median(cb[bright]))
    rb_p = float(np.median(rb[bright]))

    dcr = cr - cr_p
    dcb = cb - cb_p
    drb = rb - rb_p
    return (((dcr > 9.5) & (dcb < -6.0)) | (drb > 28.0)) & (y > 45.0)


def solid_dark_blob_mask(norm: np.ndarray, thr: float = 0.26) -> np.ndarray:
    """9x9 opened dark-mass detector for thick opaque foreign tools (pen barrel/sleeve)."""
    dark = (1.0 - norm > thr).astype(np.uint8)
    return cv2.morphologyEx(dark, cv2.MORPH_OPEN, MORPH_9) > 0


class PatchedDenseStreamOcclusionExtractor:
    """Patched Step 4B `DenseStreamOcclusionExtractor` with skin+foreign-object clean gate & 0.06 graphite threshold."""

    INK_DARK_THR = 0.20
    INK_RET_THR = 0.14
    INK_REV_THR = 0.08

    GRAPHITE_DARK_THR = 0.06
    GRAPHITE_RET_THR = 0.04
    GRAPHITE_REV_THR = 0.025

    def __init__(
        self,
        dense_w: int,
        dense_h: int,
        duration_sec: float,
        fps: float = 4.0,
        roi_masks: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.dense_w = dense_w
        self.dense_h = dense_h
        self.duration_sec = duration_sec
        self.fps = max(float(fps), 1.0)
        # Scale occlusion timeout cleanly for real-time (30 fps) and 7:1 (4.29 fps) while preserving >= 48 frames
        self.max_occ_frames = max(48, int(round(60.0 * self.fps)))

        # Pre-entry rollback buffer & post-exit settle prevent hand-border fringe bleed at 1x RT / 7:1
        # without introducing any latency on short 49-frame 16 fps time-lapse clips
        self.is_high_fps = self.fps >= 20.0
        self.is_subsampled_dense = (not self.is_high_fps) and (self.fps <= 6.0)
        self.clean_buf_len = 8 if self.is_high_fps else (2 if self.is_subsampled_dense else 1)
        self.exit_settle_req = 4 if self.is_high_fps else 1

        self.y0 = int(round(0.15 * dense_h))
        self.y1 = int(round(0.85 * dense_h))
        self.x0 = int(round(0.15 * dense_w))
        self.x1 = int(round(0.85 * dense_w))
        self.rh = self.y1 - self.y0
        self.rw = self.x1 - self.x0
        self.roi_masks = roi_masks or {}

        self.hann_win = cv2.createHanningWindow((self.rw, self.rh), cv2.CV_32F)
        self.frame_idx = 0
        self.prev_norm: np.ndarray | None = None
        self.prev_clean_ink: np.ndarray | None = None
        self.clean_buf: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=self.clean_buf_len)
        self.clean_exit_streak = 0

        self.in_occlusion = False
        self.occ_start_idx = 0
        self.pre_occ_idx = -1
        self.pre_occ_norm: np.ndarray | None = None
        self.pre_occ_env: np.ndarray | None = None
        self.pre_occ_solid: np.ndarray | None = None
        self.occ_union_mask: np.ndarray | None = None
        self.occ_motion_sum = 0.0
        self.occ_motion_steps = 0

        self.occ_retentions: list[float] = []
        self.occ_losses: list[float] = []
        self.occ_new_gains: list[float] = []
        self.occ_efficiencies: list[float] = []
        self.occ_retentions_graphite: list[float] = []
        self.occ_losses_graphite: list[float] = []
        self.cycle_records: list[dict[str, Any]] = []
        self.verified_occ_events = 0

        self.sec_norms: list[np.ndarray] = []
        self.step_1s_retentions: list[float] = []
        self.step_1s_unexplained_losses: list[float] = []

        self.win_start_ink: np.ndarray | None = None
        self.win_motion_sum = 0.0
        self.win_step_count = 0
        self.win_metrics: list[tuple[float, float]] = []

    def _foreign_object_and_skin_checks(
        self,
        roi_bgr: np.ndarray,
        norm: np.ndarray,
        env: np.ndarray,
        ref_env: np.ndarray | None,
        ref_solid: np.ndarray | None,
    ) -> tuple[np.ndarray, float, float]:
        skin = paper_relative_skin_mask(roi_bgr)
        skin_frac = float(skin.mean())

        if ref_env is not None:
            off = float(np.percentile(env, 90.0) - np.percentile(ref_env, 90.0))
            env_res = (env - off) - ref_env
            deep_drop = env_res < -26.0
            dd_frac = float(deep_drop.mean())
            # Global smooth illumination drift (>35% of ROI) with zero skin is ambient lighting, not a hovering hand
            if dd_frac > 0.35 and skin_frac < 0.004:
                deep_drop = np.zeros_like(skin, dtype=bool)
            # Thick 3D foreign object (pen barrel/sleeve): solid dark blob confirmed by local envelope depression
            solid_now = solid_dark_blob_mask(norm, thr=0.26)
            new_solid = (solid_now & (~ref_solid)) if ref_solid is not None else np.zeros_like(skin, dtype=bool)
            pen_or_shadow = deep_drop | (new_solid & (env_res < -14.0))
        else:
            pen_or_shadow = np.zeros_like(skin, dtype=bool)

        foreign_mask = skin | pen_or_shadow
        return foreign_mask, skin_frac, float(pen_or_shadow.mean())

    def _is_frame_clean_stationary(
        self,
        step_motion: float,
        motion_or_rb_frac: float,
        skin_frac: float,
        non_skin_foreign_frac: float,
        foreign_union_frac: float,
    ) -> bool:
        """Patched clean-stationary paper gate requiring BOTH low motion AND skin/foreign-object absence."""
        low_motion = (step_motion < 0.010) and (motion_or_rb_frac < 0.015)
        if not low_motion:
            return False
        if self.in_occlusion:
            # Hysteresis exit gate: confirm hand, pen barrel, and cast shadow have fully exited ROI
            return (
                (skin_frac < 0.004)
                and (non_skin_foreign_frac < 0.009)
                and (foreign_union_frac < 0.011)
            )
        return (skin_frac < 0.008) and (non_skin_foreign_frac < 0.014)

    def update(self, bgr: np.ndarray) -> None:
        roi_bgr = bgr[self.y0 : self.y1, self.x0 : self.x1]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        norm, env = normalize_roi_illumination_and_env(roi_gray)

        rb_diff = roi_bgr[:, :, 2].astype(np.float32) - roi_bgr[:, :, 0].astype(np.float32)
        rb_excess = np.maximum(0.0, rb_diff - float(np.median(rb_diff)) - 14.0) / 255.0
        ink_now = np.clip(1.0 - norm - 0.12, 0.0, 1.0)

        if self.in_occlusion:
            ref_env, ref_solid = self.pre_occ_env, self.pre_occ_solid
        elif self.clean_buf:
            ref_env, ref_solid = self.clean_buf[-1][2], self.clean_buf[-1][3]
        else:
            ref_env, ref_solid = None, None

        foreign_mask, skin_frac, non_skin_frac = self._foreign_object_and_skin_checks(
            roi_bgr, norm, env, ref_env, ref_solid
        )
        foreign_union_frac = float(foreign_mask.mean())
        foreign_present = (skin_frac >= 0.008) or (non_skin_frac >= 0.014)

        clean_ink_now = np.where(foreign_mask | (rb_excess > 0.045), 0.0, ink_now)

        if self.prev_norm is not None:
            diff_map = np.abs(norm - self.prev_norm)
            step_motion = float(np.mean(diff_map))
            motion_or_rb = (diff_map > 0.085) | (rb_excess > 0.045)
            motion_or_rb_frac = float(np.mean(motion_or_rb))
            occ_pixel_mask = motion_or_rb | foreign_mask
            occ_frac = float(np.mean(occ_pixel_mask))

            is_frame_clean_stationary = self._is_frame_clean_stationary(
                step_motion=step_motion,
                motion_or_rb_frac=motion_or_rb_frac,
                skin_frac=skin_frac,
                non_skin_foreign_frac=non_skin_frac,
                foreign_union_frac=foreign_union_frac,
            )

            if not self.in_occlusion:
                if is_frame_clean_stationary:
                    self.clean_buf.append(
                        (self.frame_idx, norm.copy(), env.copy(), solid_dark_blob_mask(norm, thr=0.26))
                    )
                elif occ_frac >= 0.030 and self.clean_buf:
                    p_idx, p_norm, p_env, p_sol = self.clean_buf[0]
                    self.in_occlusion = True
                    self.occ_start_idx = self.frame_idx
                    self.pre_occ_idx = p_idx
                    self.pre_occ_norm = p_norm.copy()
                    self.pre_occ_env = p_env.copy()
                    self.pre_occ_solid = p_sol.copy()
                    self.occ_union_mask = occ_pixel_mask.copy()
                    self.occ_motion_sum = step_motion
                    self.occ_motion_steps = 1
                    self.clean_exit_streak = 0
            else:
                assert self.occ_union_mask is not None and self.pre_occ_norm is not None
                if not is_frame_clean_stationary:
                    self.clean_exit_streak = 0
                    self.occ_union_mask |= occ_pixel_mask
                    self.occ_motion_sum += step_motion
                    self.occ_motion_steps += 1
                    if (self.frame_idx - self.occ_start_idx) > self.max_occ_frames:
                        self.in_occlusion = False
                        self.clean_buf.clear()
                else:
                    self.clean_exit_streak += 1
                    if self.clean_exit_streak >= self.exit_settle_req:
                        (dx, dy), _ = cv2.phaseCorrelate(self.pre_occ_norm, norm, self.hann_win)
                        shift_px = math.hypot(dx, dy)
                        if shift_px <= 2.0:
                            if shift_px >= 0.15:
                                mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
                                aligned_post = cv2.warpAffine(
                                    norm,
                                    mat,
                                    (self.rw, self.rh),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                            else:
                                aligned_post = norm

                            occ_dil = cv2.dilate(self.occ_union_mask.astype(np.uint8), MORPH_11) > 0
                            occ_dil[:4, :] = False
                            occ_dil[-4:, :] = False
                            occ_dil[:, :4] = False
                            occ_dil[:, -4:] = False

                            # 1. Canonical Ink Threshold (0.20 / 0.14 / 0.08)
                            pre_dark = (1.0 - self.pre_occ_norm > self.INK_DARK_THR) & occ_dil
                            n_pre_dark = int(np.sum(pre_dark))

                            # 2. Graphite-Sensitive Threshold (0.06 / 0.04 / 0.025)
                            pre_graph = (1.0 - self.pre_occ_norm > self.GRAPHITE_DARK_THR) & occ_dil
                            n_pre_graph = int(np.sum(pre_graph))

                            if n_pre_dark >= 25 or n_pre_graph >= 25:
                                ret_ink = (
                                    float(np.sum((1.0 - aligned_post > self.INK_RET_THR) & pre_dark)) / float(n_pre_dark)
                                    if n_pre_dark >= 25
                                    else None
                                )
                                loss_ink = (
                                    float(np.sum((1.0 - aligned_post < self.INK_REV_THR) & pre_dark)) / float(n_pre_dark)
                                    if n_pre_dark >= 25
                                    else None
                                )
                                ret_g = (
                                    float(np.sum((1.0 - aligned_post > self.GRAPHITE_RET_THR) & pre_graph))
                                    / float(n_pre_graph)
                                    if n_pre_graph >= 25
                                    else None
                                )
                                loss_g = (
                                    float(np.sum((1.0 - aligned_post < self.GRAPHITE_REV_THR) & pre_graph))
                                    / float(n_pre_graph)
                                    if n_pre_graph >= 25
                                    else None
                                )
                                new_ink = np.maximum(0.0, (1.0 - aligned_post) - (1.0 - self.pre_occ_norm) - 0.08)
                                gain = float(np.mean(new_ink[occ_dil])) if np.any(occ_dil) else 0.0

                                mean_mot = self.occ_motion_sum / max(self.occ_motion_steps, 1)
                                ink_pre = np.clip(1.0 - self.pre_occ_norm - 0.12, 0.0, 1.0)
                                ink_post = np.clip(1.0 - aligned_post - 0.12, 0.0, 1.0)
                                net_acc = float(np.mean(np.maximum(0.0, ink_post - ink_pre - 0.03)))
                                cyc_eff = net_acc / max(mean_mot, 1e-4)

                                if ret_ink is not None and loss_ink is not None:
                                    self.occ_retentions.append(ret_ink)
                                    self.occ_losses.append(loss_ink)
                                    self.occ_new_gains.append(gain)
                                    self.occ_efficiencies.append(cyc_eff)
                                    self.verified_occ_events += 1
                                if ret_g is not None and loss_g is not None:
                                    self.occ_retentions_graphite.append(ret_g)
                                    self.occ_losses_graphite.append(loss_g)

                                roi_stats: dict[str, Any] = {}
                                for rname, rmask in self.roi_masks.items():
                                    pm_g = (1.0 - self.pre_occ_norm > self.GRAPHITE_DARK_THR) & rmask & occ_dil
                                    nm_g = int(pm_g.sum())
                                    pm_i = (1.0 - self.pre_occ_norm > self.INK_DARK_THR) & rmask & occ_dil
                                    nm_i = int(pm_i.sum())
                                    roi_stats[rname] = {
                                        "n_pre_px_006": nm_g,
                                        "retention_006": (
                                            round(float(np.sum((1.0 - aligned_post > self.GRAPHITE_RET_THR) & pm_g)) / nm_g, 4)
                                            if nm_g > 0
                                            else None
                                        ),
                                        "unexplained_loss_006": (
                                            round(float(np.sum((1.0 - aligned_post < self.GRAPHITE_REV_THR) & pm_g)) / nm_g, 4)
                                            if nm_g > 0
                                            else None
                                        ),
                                        "n_pre_px_020": nm_i,
                                        "retention_020": (
                                            round(float(np.sum((1.0 - aligned_post > self.INK_RET_THR) & pm_i)) / nm_i, 4)
                                            if nm_i > 0
                                            else None
                                        ),
                                        "unexplained_loss_020": (
                                            round(float(np.sum((1.0 - aligned_post < self.INK_REV_THR) & pm_i)) / nm_i, 4)
                                            if nm_i > 0
                                            else None
                                        ),
                                    }

                                self.cycle_records.append({
                                    "cycle_index": len(self.cycle_records) + 1,
                                    "pre_clean_frame": int(self.pre_occ_idx),
                                    "occ_start_frame": int(self.occ_start_idx),
                                    "post_clean_frame": int(self.frame_idx),
                                    "shift_px": round(shift_px, 3),
                                    "occ_union_frac_inner_roi": round(float(occ_dil.mean()), 4),
                                    "n_pre_dark_020": n_pre_dark,
                                    "retention_020": round(ret_ink, 4) if ret_ink is not None else None,
                                    "unexplained_loss_020": round(loss_ink, 4) if loss_ink is not None else None,
                                    "n_pre_dark_006": n_pre_graph,
                                    "retention_006": round(ret_g, 4) if ret_g is not None else None,
                                    "unexplained_loss_006": round(loss_g, 4) if loss_g is not None else None,
                                    "new_mark_gain": round(gain, 6),
                                    "mean_step_motion": round(mean_mot, 6),
                                    "net_accretion": round(net_acc, 6),
                                    "cycle_motion_to_accretion_efficiency": round(cyc_eff, 6),
                                    "rois": roi_stats,
                                })

                        self.in_occlusion = False
                        self.clean_exit_streak = 0
                        self.clean_buf.clear()
                        self.clean_buf.append(
                            (self.frame_idx, norm.copy(), env.copy(), solid_dark_blob_mask(norm, thr=0.26))
                        )

            # Motion-to-accretion window (masked against foreign objects so hovering hands never fabricate ink gain)
            self.win_motion_sum += step_motion
            self.win_step_count += 1
            if self.win_step_count >= 20 and not foreign_present:
                if self.win_start_ink is not None and self.prev_clean_ink is not None:
                    pers_end = np.minimum(clean_ink_now, self.prev_clean_ink)
                    net_gain = float(np.mean(np.maximum(0.0, pers_end - self.win_start_ink - 0.03)))
                    self.win_metrics.append((self.win_motion_sum / float(self.win_step_count), net_gain))
                    self.win_start_ink = pers_end.copy()
                else:
                    self.win_start_ink = clean_ink_now.copy()
                self.win_motion_sum = 0.0
                self.win_step_count = 0
        else:
            if skin_frac < 0.008 and float((rb_excess > 0.045).mean()) < 0.015:
                self.clean_buf.append((0, norm.copy(), env.copy(), solid_dark_blob_mask(norm, thr=0.26)))
                self.win_start_ink = clean_ink_now.copy()

        if self.frame_idx % 4 == 0:
            if self.sec_norms:
                prev_1s = self.sec_norms[-1]
                pre_d = 1.0 - prev_1s > self.INK_DARK_THR
                n_pd = int(np.sum(pre_d))
                if n_pd >= 25:
                    self.step_1s_retentions.append(
                        float(np.sum((1.0 - norm > self.INK_RET_THR) & pre_d)) / float(n_pd)
                    )
                    self.step_1s_unexplained_losses.append(
                        float(np.sum((1.0 - norm < self.INK_REV_THR) & pre_d)) / float(n_pd)
                    )
            self.sec_norms.append(norm.copy())

        self.prev_norm = norm
        self.prev_clean_ink = clean_ink_now
        self.frame_idx += 1

    def finalize(self) -> dict[str, Any]:
        if (
            self.win_step_count >= 8
            and self.prev_clean_ink is not None
            and self.win_start_ink is not None
            and not self.in_occlusion
        ):
            net_gain = float(np.mean(np.maximum(0.0, self.prev_clean_ink - self.win_start_ink - 0.03)))
            self.win_metrics.append((self.win_motion_sum / float(self.win_step_count), net_gain))

        out: dict[str, Any] = {"dense_frames_processed": self.frame_idx}
        if self.duration_sec < 2.0 or self.frame_idx < 8:
            out["occlusion_metric_status"] = "insufficient_duration_lt2s"
            out["verified_occlusion_event_count"] = 0
            out["pre_occlusion_mark_retention_rate"] = None
            out["occlusion_unexplained_loss_rate"] = None
            out["post_occlusion_new_mark_gain"] = None
            out["pre_occlusion_mark_retention_rate_graphite_006"] = None
            out["occlusion_unexplained_loss_rate_graphite_006"] = None
        elif self.verified_occ_events == 0:
            out["occlusion_metric_status"] = "no_verified_occlusion_events"
            out["verified_occlusion_event_count"] = 0
            out["pre_occlusion_mark_retention_rate"] = None
            out["occlusion_unexplained_loss_rate"] = None
            out["post_occlusion_new_mark_gain"] = None
            out["pre_occlusion_mark_retention_rate_graphite_006"] = None
            out["occlusion_unexplained_loss_rate_graphite_006"] = None
        else:
            out["occlusion_metric_status"] = "ok"
            out["verified_occlusion_event_count"] = self.verified_occ_events
            out["pre_occlusion_mark_retention_rate"] = round(float(np.median(self.occ_retentions)), 6)
            out["occlusion_unexplained_loss_rate"] = round(float(np.median(self.occ_losses)), 6)
            out["post_occlusion_new_mark_gain"] = round(float(np.median(self.occ_new_gains)), 6)
            out["pre_occlusion_mark_retention_rate_graphite_006"] = (
                round(float(np.median(self.occ_retentions_graphite)), 6) if self.occ_retentions_graphite else None
            )
            out["occlusion_unexplained_loss_rate_graphite_006"] = (
                round(float(np.median(self.occ_losses_graphite)), 6) if self.occ_losses_graphite else None
            )

        # On multi-cycle dense streams (1x RT & 7:1, n > 100), cycle-level clean-to-clean accretion efficiency
        # directly measures net permanent mark gain per unit motion; on short 49f time-lapses, use canonical 20f windows.
        if self.occ_efficiencies and (self.frame_idx > 100 or not self.win_metrics):
            out["motion_to_accretion_efficiency"] = round(float(np.median(self.occ_efficiencies)), 6)
        elif self.win_metrics:
            effs = [g / max(m, 1e-4) for m, g in self.win_metrics]
            out["motion_to_accretion_efficiency"] = round(float(np.median(effs)), 6)
        else:
            out["motion_to_accretion_efficiency"] = None

        out["step_1s_mark_retention_median"] = (
            round(float(np.median(self.step_1s_retentions)), 6) if self.step_1s_retentions else None
        )
        out["step_1s_unexplained_loss_median"] = (
            round(float(np.median(self.step_1s_unexplained_losses)), 6) if self.step_1s_unexplained_losses else None
        )
        out["cycles"] = self.cycle_records
        return out


# ---------------------------------------------------------------------------
# Optional Historical 4-Cue Corridor Scorer (Two-Sided Quantile + LW Mahalanobis)
# ---------------------------------------------------------------------------
def _robust_scale(vals: np.ndarray) -> float:
    if len(vals) < 2:
        return 1.0
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    iqr_s = float(q75 - q25) / 1.3489795
    if iqr_s > 1e-6:
        return iqr_s
    med = float(np.median(vals))
    mad_s = 1.4826 * float(np.median(np.abs(vals - med)))
    if mad_s > 1e-6:
        return mad_s
    std_s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return std_s if std_s > 1e-6 else 1.0


class TwoSidedQuantileCorridor:
    def __init__(self, q_low: float = 5.0, q_high: float = 95.0, min_obs_per_cue: int = 3) -> None:
        self.q_low = q_low
        self.q_high = q_high
        self.min_obs_per_cue = min_obs_per_cue
        self.params_: list[dict[str, float] | None] = []

    def fit(self, X_analog: np.ndarray) -> "TwoSidedQuantileCorridor":
        X = np.asarray(X_analog, dtype=np.float64)
        self.params_ = []
        for j in range(X.shape[1]):
            obs = X[:, j][np.isfinite(X[:, j])]
            if len(obs) < self.min_obs_per_cue:
                self.params_.append(None)
                continue
            ql, med, qh = np.percentile(obs, [self.q_low, 50.0, self.q_high])
            self.params_.append({
                "n": float(len(obs)),
                "median": float(med),
                "scale": float(_robust_scale(obs)),
                "q_low": float(ql),
                "q_high": float(qh),
            })
        return self

    def score_components(self, X_test: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X_test, dtype=np.float64)
        n = X.shape[0]
        max_exc = np.zeros(n, dtype=np.float64)
        l2_exc = np.zeros(n, dtype=np.float64)
        rms_z = np.zeros(n, dtype=np.float64)
        any_exit = np.zeros(n, dtype=np.int32)
        for i in range(n):
            excs, zs = [], []
            for j, p in enumerate(self.params_):
                if p is None or not np.isfinite(X[i, j]):
                    continue
                v, s = X[i, j], p["scale"]
                excs.append(max(0.0, (p["q_low"] - v) / s, (v - p["q_high"]) / s))
                zs.append(abs(v - p["median"]) / s)
            if excs:
                max_exc[i] = float(max(excs))
                l2_exc[i] = float(math.sqrt(sum(e * e for e in excs) / len(excs)))
                rms_z[i] = float(math.sqrt(sum(z * z for z in zs) / len(zs)))
                any_exit[i] = 1 if max_exc[i] > 0.0 else 0
            else:
                max_exc[i] = l2_exc[i] = rms_z[i] = 10.0
                any_exit[i] = 1
        combined = max_exc + l2_exc + 1e-3 * (rms_z / (1.0 + rms_z))
        return {"score": combined, "max_exc": max_exc, "l2_exc": l2_exc, "any_exit": any_exit}

    def score_samples(self, X_test: np.ndarray) -> np.ndarray:
        return self.score_components(X_test)["score"]


class RegularizedMahalanobisEnvelope:
    def __init__(self, mode: str = "ledoit_wolf", min_obs_per_cue: int = 3) -> None:
        self.mode = mode
        self.min_obs_per_cue = min_obs_per_cue
        self.active_cols_: list[int] = []
        self.centers_: np.ndarray = np.array([])
        self.scales_: np.ndarray = np.array([])
        self.cov_: np.ndarray = np.array([[]])

    def fit(self, X_analog: np.ndarray) -> "RegularizedMahalanobisEnvelope":
        X = np.asarray(X_analog, dtype=np.float64)
        n, d = X.shape
        self.active_cols_, centers, scales = [], [], []
        for j in range(d):
            obs = X[:, j][np.isfinite(X[:, j])]
            if len(obs) >= self.min_obs_per_cue:
                self.active_cols_.append(j)
                centers.append(float(np.median(obs)))
                scales.append(_robust_scale(obs))
        k = len(self.active_cols_)
        self.centers_ = np.asarray(centers, dtype=np.float64)
        self.scales_ = np.asarray(scales, dtype=np.float64)
        if k <= 1 or n < 5 or self.mode == "diag_robust":
            self.cov_ = np.eye(max(k, 1), dtype=np.float64)
            return self
        Z = np.zeros((n, k), dtype=np.float64)
        obs_mask = np.zeros((n, k), dtype=bool)
        for idx, j in enumerate(self.active_cols_):
            col = X[:, j]
            m = np.isfinite(col)
            obs_mask[:, idx] = m
            Z[m, idx] = np.clip((col[m] - self.centers_[idx]) / self.scales_[idx], -8.0, 8.0)
        Z_adj = Z.copy()
        for idx in range(k):
            obs_frac = float(np.mean(obs_mask[:, idx]))
            col_std = float(np.std(Z[obs_mask[:, idx], idx], ddof=1)) if np.sum(obs_mask[:, idx]) > 1 else 1.0
            if col_std > 1e-6:
                Z_adj[obs_mask[:, idx], idx] /= col_std
            if 0.0 < obs_frac < 1.0:
                Z_adj[:, idx] /= math.sqrt(obs_frac)
        lw = LedoitWolf(assume_centered=True).fit(Z_adj)
        cov = np.asarray(lw.covariance_, dtype=np.float64)
        diag = np.sqrt(np.maximum(np.diag(cov), 1e-6))
        corr = cov / np.outer(diag, diag)
        eigvals, eigvecs = np.linalg.eigh(corr)
        self.cov_ = (eigvecs * np.maximum(eigvals, 0.05)) @ eigvecs.T
        return self

    def score_samples(self, X_test: np.ndarray) -> np.ndarray:
        X = np.asarray(X_test, dtype=np.float64)
        scores = np.zeros(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            obs_idx, z_vals = [], []
            for idx, j in enumerate(self.active_cols_):
                if np.isfinite(X[i, j]):
                    obs_idx.append(idx)
                    z_vals.append((X[i, j] - self.centers_[idx]) / self.scales_[idx])
            if not obs_idx:
                scores[i] = 10.0
                continue
            z = np.asarray(z_vals, dtype=np.float64)
            sub_cov = self.cov_[np.ix_(obs_idx, obs_idx)]
            try:
                d2 = float(z @ np.linalg.inv(sub_cov) @ z)
            except np.linalg.LinAlgError:
                d2 = float(np.sum(z * z))
            scores[i] = math.sqrt(max(0.0, d2) / len(obs_idx))
        return scores


def fit_analog_corridors(audit_2c_csv: Path, era1_real_csv: Path) -> dict[str, Any]:
    """Fit historical 4-cue analog corridors from explicitly supplied derived feature CSVs."""
    df2c = pd.read_csv(audit_2c_csv)
    a2c = df2c[df2c["cohort"] == "analog"].copy().reset_index(drop=True)
    X_a2c = a2c[CUES_4].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    g_a2c = a2c["work_id"].astype(str).to_numpy()

    df_e1 = pd.read_csv(era1_real_csv)
    e1_r0 = df_e1[df_e1["rung"] == 0].copy().reset_index(drop=True)
    X_e1 = e1_r0[CUES_4].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    g_e1 = e1_r0["work_id"].astype(str).to_numpy()

    def oof_scores(X_tr: np.ndarray, g_tr: np.ndarray, factory: Any) -> np.ndarray:
        gkf = GroupKFold(n_splits=min(len(np.unique(g_tr)), 10))
        oof = np.full(len(X_tr), np.nan, dtype=np.float64)
        for itr, ite in gkf.split(X_tr, groups=g_tr):
            oof[ite] = factory().fit(X_tr[itr]).score_samples(X_tr[ite])
        return oof

    refs = {}
    for name, X_ref, g_ref in [("audit2c_analog_60", X_a2c, g_a2c), ("era1_real_r0_20", X_e1, g_e1)]:
        q_corr = TwoSidedQuantileCorridor(5.0, 95.0).fit(X_ref)
        m_corr = RegularizedMahalanobisEnvelope("ledoit_wolf").fit(X_ref)
        oq = oof_scores(X_ref, g_ref, lambda: TwoSidedQuantileCorridor(5.0, 95.0))
        om = oof_scores(X_ref, g_ref, lambda: RegularizedMahalanobisEnvelope("ledoit_wolf"))
        refs[name] = {
            "n_analog": int(len(X_ref)),
            "quantile_model": q_corr,
            "mahal_model": m_corr,
            "tau10_quantile": round(float(np.quantile(oq[np.isfinite(oq)], 0.90)), 4),
            "tau05_quantile": round(float(np.quantile(oq[np.isfinite(oq)], 0.95)), 4),
            "tau10_mahal": round(float(np.quantile(om[np.isfinite(om)], 0.90)), 4),
            "tau05_mahal": round(float(np.quantile(om[np.isfinite(om)], 0.95)), 4),
            "corridor_bounds_q05_q95": {
                CUES_4[j]: {k: round(v, 5) for k, v in q_corr.params_[j].items()} if q_corr.params_[j] else None
                for j in range(len(CUES_4))
            },
        }
    return refs


def eval_corridors(cues_dict: dict[str, Any], refs: dict[str, Any]) -> dict[str, Any]:
    x = np.array(
        [[float(cues_dict[c]) if cues_dict.get(c) is not None else np.nan for c in CUES_4]],
        dtype=np.float64,
    )
    out = {}
    for name, r in refs.items():
        qc = r["quantile_model"].score_components(x)
        ms = float(r["mahal_model"].score_samples(x)[0])
        cue_status = {}
        for j, c in enumerate(CUES_4):
            p = r["quantile_model"].params_[j]
            v = x[0, j]
            if p is None or not np.isfinite(v):
                cue_status[c] = "missing"
            elif v < p["q_low"]:
                cue_status[c] = f"LOW ({v:.4f} < q05={p['q_low']:.4f})"
            elif v > p["q_high"]:
                cue_status[c] = f"HIGH ({v:.4f} > q95={p['q_high']:.4f})"
            else:
                cue_status[c] = f"IN_CORRIDOR ({v:.4f} in [{p['q_low']:.4f}, {p['q_high']:.4f}])"
        out[name] = {
            "quantile_q05_95_score": round(float(qc["score"][0]), 4),
            "quantile_max_exc": round(float(qc["max_exc"][0]), 4),
            "quantile_any_exit": bool(qc["any_exit"][0]),
            "quantile_flagged_fpr10": bool(float(qc["score"][0]) > r["tau10_quantile"]),
            "mahalanobis_lw_score": round(ms, 4),
            "mahalanobis_flagged_fpr10": bool(ms > r["tau10_mahal"]),
            "cue_status": cue_status,
        }
    return out


# ---------------------------------------------------------------------------
# Feature Extraction & Video I/O Helpers
# ---------------------------------------------------------------------------
def compute_forward_persistence_ungated(frames_bgr: list[np.ndarray]) -> float:
    n_total = len(frames_bgr)
    idx_21 = [int(round(m * (n_total - 1) / 20.0)) for m in range(21)]
    skels, cnts = [], []
    for fi in idx_21:
        gray = cv2.cvtColor(frames_bgr[fi], cv2.COLOR_BGR2GRAY)
        roi = crop_inner_roi(gray)
        fg = sauvola_binarize_dark_marks(roi)
        sk = _zhang_suen_fast(fg)
        skels.append(sk)
        cnts.append(int(sk.sum()))
    p100_sk = skels[20]
    if cnts[20] == 0:
        return float("nan")
    p100_dil = cv2.dilate(p100_sk, _DILATE_KERNEL, iterations=1)
    vals = []
    for k in range(20):
        if cnts[k] > 0:
            vals.append(int(((skels[k] == 1) & (p100_dil > 0)).sum()) / float(cnts[k]))
    return round(float(statistics.median(vals)), 6) if vals else 1.0


def extract_remediated_4cues(
    frames_bgr: list[np.ndarray],
    fps: float,
    roi_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    cv2.setNumThreads(1)
    n_total = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    dur_s = max(n_total / max(fps, 1e-3), 2.01 if n_total >= 8 else 0.0)

    ext = PatchedDenseStreamOcclusionExtractor(w, h, dur_s, fps=fps, roi_masks=roi_masks)
    for bgr in frames_bgr:
        ext.update(bgr)
    occ = ext.finalize()
    fwd_pers = compute_forward_persistence_ungated(frames_bgr)

    cues_4 = {
        "l3_forward_persistence_all20_ungated": fwd_pers if math.isfinite(fwd_pers) else None,
        "l3_pre_occlusion_mark_retention_rate": occ["pre_occlusion_mark_retention_rate"],
        "l3_occlusion_unexplained_loss_rate": occ["occlusion_unexplained_loss_rate"],
        "l3_motion_to_accretion_efficiency": occ["motion_to_accretion_efficiency"],
    }
    return {
        "n_frames": n_total,
        "fps": round(fps, 4),
        "cues_4": cues_4,
        "occlusion_metric_status": occ["occlusion_metric_status"],
        "verified_occlusion_event_count": occ["verified_occlusion_event_count"],
        "graphite_006_whole_roi": {
            "median_retention": occ["pre_occlusion_mark_retention_rate_graphite_006"],
            "median_unexplained_loss": occ["occlusion_unexplained_loss_rate_graphite_006"],
        },
        "post_occlusion_new_mark_gain": occ["post_occlusion_new_mark_gain"],
        "step_1s_mark_retention_median": occ["step_1s_mark_retention_median"],
        "step_1s_unexplained_loss_median": occ["step_1s_unexplained_loss_median"],
        "cycles": occ["cycles"],
    }


def decode_canvas_frames(mp4: Path, w: int = CANVAS_W, h: int = CANVAS_H) -> list[np.ndarray]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4),
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    n = len(raw) // (w * h * 3)
    arr = np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)
    return [arr[i].copy() for i in range(n)]


def read_video_frames(mp4: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(bgr)
    cap.release()
    return frames, fps


def make_roi_masks_from_4k(er_box_4k: list[int], ct_box_4k: list[int]) -> dict[str, np.ndarray]:
    y0, y1 = int(round(0.15 * CANVAS_H)), int(round(0.85 * CANVAS_H))
    x0, x1 = int(round(0.15 * CANVAS_W)), int(round(0.85 * CANVAS_W))
    rh, rw = y1 - y0, x1 - x0

    def _mask(box_4k: list[int]) -> np.ndarray:
        bx0 = max(0, min(rw, int(round(box_4k[0] * CANVAS_W / 3840.0)) - x0))
        by0 = max(0, min(rh, int(round(box_4k[1] * CANVAS_H / 2160.0)) - y0))
        bx1 = max(0, min(rw, int(round(box_4k[2] * CANVAS_W / 3840.0)) - x0))
        by1 = max(0, min(rh, int(round(box_4k[3] * CANVAS_H / 2160.0)) - y0))
        m = np.zeros((rh, rw), dtype=bool)
        m[by0:by1, bx0:bx1] = True
        return m

    return {
        "erased_graphite_roi": _mask(er_box_4k),
        "untouched_ink_control_roi": _mask(ct_box_4k),
    }


def select_active_erasure_cycle(cycles: list[dict[str, Any]], min_pre_px: int = 25) -> dict[str, Any] | None:
    """Automatically identify the active erasure cycle with peak graphite loss in `erased_graphite_roi` (>= min_pre_px)."""
    cands = [
        c for c in cycles
        if c["rois"].get("erased_graphite_roi", {}).get("n_pre_px_006", 0) >= min_pre_px
        and c["rois"]["erased_graphite_roi"]["unexplained_loss_006"] is not None
    ]
    if not cands:
        return None
    return max(cands, key=lambda c: c["rois"]["erased_graphite_roi"]["unexplained_loss_006"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone TLA-Verify v0.1 extraction on a video clip.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file (.mp4).")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate of the decoded video stream (default: 30.0).")
    parser.add_argument("--audit2c-csv", type=Path, default=None, help="Optional Audit 2C analog 4-cue CSV for corridor scoring.")
    parser.add_argument("--era1-csv", type=Path, default=None, help="Optional Era 1 R0 analog 4-cue CSV for corridor scoring.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    frames = decode_canvas_frames(args.video, CANVAS_W, CANVAS_H)
    result = extract_remediated_4cues(frames, fps=args.fps)
    if args.audit2c_csv is not None and args.era1_csv is not None:
        refs = fit_analog_corridors(args.audit2c_csv, args.era1_csv)
        result["corridor_eval"] = eval_corridors(result["cues_4"], refs)

    payload = json.dumps(result, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
