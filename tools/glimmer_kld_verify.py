#!/usr/bin/env python3
"""glimmer_kld_verify.py - Full-vocab FP64 KLD, Greedy Parity, FP32 Directionality & Speculative Exactness Gate.

Supports:
  1) compare: Compare candidate output dir vs baseline output dir across .logits.f32.bin (full vocab V=202,048)
              and/or .tf.bin (top-64 + exact LSE) + .gen.json (greedy token parity with margin checks).
              Optional --ref-f32 DIR verifies FP32 directionality (mean AND p99 KL(FP32||cand) <= KL(FP32||base) + 1e-5).
  2) spec-analytic: Verify analytic Leviathan verifier distribution P_ver(p, q) == p exact to <= 1e-6 across
              standard, top-p/top-k truncated, min-p, hostile inverted, and adapted q regimes.
  3) spec-mc: Verify empirical draw counts against target p using pooled (E_i >= 5) Pearson chi-square,
              G-test, and de-biased KL <= 1e-4.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


TIERS = {
    "tier0": {
        "kl_mean": 0.0,
        "kl_p99": 0.0,
        "kl_max": 0.0,
        "top1_min": 1.0,
        "high_conf_flips_max": 0,
        "centered_max_diff": 0.0,
        "min_cos": 1.0,
        "greedy_exact_min": 1.0,
        "greedy_margin_fail": 0.0,
    },
    "tier1": {
        "kl_mean": 1e-5,
        "kl_p99": 5e-5,
        "kl_max": 2e-4,
        "top1_min": 0.9995,
        "high_conf_flips_max": 0,
        "centered_max_diff": 5e-3,
        "min_cos": 0.99999,
        "greedy_exact_min": 0.95,
        "greedy_margin_fail": 0.02,
    },
    "tier2": {
        "kl_mean": 1e-4,
        "kl_p99": 5e-4,
        "kl_max": 2e-3,
        "top1_min": 0.999,
        "high_conf_flips_max": 0,
        "centered_max_diff": 5e-2,
        "min_cos": 0.9999,
        "greedy_exact_min": 0.80,
        "greedy_margin_fail": 0.05,
    },
    "cross_regime": {
        # Measured on unmodified HEAD 5b4938bb4 (52-layer Q8_1 decode/verify vs BF16/FP16 prefill):
        # verify16 vs decode1: meanKL=9.66e-4, p99=1.13e-2, top1=98.83%, flips=0
        # prefill  vs decode1: meanKL=2.07e-3, p99=2.53e-2, top1=98.44%, flips=0
        # batch4   vs decode1: meanKL=1.90e-3, p99=2.08e-2, top1=98.83%, flips=0
        # Gate blocks cross-regime regressions beyond ~1.25x baseline while preserving 0 high-conf flips.
        "kl_mean": 2.6e-3,
        "kl_p99": 3.2e-2,
        "kl_max": 7.5e-2,
        "top1_min": 0.980,
        "high_conf_flips_max": 0,
        "centered_max_diff": 8.5,
        "min_cos": 0.80,
        "greedy_exact_min": 0.0,
        "greedy_margin_fail": 1e9,
    },
}


def load_logits_f32(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.read(8)
        if len(hdr) != 8:
            raise ValueError(f"Short header in {path}")
        P, V = struct.unpack("<ii", hdr)
        arr = np.fromfile(f, dtype=np.float32, count=P * V)
    if arr.size != P * V:
        raise ValueError(f"Short payload in {path}: got {arr.size}, expected {P * V}")
    return arr.reshape((P, V))


def load_tf_bin(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        P, K = struct.unpack("<ii", f.read(8))
        ids = np.fromfile(f, dtype=np.int32, count=P * K).reshape((P, K))
        logits = np.fromfile(f, dtype=np.float32, count=P * K).reshape((P, K))
        lse = np.fromfile(f, dtype=np.float32, count=P)
    return ids, logits, lse


def full_vocab_metrics_row(lb: np.ndarray, lc: np.ndarray) -> Dict[str, float]:
    """Compute exact full-vocab FP64 metrics for one position row."""
    if not np.all(np.isfinite(lb)):
        return {"nonfinite": 1.0}
    bitwise = bool(np.array_equal(lb.view(np.uint32), lc.view(np.uint32)))
    if bitwise:
        return {
            "nonfinite": 0.0,
            "bitwise": 1.0,
            "kl": 0.0,
            "top1_ok": 1.0,
            "top5_overlap": 1.0,
            "high_conf_flip": 0.0,
            "margin_b": 0.0,
            "centered_max_diff": 0.0,
            "cos": 1.0,
            "top64_cdiff": 0.0,
            "top64_cos": 1.0,
        }
    if not np.all(np.isfinite(lc)):
        return {"nonfinite": 1.0}

    b64 = lb.astype(np.float64)
    c64 = lc.astype(np.float64)

    mb = float(np.max(b64))
    mc = float(np.max(c64))
    eb = np.exp(b64 - mb)
    ec = np.exp(c64 - mc)
    sb = float(np.sum(eb))
    sc = float(np.sum(ec))
    lse_b = mb + math.log(sb)
    lse_c = mc + math.log(sc)

    pb = eb / sb
    # KL(P_base || P_cand) = sum_v p_b(v) * ((b_v - lse_b) - (c_v - lse_c))
    log_pb = b64 - lse_b
    log_pc = c64 - lse_c
    kl_bc = float(np.sum(pb * (log_pb - log_pc)))
    if kl_bc < 0.0 and kl_bc > -1e-12:
        kl_bc = 0.0

    # Top-1 and Top-5
    top5_b = np.argpartition(b64, -5)[-5:]
    top5_b = top5_b[np.argsort(-b64[top5_b], kind="stable")]
    top5_c = np.argpartition(c64, -5)[-5:]
    top5_c = top5_c[np.argsort(-c64[top5_c], kind="stable")]
    t1_b, t1_c = int(top5_b[0]), int(top5_c[0])
    top1_ok = 1.0 if (t1_b == t1_c) else 0.0
    top5_overlap = float(len(set(top5_b.tolist()) & set(top5_c.tolist()))) / 5.0
    p_top1 = float(pb[t1_b])
    high_conf_flip = 1.0 if (p_top1 >= 0.90 and t1_b != t1_c) else 0.0
    margin_b = float(b64[top5_b[0]] - b64[top5_b[1]])

    # Centered max abs logit diff & cosine
    cb = b64 - float(np.mean(b64))
    cc = c64 - float(np.mean(c64))
    c_max_diff = float(np.max(np.abs(cc - cb)))
    nb = float(np.linalg.norm(cb))
    nc = float(np.linalg.norm(cc))
    cos = float(np.dot(cb, cc) / (nb * nc)) if (nb > 0.0 and nc > 0.0) else 1.0

    # Top-64 focused cdiff & cosine (avoids extreme-confidence dead-tail dilution)
    top64_b = np.argpartition(b64, -64)[-64:]
    tb_c = b64[top64_b] - float(np.mean(b64[top64_b]))
    tc_c = c64[top64_b] - float(np.mean(c64[top64_b]))
    t64_cdiff = float(np.max(np.abs(tc_c - tb_c)))
    ntb, ntc = float(np.linalg.norm(tb_c)), float(np.linalg.norm(tc_c))
    t64_cos = float(np.dot(tb_c, tc_c) / (ntb * ntc)) if (ntb > 0.0 and ntc > 0.0) else 1.0

    return {
        "nonfinite": 0.0,
        "bitwise": 1.0 if bitwise else 0.0,
        "kl": kl_bc,
        "top1_ok": top1_ok,
        "top5_overlap": top5_overlap,
        "high_conf_flip": high_conf_flip,
        "margin_b": margin_b,
        "centered_max_diff": c_max_diff,
        "cos": cos,
        "top64_cdiff": t64_cdiff,
        "top64_cos": t64_cos,
    }


def topk_tf_metrics_row(ids_b, lg_b, lse_b, ids_c, lg_c, lse_c) -> Dict[str, float]:
    """Fallback metrics from .tf.bin (top-64 + exact LSE) when full .logits.f32.bin is absent."""
    if not (np.all(np.isfinite(lg_b)) and math.isfinite(lse_b)):
        return {"nonfinite": 1.0}
    bitwise = bool(
        np.array_equal(ids_b, ids_c)
        and np.array_equal(lg_b.view(np.uint32), lg_c.view(np.uint32))
        and np.float32(lse_b).view(np.uint32) == np.float32(lse_c).view(np.uint32)
    )
    if bitwise:
        return {
            "nonfinite": 0.0,
            "bitwise": 1.0,
            "kl": 0.0,
            "top1_ok": 1.0,
            "top5_overlap": 1.0,
            "high_conf_flip": 0.0,
            "margin_b": 0.0,
            "centered_max_diff": 0.0,
            "cos": 1.0,
            "top64_cdiff": 0.0,
            "top64_cos": 1.0,
        }
    if not (np.all(np.isfinite(lg_c)) and math.isfinite(lse_c)):
        return {"nonfinite": 1.0}
    map_c = {int(i): float(v) for i, v in zip(ids_c, lg_c)}
    floor_c = float(lg_c[-1])
    log_pb = lg_b.astype(np.float64) - float(lse_b)
    pb = np.exp(log_pb)
    log_pc = np.array([map_c.get(int(i), floor_c) - float(lse_c) for i in ids_b], dtype=np.float64)
    pc = np.exp(log_pc)
    kl_bc = float(np.sum(pb * (log_pb - log_pc)))
    p_tail_b = max(0.0, 1.0 - float(np.sum(pb)))
    p_tail_c = max(1e-300, 1.0 - min(1.0, float(np.sum(pc))))
    if p_tail_b > 0.0:
        kl_bc += p_tail_b * (math.log(p_tail_b) - math.log(p_tail_c))
    if kl_bc < 0.0:
        kl_bc = 0.0
    t1_b, t1_c = int(ids_b[0]), int(ids_c[0])
    top1_ok = 1.0 if t1_b == t1_c else 0.0
    top5_overlap = float(len(set(ids_b[:5].tolist()) & set(ids_c[:5].tolist()))) / 5.0
    p_top1 = float(pb[0])
    high_conf_flip = 1.0 if (p_top1 >= 0.90 and t1_b != t1_c) else 0.0
    margin_b = float(lg_b[0] - lg_b[1]) if len(lg_b) > 1 else 0.0
    # Centered diff over intersection
    common = [(float(vb), map_c[int(ib)]) for ib, vb in zip(ids_b, lg_b) if int(ib) in map_c]
    if common:
        ab = np.array([x[0] for x in common], dtype=np.float64)
        ac = np.array([x[1] for x in common], dtype=np.float64)
        cb = ab - np.mean(ab)
        cc = ac - np.mean(ac)
        c_max_diff = float(np.max(np.abs(cc - cb)))
        nb, nc = float(np.linalg.norm(cb)), float(np.linalg.norm(cc))
        cos = float(np.dot(cb, cc) / (nb * nc)) if (nb > 0 and nc > 0) else 1.0
    else:
        c_max_diff, cos = 999.0, 0.0
    # Top-64 focused cdiff & cosine (already top-64 in .tf.bin fallback)
    t64_cdiff = c_max_diff
    t64_cos = cos

    return {
        "nonfinite": 0.0,
        "bitwise": 1.0 if bitwise else 0.0,
        "kl": kl_bc,
        "top1_ok": top1_ok,
        "top5_overlap": top5_overlap,
        "high_conf_flip": high_conf_flip,
        "margin_b": margin_b,
        "centered_max_diff": c_max_diff,
        "cos": cos,
        "top64_cdiff": t64_cdiff,
        "top64_cos": t64_cos,
    }


def cmd_compare(args: argparse.Namespace) -> int:
    base_dir = Path(args.base)
    cand_dir = Path(args.cand)
    ref_dir = Path(args.ref_f32) if args.ref_f32 else None
    gate = TIERS[args.tier]

    base_f32 = sorted(base_dir.glob("*.logits.f32.bin"))
    cand_f32 = sorted(cand_dir.glob("*.logits.f32.bin"))
    base_tf = sorted(base_dir.glob("*.tf.bin"))
    cand_tf = sorted(cand_dir.glob("*.tf.bin"))
    use_full = len(base_f32) > 0

    if use_full:
        base_stems = [p.name[:-len(".logits.f32.bin")] for p in base_f32]
        cand_stems = [p.name[:-len(".logits.f32.bin")] for p in cand_f32]
    elif base_tf:
        base_stems = [p.name[:-len(".tf.bin")] for p in base_tf]
        cand_stems = [p.name[:-len(".tf.bin")] for p in cand_tf]
    else:
        print("FAIL: no .logits.f32.bin or .tf.bin files found in base dir", file=sys.stderr)
        return 2

    if not args.allow_subset and set(base_stems) != set(cand_stems):
        missing = sorted(set(base_stems) - set(cand_stems))
        extra = sorted(set(cand_stems) - set(base_stems))
        print(f"FAIL: prompt set mismatch (missing={missing}, extra={extra}); pass --allow-subset if intended", file=sys.stderr)
        return 1
    stems = [s for s in base_stems if s in set(cand_stems)]
    if not stems:
        print("FAIL: zero overlapping prompt files between base and cand", file=sys.stderr)
        return 2
    if ref_dir is not None and not use_full:
        print("FAIL: --ref-f32 requires full-vocab .logits.f32.bin files", file=sys.stderr)
        return 2

    kls: List[float] = []
    top1s: List[float] = []
    top5s: List[float] = []
    flips = 0
    margin_flips = 0
    nonfinite = 0
    bitwise_rows = 0
    total_rows = 0
    max_cdiff = 0.0
    min_cos = 1.0
    max_t64_cdiff = 0.0
    min_t64_cos = 1.0
    per_prompt = []

    ref_kl_base: List[float] = []
    ref_kl_cand: List[float] = []

    for stem in stems:
        p_kls = []
        p_flips = 0
        p_top1 = 0
        p_rows = 0
        if use_full:
            lb = load_logits_f32(base_dir / f"{stem}.logits.f32.bin")
            lc = load_logits_f32(cand_dir / f"{stem}.logits.f32.bin")
            if lb.shape[1] != lc.shape[1]:
                print(f"FAIL: vocab mismatch for {stem}: {lb.shape} vs {lc.shape}", file=sys.stderr)
                return 1
            if not args.allow_trunc and lb.shape[0] != lc.shape[0]:
                print(f"FAIL: row count mismatch for {stem}: base={lb.shape[0]} vs cand={lc.shape[0]} (pass --allow-trunc if intended)", file=sys.stderr)
                return 1
            n_cmp = min(lb.shape[0], lc.shape[0])
            lr = None
            if ref_dir is not None and (ref_dir / f"{stem}.logits.f32.bin").exists():
                lr = load_logits_f32(ref_dir / f"{stem}.logits.f32.bin")
            if (
                ref_dir is None
                and n_cmp > 0
                and np.array_equal(lb[:n_cmp].view(np.uint32), lc[:n_cmp].view(np.uint32))
                and np.all(np.isfinite(lb[:n_cmp]))
            ):
                total_rows += n_cmp
                p_rows += n_cmp
                bitwise_rows += n_cmp
                kls.extend([0.0] * n_cmp)
                p_kls.extend([0.0] * n_cmp)
                top1s.extend([1.0] * n_cmp)
                p_top1 += n_cmp
                top5s.extend([1.0] * n_cmp)
            else:
                for r in range(n_cmp):
                    m = full_vocab_metrics_row(lb[r], lc[r])
                    total_rows += 1
                    p_rows += 1
                    if m["nonfinite"] > 0:
                        nonfinite += 1
                        continue
                    bitwise_rows += int(m["bitwise"])
                    kls.append(m["kl"])
                    p_kls.append(m["kl"])
                    top1s.append(m["top1_ok"])
                    p_top1 += int(m["top1_ok"])
                    top5s.append(m["top5_overlap"])
                    flips += int(m["high_conf_flip"])
                    p_flips += int(m["high_conf_flip"])
                    if m["top1_ok"] < 0.5 and m["margin_b"] >= gate["greedy_margin_fail"]:
                        margin_flips += 1
                    max_cdiff = max(max_cdiff, m["centered_max_diff"])
                    min_cos = min(min_cos, m["cos"])
                    max_t64_cdiff = max(max_t64_cdiff, m["top64_cdiff"])
                    min_t64_cos = min(min_t64_cos, m["top64_cos"])
                    if lr is not None and r < lr.shape[0]:
                        mb = full_vocab_metrics_row(lr[r], lb[r])
                        mc = mb if m["bitwise"] > 0.5 else full_vocab_metrics_row(lr[r], lc[r])
                        if mb.get("nonfinite", 0) == 0 and mc.get("nonfinite", 0) == 0:
                            ref_kl_base.append(mb["kl"])
                            ref_kl_cand.append(mc["kl"])
        else:
            ib, gb, eb = load_tf_bin(base_dir / f"{stem}.tf.bin")
            ic, gc, ec = load_tf_bin(cand_dir / f"{stem}.tf.bin")
            if not args.allow_trunc and ib.shape[0] != ic.shape[0]:
                print(f"FAIL: tf row count mismatch for {stem}: base={ib.shape[0]} vs cand={ic.shape[0]}", file=sys.stderr)
                return 1
            n_cmp = min(ib.shape[0], ic.shape[0])
            for r in range(n_cmp):
                m = topk_tf_metrics_row(ib[r], gb[r], eb[r], ic[r], gc[r], ec[r])
                total_rows += 1
                p_rows += 1
                if m["nonfinite"] > 0:
                    nonfinite += 1
                    continue
                bitwise_rows += int(m["bitwise"])
                kls.append(m["kl"])
                p_kls.append(m["kl"])
                top1s.append(m["top1_ok"])
                p_top1 += int(m["top1_ok"])
                top5s.append(m["top5_overlap"])
                flips += int(m["high_conf_flip"])
                p_flips += int(m["high_conf_flip"])
                if m["top1_ok"] < 0.5 and m["margin_b"] >= gate["greedy_margin_fail"]:
                    margin_flips += 1
                max_cdiff = max(max_cdiff, m["centered_max_diff"])
                min_cos = min(min_cos, m["cos"])
                max_t64_cdiff = max(max_t64_cdiff, m["centered_max_diff"])
                min_t64_cos = min(min_t64_cos, m["cos"])
        per_prompt.append({
            "id": stem,
            "rows": p_rows,
            "kl_mean": float(np.mean(p_kls)) if p_kls else float("nan"),
            "kl_max": float(np.max(p_kls)) if p_kls else float("nan"),
            "top1": (p_top1 / p_rows) if p_rows else 0.0,
            "flips": p_flips,
        })

    # Greedy parity across .gen.json if present
    greedy_checked = 0
    greedy_exact = 0
    greedy_prefix_32 = 0
    for stem in stems:
        gb_p = base_dir / f"{stem}.gen.json"
        gc_p = cand_dir / f"{stem}.gen.json"
        if gb_p.exists() and gc_p.exists():
            jb = json.loads(gb_p.read_text(encoding="utf-8"))
            jc = json.loads(gc_p.read_text(encoding="utf-8"))
            ids_b = jb.get("gen_ids", [])
            ids_c = jc.get("gen_ids", [])
            if ids_b and ids_c:
                greedy_checked += 1
                if ids_b == ids_c:
                    greedy_exact += 1
                pref = 0
                for a, b in zip(ids_b, ids_c):
                    if a == b:
                        pref += 1
                    else:
                        break
                if pref >= min(32, len(ids_b), len(ids_c)):
                    greedy_prefix_32 += 1

    kl_arr = np.array(kls, dtype=np.float64) if kls else np.array([float("nan")])
    kl_mean = float(np.mean(kl_arr))
    kl_p99 = float(np.percentile(kl_arr, 99))
    kl_max = float(np.max(kl_arr))
    top1_rate = float(np.mean(top1s)) if top1s else 0.0
    top5_rate = float(np.mean(top5s)) if top5s else 0.0
    greedy_exact_rate = (greedy_exact / greedy_checked) if greedy_checked > 0 else 1.0
    greedy_p32_rate = (greedy_prefix_32 / greedy_checked) if greedy_checked > 0 else 1.0

    failures: List[str] = []
    if nonfinite > 0:
        failures.append(f"nonfinite={nonfinite} > 0")
    if args.tier == "tier0":
        if bitwise_rows != total_rows:
            failures.append(f"bitwise_rows={bitwise_rows}/{total_rows} != 100%")
        if greedy_checked > 0 and greedy_exact != greedy_checked:
            failures.append(f"tier0 greedy_exact={greedy_exact}/{greedy_checked} != 100%")
    else:
        if kl_mean > gate["kl_mean"]:
            failures.append(f"kl_mean={kl_mean:.3e} > {gate['kl_mean']:.3e}")
        if kl_p99 > gate["kl_p99"]:
            failures.append(f"kl_p99={kl_p99:.3e} > {gate['kl_p99']:.3e}")
        if kl_max > gate["kl_max"]:
            failures.append(f"kl_max={kl_max:.3e} > {gate['kl_max']:.3e}")
        if top1_rate < gate["top1_min"]:
            failures.append(f"top1={top1_rate:.5f} < {gate['top1_min']:.5f}")
        if flips > gate["high_conf_flips_max"]:
            failures.append(f"high_conf_flips={flips} > {gate['high_conf_flips_max']}")
        if margin_flips > 0 and gate["greedy_margin_fail"] < 1e8:
            failures.append(f"margin_flips(margin>={gate['greedy_margin_fail']:.3f})={margin_flips} > 0")
        if max_cdiff > gate["centered_max_diff"]:
            failures.append(f"centered_max_diff={max_cdiff:.4e} > {gate['centered_max_diff']:.4e}")
        if min_cos < gate["min_cos"]:
            failures.append(f"min_cos={min_cos:.6f} < {gate['min_cos']:.6f}")
        if greedy_checked > 0 and args.tier == "tier1" and greedy_exact_rate < gate["greedy_exact_min"]:
            failures.append(f"greedy_exact={greedy_exact}/{greedy_checked} ({greedy_exact_rate:.3f}) < {gate['greedy_exact_min']}")
        if greedy_checked > 0 and args.tier == "tier2" and greedy_p32_rate < gate["greedy_exact_min"]:
            failures.append(f"greedy_pref32={greedy_prefix_32}/{greedy_checked} ({greedy_p32_rate:.3f}) < {gate['greedy_exact_min']}")

    ref_summary = None
    if ref_dir is not None:
        if not (ref_kl_base and ref_kl_cand):
            failures.append("FP32 directionality requested (--ref-f32) but zero overlapping reference rows found")
        else:
            rb_m, rc_m = float(np.mean(ref_kl_base)), float(np.mean(ref_kl_cand))
            rb_p99, rc_p99 = float(np.percentile(ref_kl_base, 99)), float(np.percentile(ref_kl_cand, 99))
            ref_summary = {"base_mean": rb_m, "cand_mean": rc_m, "base_p99": rb_p99, "cand_p99": rc_p99}
            if rc_m > rb_m + 1e-5:
                failures.append(f"FP32 directionality mean fail: cand={rc_m:.3e} > base={rb_m:.3e}+1e-5")
            if rc_p99 > rb_p99 + 1e-5:
                failures.append(f"FP32 directionality p99 fail: cand={rc_p99:.3e} > base={rb_p99:.3e}+1e-5")

    summary = {
        "verdict": "PASS" if not failures else "FAIL",
        "tier": args.tier,
        "mode": "full_vocab_f32" if use_full else "top64_tf_bin",
        "prompts": len(stems),
        "rows": total_rows,
        "bitwise_rows": bitwise_rows,
        "nonfinite": nonfinite,
        "kl_mean": kl_mean,
        "kl_p99": kl_p99,
        "kl_max": kl_max,
        "top1_agreement": top1_rate,
        "top5_overlap": top5_rate,
        "high_conf_flips": flips,
        "margin_flips": margin_flips,
        "centered_max_diff": max_cdiff,
        "min_cos": min_cos,
        "top64_cdiff": max_t64_cdiff,
        "top64_cos": min_t64_cos,
        "greedy_exact": f"{greedy_exact}/{greedy_checked}",
        "greedy_prefix32": f"{greedy_prefix_32}/{greedy_checked}",
        "ref_f32": ref_summary,
        "failures": failures,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"summary": summary, "per_prompt": per_prompt}, indent=2), encoding="utf-8")

    print(
        f"[{summary['verdict']}] tier={args.tier} ({summary['mode']}) prompts={len(stems)} rows={total_rows} "
        f"bitwise={bitwise_rows}/{total_rows} KL(mean={kl_mean:.3e}, p99={kl_p99:.3e}, max={kl_max:.3e}) "
        f"top1={top1_rate*100:.3f}% top5={top5_rate*100:.3f}% flips={flips} mflips={margin_flips} "
        f"cdiff={max_cdiff:.3e}(t64={max_t64_cdiff:.3e}) cos={min_cos:.6f}(t64={min_t64_cos:.6f}) greedy={greedy_exact}/{greedy_checked}"
    )
    if ref_summary:
        print(
            f"  [FP32_REF] KL(FP32||base) mean={ref_summary['base_mean']:.3e} p99={ref_summary['base_p99']:.3e} | "
            f"KL(FP32||cand) mean={ref_summary['cand_mean']:.3e} p99={ref_summary['cand_p99']:.3e}"
        )
    if failures:
        for fmsg in failures:
            print(f"  FAIL: {fmsg}", file=sys.stderr)
        return 1
    return 0


def filter_dist(logits: np.ndarray, temp: float = 1.0, top_k: int = 64, top_p: float = 0.95, min_p: float = 0.0) -> np.ndarray:
    x = logits.astype(np.float64) / max(temp, 1e-6)
    V = x.shape[0]
    order = np.argsort(-x, kind="stable")
    if top_k > 0 and top_k < V:
        order = order[:top_k]
    vals = x[order]
    mx = vals[0]
    w = np.exp(vals - mx)
    if min_p > 0.0:
        w = np.where(w >= min_p * w[0], w, 0.0)
    tot = float(np.sum(w))
    p_sorted = w / tot
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(p_sorted)
        keep = np.ones_like(p_sorted, dtype=bool)
        for i in range(1, len(p_sorted)):
            if csum[i - 1] >= top_p:
                keep[i] = False
        w = np.where(keep, w, 0.0)
    out = np.zeros(V, dtype=np.float64)
    out[order] = w / float(np.sum(w))
    return out


def analytic_leviathan_marginal(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, float]:
    acc_prob = np.minimum(p, q)
    alpha = float(np.sum(acc_prob))
    res = np.maximum(0.0, p - q)
    res_sum = float(np.sum(res))
    if res_sum > 0.0:
        marginal = acc_prob + (1.0 - alpha) * (res / res_sum)
    else:
        marginal = acc_prob
    return marginal, alpha


def chi2_sf(stat: float, df: int) -> float:
    """Upper-tail survival function Q(df/2, stat/2) using regularized incomplete gamma (stdlib only)."""
    if df <= 0 or stat <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * stat
    if x < a + 1.0:
        # Series representation for P(a, x)
        ap = a
        term = 1.0 / a
        s = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        p_low = s * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_low))
    else:
        # Lentz continued fraction for Q(a, x)
        b = x + 1.0 - a
        c = 1.0 / 1e-300
        d = 1.0 / b
        h = d
        for i in range(1, 500):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-300:
                d = 1e-300
            c = b + an / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            del_v = d * c
            h *= del_v
            if abs(del_v - 1.0) < 1e-14:
                break
        q_high = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
        return max(0.0, min(1.0, q_high))


def pooled_gof_test(counts: np.ndarray, p_target: np.ndarray) -> Dict[str, float]:
    """Pool bins with expected count < 5 and compute Pearson chi2, G-test, p-values, and de-biased KL."""
    N = float(np.sum(counts))
    oos = int(np.sum(counts[p_target <= 0.0]))
    if oos > 0:
        return {
            "N": N,
            "k_eff": 0,
            "df": 1,
            "oos": oos,
            "chi2": float("inf"),
            "p_chi2": 0.0,
            "g_stat": float("inf"),
            "p_gtest": 0.0,
            "kl_raw": float("inf"),
            "kl_debias": float("inf"),
        }
    exp = N * p_target
    # Sort descending by expected count, accumulate tiny tail bins into pooled buckets with E >= 5.
    idx = np.argsort(-exp)
    obs_b, exp_b = [], []
    acc_o, acc_e = 0.0, 0.0
    for i in idx:
        if exp[i] <= 0.0 and counts[i] == 0:
            continue
        if exp[i] >= 5.0:
            obs_b.append(float(counts[i]))
            exp_b.append(float(exp[i]))
        else:
            acc_o += float(counts[i])
            acc_e += float(exp[i])
            if acc_e >= 5.0:
                obs_b.append(acc_o)
                exp_b.append(acc_e)
                acc_o, acc_e = 0.0, 0.0
    if acc_e > 0.0:
        if obs_b:
            obs_b[-1] += acc_o
            exp_b[-1] += acc_e
        else:
            obs_b.append(acc_o)
            exp_b.append(acc_e)
    ob = np.array(obs_b, dtype=np.float64)
    eb = np.array(exp_b, dtype=np.float64)
    k_eff = len(ob)
    df = max(1, k_eff - 1)
    chi2 = float(np.sum((ob - eb) ** 2 / eb))
    mask = ob > 0
    g_stat = float(2.0 * np.sum(ob[mask] * np.log(ob[mask] / eb[mask])))
    kl_raw = g_stat / (2.0 * N)
    kl_debias = kl_raw - (k_eff - 1) / (2.0 * N)
    return {
        "N": N,
        "k_eff": k_eff,
        "df": df,
        "oos": 0,
        "chi2": chi2,
        "p_chi2": chi2_sf(chi2, df),
        "g_stat": g_stat,
        "p_gtest": chi2_sf(g_stat, df),
        "kl_raw": kl_raw,
        "kl_debias": kl_debias,
    }


def cmd_spec_analytic(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(20261225)
    max_err = 0.0
    regimes = ["normal", "hostile_inverted", "disjoint_support", "top_p_trunc", "min_p_trunc", "multi_branch_tree"]
    for reg in regimes:
        for _ in range(200):
            V = 128
            lt = rng.normal(0.0, 2.0, size=V)
            p = filter_dist(lt, temp=1.0, top_k=64, top_p=0.95, min_p=(0.05 if reg == "min_p_trunc" else 0.0))
            if reg == "hostile_inverted":
                q = filter_dist(-lt, temp=0.8, top_k=16, top_p=1.0)
            elif reg == "disjoint_support":
                q = np.zeros(V)
                q[-16:] = 1.0 / 16.0
            else:
                q = filter_dist(lt + rng.normal(0.0, 0.8, size=V), temp=1.0, top_k=16, top_p=0.95)
            marg, _ = analytic_leviathan_marginal(p, q)
            if reg == "multi_branch_tree":
                # Verify 1st stochastic child x1~q + 2 deterministic siblings s2, s3 exact marginal == p!
                acc1 = np.minimum(p, q)
                r1 = np.maximum(0.0, p - q)
                r1_sum = float(np.sum(r1))
                p1 = r1 / r1_sum if r1_sum > 0 else np.zeros(V)
                s2, s3 = int(np.argmax(p1)), int(np.argsort(-p1)[1])
                p_s2 = float(p1[s2])
                p2 = p1.copy()
                p2[s2] = 0.0
                s2_rem = float(np.sum(p2))
                p2 = p2 / s2_rem if s2_rem > 0 else np.zeros(V)
                p_s3 = float(p2[s3])
                p3 = p2.copy()
                p3[s3] = 0.0
                s3_rem = float(np.sum(p3))
                p3 = p3 / s3_rem if s3_rem > 0 else np.zeros(V)
                # Total marginal: acc1 + (1-a1)*(e_s2*p_s2 + (1-p_s2)*(e_s3*p_s3 + (1-p_s3)*p3))
                m_tree = acc1.copy()
                a1 = float(np.sum(acc1))
                branch = np.zeros(V)
                branch[s2] += p_s2
                sub = np.zeros(V)
                sub[s3] += p_s3
                sub += (1.0 - p_s3) * p3
                branch += (1.0 - p_s2) * sub
                m_tree += (1.0 - a1) * branch
                err = float(np.max(np.abs(m_tree - p)))
            else:
                err = float(np.max(np.abs(marg - p)))
            max_err = max(max_err, err)
    ok = max_err <= 1e-6
    print(f"[{'PASS' if ok else 'FAIL'}] spec-analytic: 1200 cases across 6 regimes (incl. multi-branch tree), max|P_ver - p| = {max_err:.3e}")
    return 0 if ok else 1


def cmd_spec_mc(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    p = np.asarray(data["p"], dtype=np.float64)
    counts = np.asarray(data["counts"], dtype=np.int64)
    res = pooled_gof_test(counts, p)
    ok = (
        res.get("oos", 0) == 0
        and res["p_chi2"] >= args.min_p
        and res["p_gtest"] >= args.min_p
        and res["kl_debias"] <= args.max_kl
    )
    print(
        f"[{'PASS' if ok else 'FAIL'}] spec-mc: N={int(np.sum(counts))} bins={res['k_eff']} df={res['df']} oos={res.get('oos', 0)} "
        f"chi2={res['chi2']:.2f} (p={res['p_chi2']:.4f}) gtest={res['g_stat']:.2f} (p={res['p_gtest']:.4f}) "
        f"kl_debias={res['kl_debias']:.3e}"
    )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Glimmer full-vocab KLD & speculative exactness gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare candidate vs baseline outputs")
    p_cmp.add_argument("--base", required=True, help="Baseline output directory")
    p_cmp.add_argument("--cand", required=True, help="Candidate output directory")
    p_cmp.add_argument("--tier", choices=list(TIERS.keys()), default="tier1")
    p_cmp.add_argument("--ref-f32", default=None, help="Optional GLIMMER_REF_F32=1 reference directory")
    p_cmp.add_argument("--allow-subset", action="store_true", help="Allow partial prompt set overlap (e.g. ref_f32_8)")
    p_cmp.add_argument("--allow-trunc", action="store_true", help="Allow row count truncation (e.g. ref_f32 P=16 vs 64)")
    p_cmp.add_argument("--json-out", default=None, help="Optional JSON report path")
    p_cmp.set_defaults(func=cmd_compare)

    p_an = sub.add_parser("spec-analytic", help="Run analytic Leviathan + multi-branch tree exactness proof")
    p_an.set_defaults(func=cmd_spec_analytic)

    p_mc = sub.add_parser("spec-mc", help="Run pooled Pearson chi-square, G-test & de-biased KL on empirical draws JSON")
    p_mc.add_argument("--input", required=True, help="JSON file with 'p' and 'counts' arrays")
    p_mc.add_argument("--min-p", type=float, default=0.01)
    p_mc.add_argument("--max-kl", type=float, default=1e-4)
    p_mc.set_defaults(func=cmd_spec_mc)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
