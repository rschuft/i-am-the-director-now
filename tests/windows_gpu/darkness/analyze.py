"""DC analysis: per-frame tone of every chain segment, C0's chain noise, the decomposition, verdicts, plots, sheets.

usage: python -I dev/darkness_dc/analyze.py [--noise-only]

Measures every packaged segment (``chains/<arm>/<fixture>_<seed>/s<k>/staged/<job>/action.mp4``) once (cached in
``read/clips/``): per frame the mean CIELAB L*, a*, b*, C* and the L* deviation, and the gated YuNet face's skin L*
(DK's measure, the frozen I1 gate) with its SFace embedding in the windows the rules read. Then (``PREDECLARED.md``):

* per chain: F0, head/tail/end windows, D_k, W_k, H_k, the seam step, the control pseudo-jumps J_k, S_k, the bounce
  per segment;
* C0's chain noise N_k per fixture and metric (``--noise-only`` stops here and writes ``read/noise.json``);
* rules A (chain darkening), B (where it enters), C (K arms stop it), D (bounce), E (identity), K2a vs K2;
* costs, the determinism checks against DK, plots and contact sheets.

Writes ``read/clips/*.json``, ``read/noise.json``, ``read/results.json``, ``read/tables.md``, ``read/plots/*.png``,
``read/sheets/*.png``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "dev"))
sys.path.insert(0, str(REPO / "dev" / "darkness_dk"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

import dc  # noqa: E402
import measure  # noqa: E402  (DK's frame / face tone, read only)
from identity_eval.faces import FaceModels  # noqa: E402
from identity_eval.media_io import NO_WINDOW, decode_frames, load_rgb, tools  # noqa: E402
from identity_eval.metrics import reference_embedding, skin_lab  # noqa: E402
from identity_eval.sheets import grid  # noqa: E402
from identity_eval.thresholds import load as load_thresholds  # noqa: E402

CLIPS = dc.READ / "clips"
ARM_ORDER = ("C0", "CK2", "CK2a")
SEED_COLORS = {1001: (230, 120, 40), 2002: (60, 150, 230), 3003: (90, 190, 90)}
ARM_COLORS = {"C0": (40, 40, 40), "CK2": (200, 60, 60), "CK2a": (40, 120, 220)}
METRICS = ("frame", "face")
DK_RUNS = REPO / ".local" / "cache" / "darkness-dk" / "runs"  # read only (determinism checks)


# --- measuring -----------------------------------------------------------------------------------------------------
def embed_frame(i: int) -> bool:
    """Frames whose kept face is embedded: the start (F0 / its fallback), the end window, 2 per second."""
    return i < dc.EDGE_WINDOW or i >= dc.END[0] or i % 12 == 0


def measure_clip(models: FaceModels, gate, path: Path) -> dict:  # noqa: ANN001
    frames = decode_frames(path)
    L, a, b, C, Lsd = [], [], [], [], []
    for f in frames:
        lab = measure.lab(f.reshape(-1, 3))
        L.append(lab[:, 0].mean())
        a.append(lab[:, 1].mean())
        b.append(lab[:, 2].mean())
        C.append(np.hypot(lab[:, 1], lab[:, 2]).mean())
        Lsd.append(lab[:, 0].std())
    height, width = frames.shape[1:3]
    faces = []
    for i, rgb in enumerate(frames):
        found = models.detect(rgb)
        if not found:
            faces.append({"k": False, "r": "none"})
            continue
        face = found[0]
        kept, reason = gate.passes(face, width, height)
        row = {"k": kept, "r": reason, "s": round(face.size, 1)}
        if kept:
            aligned = models.align(rgb, face)
            row["L"], row["a"], row["b"] = skin_lab(aligned)
            if embed_frame(i):
                row["e"] = [round(float(x), 6) for x in models.embed(aligned)]
        faces.append(row)
    r3 = lambda xs: [round(float(x), 3) for x in xs]  # noqa: E731
    return {"n": int(frames.shape[0]), "L": r3(L), "a": r3(a), "b": r3(b), "C": r3(C), "Lsd": r3(Lsd), "face": faces}


def segments() -> list[tuple[str, str, int, int, Path, dict]]:
    """Every packaged segment: (arm, fixture, seed, k, its dir, its record); CK2's segment 1 is CK2a's."""
    out = []
    for arm in ARM_ORDER:
        for fixture in dc.ARMS[arm].fixtures:
            for seed in dc.SEEDS:
                for k in range(1, dc.SEGMENTS + 1):
                    d = dc.segment_dir(arm, fixture, seed, k)
                    rp = d / "record.json"
                    if not rp.is_file():
                        continue
                    rec = json.loads(rp.read_text(encoding="utf-8"))
                    if rec.get("packaged"):
                        out.append((arm, fixture, seed, k, d, rec))
    return out


def clip_key(rec: dict) -> str:
    return rec["job_id"]


def measure_all(models: FaceModels, gate) -> dict[tuple[str, str, int, int], dict]:  # noqa: ANN001
    CLIPS.mkdir(parents=True, exist_ok=True)
    clips = {}
    for arm, fixture, seed, k, _, rec in segments():
        cache = CLIPS / f"{clip_key(rec)}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            data = measure_clip(models, gate, Path(rec["action_path"]))
            data["job_id"] = rec["job_id"]
            cache.write_text(json.dumps(data), encoding="utf-8")
            print(f"measured {rec['job_id']}: {data['n']} frames", flush=True)
        clips[(arm, fixture, seed, k)] = data
    return clips


# --- per-chain series ------------------------------------------------------------------------------------------------
def face_series(clip: dict, field: str = "L") -> np.ndarray:
    return np.array([f[field] if f["k"] and f.get(field) is not None else np.nan for f in clip["face"]], dtype=np.float64)


def frame_window(clip: dict, lo: int, hi: int, field: str = "L") -> float:
    return float(np.mean(clip[field][lo:hi]))


def face_window(clip: dict, lo: int, hi: int, need: int = dc.FACE_NEED) -> float | None:
    part = face_series(clip)[lo:hi]
    kept = part[~np.isnan(part)]
    return float(np.median(kept)) if kept.size >= need else None


def face_start(clip: dict) -> tuple[float | None, list | None]:
    """F0's face: frame 0's kept face, else the first kept in frames 0..11 (with its embedding)."""
    for i in range(dc.EDGE_WINDOW):
        f = clip["face"][i]
        if f["k"] and f.get("L") is not None:
            return float(f["L"]), f.get("e")
    return None, None


def sub(x: float | None, y: float | None) -> float | None:
    return None if x is None or y is None else x - y


def smooth_mean(x: np.ndarray, w: int) -> np.ndarray:
    half = w // 2
    out = np.full(x.shape, np.nan)
    for i in range(half, len(x) - half):
        out[i] = x[i - half : i + half + 1].mean()
    return out


def smooth_face(curve: np.ndarray, w: int, need: int) -> np.ndarray:
    half = w // 2
    out = np.full(curve.shape, np.nan)
    for i in range(half, len(curve) - half):
        part = curve[i - half : i + half + 1]
        kept = part[~np.isnan(part)]
        if kept.size >= need:
            out[i] = np.median(kept)
    return out


def bounce(clip: dict) -> dict:
    """DK's rule ii on one segment."""
    n = clip["n"]
    lx = np.array(clip["L"])
    sm = smooth_mean(lx, dc.SMOOTH)
    mid = sm[dc.MID_SKIP : n - dc.MID_SKIP]
    start, end = float(lx[: dc.EDGE_WINDOW].mean()), float(lx[-dc.EDGE_WINDOW :].mean())
    i_min = int(np.nanargmin(mid)) + dc.MID_SKIP
    frame = {"dip": min(start, end) - float(sm[i_min]), "at": i_min}
    frame["bounce"] = frame["dip"] > dc.BOUNCE_MARGIN["frame"]
    fl = face_series(clip)
    fs = smooth_face(fl, dc.SMOOTH, dc.FACE_SMOOTH_MIN)
    fmid = fs[dc.MID_SKIP : n - dc.MID_SKIP]
    fstart, fend = face_window(clip, 0, dc.EDGE_WINDOW, 3), face_window(clip, n - dc.EDGE_WINDOW, n, 3)
    if fstart is None or fend is None or np.all(np.isnan(fmid)):
        face = {"dip": None, "at": None, "bounce": None}
    else:
        j = int(np.nanargmin(fmid)) + dc.MID_SKIP
        face = {"dip": min(fstart, fend) - float(fs[j]), "at": j}
        face["bounce"] = face["dip"] > dc.BOUNCE_MARGIN["face"]
    return {"frame": frame, "face": face, "any": bool(frame["bounce"] or face["bounce"])}


def chain(clips: dict, arm: str, fixture: str, seed: int, table_ref: np.ndarray | None) -> dict | None:
    segs = [clips.get((arm, fixture, seed, k)) for k in range(1, dc.SEGMENTS + 1)]
    if any(s is None for s in segs):
        return None
    c1 = segs[0]
    f0 = {"frame": float(c1["L"][0])}
    f0["face"], emb0 = face_start(c1)
    ref = None if emb0 is None else np.array(emb0)
    out: dict = {"F0": f0, "seg": []}
    for k, c in enumerate(segs, start=1):
        s: dict = {"k": k}
        for name, (lo, hi) in (("head", dc.HEAD), ("tail", dc.TAIL), ("end", dc.END)):
            s[name] = {"frame": frame_window(c, lo, hi), "face": face_window(c, lo, hi)}
        s["D"] = {m: sub(s["end"][m], f0[m]) for m in METRICS}
        s["W"] = {m: sub(s["tail"][m], s["head"][m]) for m in METRICS}
        (a0, a1), (b0, b1) = dc.CONTROL
        s["J"] = {"frame": frame_window(c, b0, b1) - frame_window(c, a0, a1),
                  "face": sub(face_window(c, b0, b1), face_window(c, a0, a1))}  # fmt: skip
        s["end_ab"] = {"a": frame_window(c, *dc.END, field="a"), "b": frame_window(c, *dc.END, field="b"),
                       "C": frame_window(c, *dc.END, field="C"), "Lsd": frame_window(c, *dc.END, field="Lsd")}  # fmt: skip
        embs = [np.array(f["e"]) for f in c["face"][dc.END[0] : dc.END[1]] if f["k"] and f.get("e") is not None]
        s["S"] = float(np.median([float(np.dot(e, ref)) for e in embs])) if ref is not None and len(embs) >= dc.FACE_NEED else None
        s["Sref"] = (float(np.median([float(np.dot(e, table_ref)) for e in embs]))
                     if table_ref is not None and len(embs) >= dc.FACE_NEED else None)  # fmt: skip
        s["S_kept"] = len(embs)
        s["bounce"] = bounce(c)
        s["face_kept"] = int((~np.isnan(face_series(c))).sum())
        out["seg"].append(s)
    for k in range(dc.SEGMENTS - 1):
        a, b = out["seg"][k], out["seg"][k + 1]
        a["H"] = {m: sub(b["head"][m], a["tail"][m]) for m in METRICS}
        a["handoff"] = {"tail_vs_F0": {m: sub(a["tail"][m], f0[m]) for m in METRICS},
                        "head_next_vs_F0": {m: sub(b["head"][m], f0[m]) for m in METRICS},
                        "seam_step_frame": float(segs[k + 1]["L"][0] - segs[k]["L"][-1])}  # fmt: skip
    first = out["seg"][0]
    out["start_term"] = {m: sub(first["head"][m], f0[m]) for m in METRICS}
    for m in METRICS:
        ws = [s["W"][m] for s in out["seg"]]
        hs = [s["H"][m] for s in out["seg"][:-1]]
        out.setdefault("sumW", {})[m] = None if None in ws else float(sum(ws))
        out.setdefault("sumH", {})[m] = None if None in hs else float(sum(hs))
        tail6 = sub(out["seg"][-1]["tail"][m], f0[m])
        out.setdefault("tail6", {})[m] = tail6
        parts = (out["start_term"][m], out["sumW"][m], out["sumH"][m])
        out.setdefault("decomp_check", {})[m] = None if None in parts or tail6 is None else float(tail6 - sum(parts))
    return out


# --- statistics and rules -----------------------------------------------------------------------------------------------
def stats(values: list) -> dict:
    vals = [v for v in values if v is not None]
    if len(vals) != len(values) or not vals:
        return {"values": values, "mean": None, "range": None, "n": len(vals)}
    return {"values": values, "mean": float(np.mean(vals)), "range": float(max(vals) - min(vals)), "n": len(vals)}


def noise(chains: dict) -> dict:
    out: dict = {}
    for fixture in dc.FIXTURES:
        got = [chains.get(("C0", fixture, s)) for s in dc.SEEDS]
        if any(c is None for c in got):
            continue
        for m in METRICS:
            rows = []
            for k in range(dc.SEGMENTS):
                st = stats([c["seg"][k]["D"][m] for c in got])
                st["N"] = None if st["range"] is None else max(st["range"], dc.NOISE_FLOOR)
                rows.append(st)
            out.setdefault(fixture, {})[m] = {"per_segment": rows, "N6": rows[-1]["N"], "dk_N": dc.DK_NOISE[(fixture, m)]}
    return out


def direction(mean: float | None, n: float | None) -> str:
    if mean is None or n is None:
        return "unmeasurable"
    if mean < -n:
        return "darkens"
    if mean > n:
        return "brightens"
    return "holds"


def arm_summary(chains: dict, nz: dict, arm: str, fixture: str) -> dict | None:
    got = {s: chains.get((arm, fixture, s)) for s in dc.SEEDS}
    if any(c is None for c in got.values()) or fixture not in nz:
        return None
    out: dict = {"metrics": {}}
    for m in METRICS:
        N = nz[fixture][m]["per_segment"]
        e: dict = {"D": [], "W": [], "H": [], "J": [], "seam": [], "tail_vs_F0": [], "head_next_vs_F0": []}
        for k in range(dc.SEGMENTS):
            st = stats([got[s]["seg"][k]["D"][m] for s in dc.SEEDS])
            st["N"] = N[k]["N"]
            st["dir"] = direction(st["mean"], st["N"])
            e["D"].append(st)
            e["W"].append(stats([got[s]["seg"][k]["W"][m] for s in dc.SEEDS]))
            e["J"].append(stats([got[s]["seg"][k]["J"][m] for s in dc.SEEDS]))
            if k < dc.SEGMENTS - 1:
                e["H"].append(stats([got[s]["seg"][k]["H"][m] for s in dc.SEEDS]))
                e["tail_vs_F0"].append(stats([got[s]["seg"][k]["handoff"]["tail_vs_F0"][m] for s in dc.SEEDS]))
                e["head_next_vs_F0"].append(stats([got[s]["seg"][k]["handoff"]["head_next_vs_F0"][m] for s in dc.SEEDS]))
                if m == "frame":
                    e["seam"].append(stats([got[s]["seg"][k]["handoff"]["seam_step_frame"] for s in dc.SEEDS]))
        n6 = N[-1]["N"]
        e["verdict_A"] = direction(e["D"][-1]["mean"], n6)
        onset = next((k + 1 for k, st in enumerate(e["D"]) if st["mean"] is not None and st["N"] is not None
                      and st["mean"] < -st["N"]), None)  # fmt: skip
        e["onset"] = onset
        for term, key in (("sumW", "W"), ("sumH", "H")):
            st = stats([got[s][term][m] for s in dc.SEEDS])
            st["N"] = None if st["range"] is None else max(st["range"], dc.NOISE_FLOOR)
            st["contributes"] = None if st["mean"] is None else st["mean"] < -st["N"]
            e[term] = st
        e["start_term"] = stats([got[s]["start_term"][m] for s in dc.SEEDS])
        e["tail6"] = stats([got[s]["tail6"][m] for s in dc.SEEDS])
        e["decomp_check_max"] = max((abs(got[s]["decomp_check"][m]) for s in dc.SEEDS
                                     if got[s]["decomp_check"][m] is not None), default=None)  # fmt: skip
        if e["verdict_A"] == "darkens":
            contrib = [(t, e[t]["mean"]) for t in ("sumW", "sumH") if e[t]["contributes"]]
            contrib.sort(key=lambda x: x[1])
            names = {"sumW": "within segments", "sumH": "at hand-offs"}
            e["verdict_B"] = " + ".join(names[t] for t, _ in contrib) if contrib else "not attributable beyond noise"
        else:
            e["verdict_B"] = "n/a (no chain darkening by A)"
        ctrl = [got[s]["seg"][k]["J"][m] for s in dc.SEEDS for k in range(dc.SEGMENTS) if got[s]["seg"][k]["J"][m] is not None]
        hand = [got[s]["seg"][k]["H"][m] for s in dc.SEEDS for k in range(dc.SEGMENTS - 1) if got[s]["seg"][k]["H"][m] is not None]
        e["control_J"] = {"mean": float(np.mean(ctrl)) if ctrl else None, "sd": float(np.std(ctrl)) if ctrl else None, "n": len(ctrl)}
        e["all_H"] = {"mean": float(np.mean(hand)) if hand else None, "sd": float(np.std(hand)) if hand else None, "n": len(hand)}
        out["metrics"][m] = e
    # Rule D (bounce) and E (identity).
    out["bounce"] = []
    for k in range(dc.SEGMENTS):
        per = {s: got[s]["seg"][k]["bounce"] for s in dc.SEEDS}
        count = sum(1 for v in per.values() if v["any"])
        out["bounce"].append({"k": k + 1, "count": count, "bounces": count >= 2,
                              "seeds": {s: {"frame_dip": v["frame"]["dip"], "frame_at": v["frame"]["at"],
                                            "face_dip": v["face"]["dip"], "face_at": v["face"]["at"], "any": v["any"]}
                                        for s, v in per.items()}})  # fmt: skip
    out["S"] = [{s: got[s]["seg"][k]["S"] for s in dc.SEEDS} for k in range(dc.SEGMENTS)]
    out["Sref"] = [{s: got[s]["seg"][k]["Sref"] for s in dc.SEEDS} for k in range(dc.SEGMENTS)]
    s6 = [v for v in out["S"][-1].values()]
    out["identity_kept"] = sum(1 for v in s6 if v is not None and v >= dc.T_IDENTITY) >= 2
    out["end_ab"] = [{s: got[s]["seg"][k]["end_ab"] for s in dc.SEEDS} for k in range(dc.SEGMENTS)]
    return out


def k_rules(res: dict, nz: dict, fixture: str, arm: str) -> dict | None:
    a, c0 = res["arms"].get(arm, {}).get(fixture), res["arms"].get("C0", {}).get(fixture)
    if a is None or c0 is None:
        return None
    out: dict = {}
    for m in METRICS:
        n6 = nz[fixture][m]["N6"]
        mean6 = a["metrics"][m]["D"][-1]["mean"]
        pairs = [(x, y) for x, y in zip(a["metrics"][m]["D"][-1]["values"], c0["metrics"][m]["D"][-1]["values"])
                 if x is not None and y is not None]  # fmt: skip
        effect = float(np.mean([x - y for x, y in pairs])) if pairs else None
        c0_dir = c0["metrics"][m]["verdict_A"]
        if c0_dir == "darkens":
            if effect is not None and effect > n6 and mean6 is not None and mean6 >= -n6:
                verdict = "stops it"
            elif effect is not None and effect > n6:
                verdict = "partly"
            else:
                verdict = "no"
        else:
            verdict = f"nothing to stop (C0 {c0_dir}); arm {a['metrics'][m]['verdict_A']}"
        out[m] = {"effect_vs_C0": effect, "pairs": len(pairs), "N6": n6, "verdict_C": verdict}
    attributable = [b["k"] for b, b0 in zip(a["bounce"], c0["bounce"]) if b["bounces"] and not b0["bounces"]]
    out["bounce_attributable"] = attributable
    out["without_bounce"] = not attributable
    out["S6_vs_C0"] = [float(np.mean([a["S"][k][s] - c0["S"][k][s] for s in dc.SEEDS
                                       if a["S"][k][s] is not None and c0["S"][k][s] is not None]))
                       if any(a["S"][k][s] is not None and c0["S"][k][s] is not None for s in dc.SEEDS) else None
                       for k in range(dc.SEGMENTS)]  # fmt: skip
    return out


def k2a_vs_k2(res: dict, nz: dict, fixture: str) -> dict | None:
    a, b = res["arms"].get("CK2a", {}).get(fixture), res["arms"].get("CK2", {}).get(fixture)
    if a is None or b is None:
        return None
    out = {}
    for m in METRICS:
        pairs = [(x, y) for x, y in zip(a["metrics"][m]["D"][-1]["values"], b["metrics"][m]["D"][-1]["values"])
                 if x is not None and y is not None]  # fmt: skip
        diff = float(np.mean([x - y for x, y in pairs])) if pairs else None
        n6 = nz[fixture][m]["N6"]
        out[m] = {"diff_K2a_minus_K2": diff, "N6": n6, "equal": None if diff is None else abs(diff) <= n6}
    return out


# --- cost ---------------------------------------------------------------------------------------------------------
def costs() -> dict:
    out: dict = {"render": {}, "edit_runs": {}}
    for arm, fixture, seed, k, _, rec in segments():
        if rec.get("arm") != arm:  # CK2's shared segment 1 is counted under CK2a
            continue
        key = f"{arm}/{'opening' if k == 1 else 'continuation'}"
        e = out["render"].setdefault(key, {"warm": [], "warm_new_prompt": [], "cold": [], "package": [], "adapter_load": [],
                                           "peak_reserved_gib": []})  # fmt: skip
        e["cold" if rec.get("cold") else "warm"].append(rec["wall_s"])
        if not rec.get("cold") and seed == dc.SEEDS[0]:  # addendum C2: the first job of a segment encodes a new prompt
            e["warm_new_prompt"].append(rec["wall_s"])
        e["package"].append(rec.get("package_s"))
        if rec.get("cold"):
            e["adapter_load"].append(rec.get("adapter_load_s"))
        e["peak_reserved_gib"].append(rec["result"]["peak_vram_reserved_bytes"] / 2**30)
    for run in sorted(dc.RUNS.glob("e-*/events.jsonl")):
        ev = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines() if line.strip()]
        t_load = next((x["t"] for x in ev if x.get("event") == "phase" and x.get("phase") == "loading"), None)
        t_render = next((x["t"] for x in ev if x.get("event") == "phase" and x.get("phase") == "rendering"), None)
        per = [x["seconds"] for x in ev if x.get("event") == "view_done"]
        result = json.loads((run.parent / "result.json").read_text(encoding="utf-8"))
        out["edit_runs"][run.parent.name] = {"load_s": None if None in (t_load, t_render) else round(t_render - t_load, 1),
                                             "per_image_s": per, "images": len(per), "wall_s": result["wall_s"]}  # fmt: skip
    for e in out["render"].values():
        for key in list(e):
            vals = [v for v in e[key] if v is not None]
            e[key] = {"median": round(float(np.median(vals)), 2) if vals else None, "values": [round(v, 2) for v in vals]}
    return out


def app_cost(c: dict) -> dict:
    """Per segment as the app would pay it (PREDECLARED 'Cost per segment')."""
    r = c["render"]
    loads = [v["load_s"] for v in c["edit_runs"].values() if v["load_s"] is not None]
    imgs = [s for v in c["edit_runs"].values() for s in v["per_image_s"]]
    load, img = (float(np.median(loads)) if loads else None), (float(np.median(imgs)) if imgs else None)
    warm = (r.get("C0/continuation") or {}).get("warm_new_prompt", {}).get("median")  # addendum C2
    pkg = (r.get("C0/continuation") or {}).get("package", {}).get("median")
    colds = [v for key in r for v in r[key]["cold"]["values"]]
    adapter = [v for key in r for v in r[key]["adapter_load"]["values"]]
    cold, adapter_load = (float(np.median(colds)) if colds else None), (float(np.median(adapter)) if adapter else None)
    ok = None not in (warm, pkg, load, img, cold, adapter_load)
    return {"image_load_s": load, "image_per_edit_s": img, "ltx_warm_s": warm, "ltx_cold_first_render_s": cold,
            "ltx_adapter_load_s": adapter_load, "package_s": pkg,
            "C0": round(warm + pkg, 1) if ok else None,
            "CK2": round(load + img + adapter_load + cold + pkg, 1) if ok else None,
            "CK2a": round(warm + pkg + (load + dc.SEGMENTS * img) / dc.SEGMENTS, 1) if ok else None}  # fmt: skip


# --- determinism checks against DK (information) ---------------------------------------------------------------------
def video_md5(path: Path) -> str:
    ffmpeg, _ = tools()
    out = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                          "-f", "md5", "-"], capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout  # fmt: skip
    return out.strip()


def dk_checks() -> dict:
    out: dict = {}
    for arm, fixture, seed, k, _, rec in segments():
        if k != 1 or rec.get("arm") != arm:
            continue
        dk_name = {"C0": "B0", "CK2a": "K2"}.get(arm)
        if dk_name is None:
            continue
        found = sorted(DK_RUNS.glob(f"*/{dk_name}_{fixture}_{seed}/render.mp4"))
        found = [p for p in found if json.loads((p.parent / "record.json").read_text(encoding="utf-8"))["request"]["prompt"]
                 == dc.prompt(fixture, 1)]  # fmt: skip
        if not found:
            continue
        mine, theirs = video_md5(Path(rec["action_path"])), video_md5(found[-1])
        row = {"dk": str(found[-1].relative_to(DK_RUNS)), "video_md5_equal": mine == theirs}
        if arm == "CK2a":
            dk_still = REPO / ".local" / "cache" / "darkness-dk" / "k2" / f"{fixture}_{seed}.png"
            mine_still = dc.edit_still(arm, fixture, seed, 1)
            row["edit_sha256_equal"] = (hashlib.sha256(dk_still.read_bytes()).hexdigest()
                                        == hashlib.sha256(mine_still.read_bytes()).hexdigest())  # fmt: skip
        out[f"{arm}/{fixture}_{seed}"] = row
    return out


# --- plots & sheets -----------------------------------------------------------------------------------------------------
def plot(path: Path, title: str, series: list[tuple[str, tuple[int, int, int], np.ndarray, bool]], ylabel: str,
         seg_len: int = dc.SEGMENT_FRAMES) -> None:  # fmt: skip
    """Line plot (Pillow) with segment boundaries: ``series`` = (label, colour, y per chain frame, dotted)."""
    w, h, l, r, t, b = 1400, 460, 64, 190, 30, 40
    ys = np.concatenate([s[2][~np.isnan(s[2])] for s in series if np.any(~np.isnan(s[2]))])
    lo, hi = float(np.floor(min(ys.min(), 0) - 1)), float(np.ceil(max(ys.max(), 0) + 1))
    nmax = max(len(s[2]) for s in series)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((l, 8), title, fill=(0, 0, 0))

    def px(i: float, y: float) -> tuple[float, float]:
        return l + (w - l - r) * i / max(nmax - 1, 1), t + (h - t - b) * (hi - y) / (hi - lo)

    for k in range(7):
        y = lo + (hi - lo) * k / 6
        _, yy = px(0, y)
        d.line([(l, yy), (w - r, yy)], fill=(232, 232, 232))
        d.text((6, yy - 6), f"{y:.1f}", fill=(80, 80, 80))
    _, y0 = px(0, 0.0)
    d.line([(l, y0), (w - r, y0)], fill=(150, 150, 150))
    for s in range(0, nmax + 1, seg_len):
        xx, _ = px(s, lo)
        d.line([(xx, t), (xx, h - b)], fill=(200, 200, 200))
        if s < nmax:
            d.text((xx + 4, h - b + 4), f"segment {s // seg_len + 1}", fill=(80, 80, 80))
    d.rectangle([l, t, w - r, h - b], outline=(120, 120, 120))
    d.text((l, h - 16), f"chain frame (24 fps, 288 per segment)   y: {ylabel}", fill=(80, 80, 80))
    for row, (label, colour, y, dotted) in enumerate(series):
        if dotted:
            for i, v in enumerate(y):
                if not np.isnan(v):
                    p = px(i, v)
                    d.ellipse([p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1], fill=colour)
        else:
            seg: list = []
            for i, v in enumerate(y):
                if np.isnan(v):
                    if len(seg) > 1:
                        d.line(seg, fill=colour, width=2)
                    seg = []
                else:
                    seg.append(px(i, v))
            if len(seg) > 1:
                d.line(seg, fill=colour, width=2)
        d.line([(w - r + 10, t + 10 + row * 16), (w - r + 30, t + 10 + row * 16)], fill=colour, width=3)
        d.text((w - r + 34, t + 4 + row * 16), label, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def chain_curves(clips: dict, chains: dict, arm: str, fixture: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    ch = chains[(arm, fixture, seed)]
    segs = [clips[(arm, fixture, seed, k)] for k in range(1, dc.SEGMENTS + 1)]
    frame = np.concatenate([np.array(c["L"]) for c in segs]) - ch["F0"]["frame"]
    face = np.concatenate([smooth_face(face_series(c), dc.SMOOTH, dc.FACE_SMOOTH_MIN) for c in segs])
    face = face - (ch["F0"]["face"] if ch["F0"]["face"] is not None else np.nan)
    return frame, face


def make_plots(clips: dict, chains: dict) -> list[str]:
    made = []
    plots = dc.READ / "plots"
    for fixture in dc.FIXTURES:
        for mi, metric in enumerate(METRICS):
            series = []
            for arm in ARM_ORDER:
                curves = [chain_curves(clips, chains, arm, fixture, s)[mi] for s in dc.SEEDS if (arm, fixture, s) in chains]
                if len(curves) == len(dc.SEEDS):
                    with np.errstate(all="ignore"):
                        series.append((f"{arm} (mean of 3)", ARM_COLORS[arm], np.nanmean(curves, axis=0), False))
            if series:
                label = "frame L* - F0" if metric == "frame" else "face skin L* - F0 (25-frame median)"
                path = plots / f"{fixture}_chain_overview_{metric}.png"
                plot(path, f"{fixture}: {label}, mean over seeds, per arm", series, label)
                made.append(str(path))
            for arm in ARM_ORDER:
                series = [(f"{arm} seed {s}", SEED_COLORS[s], chain_curves(clips, chains, arm, fixture, s)[mi], False)
                          for s in dc.SEEDS if (arm, fixture, s) in chains]  # fmt: skip
                if series:
                    path = plots / f"{fixture}_{arm}_{metric}.png"
                    plot(path, f"{arm} / {fixture}: {metric} L* - F0 per chain frame", series, f"{metric} dL*")
                    made.append(str(path))
    return made


def first_last(path: Path, idx: list[int]) -> dict[int, np.ndarray]:
    frames = decode_frames(path)
    return {i: frames[i] for i in idx}


def make_sheets(chains: dict) -> list[str]:
    made = []
    sheets = dc.READ / "sheets"
    recs = {(a, f, s, k): rec for a, f, s, k, _, rec in segments()}
    tile = (256, 149)
    for fixture in dc.FIXTURES:
        for arm in ARM_ORDER:
            rows = []
            for seed in dc.SEEDS:
                if (arm, fixture, seed) not in chains:
                    continue
                cells = []
                for k in range(1, dc.SEGMENTS + 1):
                    got = first_last(Path(recs[(arm, fixture, seed, k)]["action_path"]), [0, dc.SEGMENT_FRAMES - 1])
                    if k == 1:
                        cells.append(("F0 (opening f0)", got[0]))
                    cells.append((f"s{k} end f287", got[dc.SEGMENT_FRAMES - 1]))
                rows.append((f"{arm} {seed}", cells))
            if rows:
                path = sheets / f"{fixture}_{arm}_segment_ends.png"
                grid(rows, tile, path, row_label_w=90)
                made.append(str(path))
            if dc.ARMS[arm].end_frame is None:
                continue
            rows = []
            for seed in dc.SEEDS:
                cells = []
                for k in range(1, dc.SEGMENTS + 1):
                    rec = recs.get((arm, fixture, seed, k))
                    still = dc.edit_still(arm, fixture, seed, k)
                    if rec is None or not still.is_file():
                        continue
                    pic = (Path(rec["conditioning"].get("image") or rec["conditioning"].get("anchor"))
                           if arm == "CK2" else dc.fixture_png(fixture))  # fmt: skip
                    cells.append((f"s{k} picture", load_rgb(pic)))
                    cells.append((f"s{k} edit (pinned)", load_rgb(still)))
                if cells:
                    rows.append((f"{arm} {seed}", cells))
            if rows:
                path = sheets / f"{fixture}_{arm}_edits.png"
                grid(rows, tile, path, row_label_w=90)
                made.append(str(path))
    return made


# --- report ---------------------------------------------------------------------------------------------------------
def _f(v, nd: int = 2, sign: bool = True) -> str:  # noqa: ANN001
    if v is None:
        return "-"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _st(st: dict, nd: int = 1) -> str:
    if st["mean"] is None:
        vals = ", ".join(_f(v, nd) for v in st["values"])
        return f"- ({vals})"
    return f"{_f(st['mean'], nd)} [{_f(min(st['values']), nd)}..{_f(max(st['values']), nd)}]"


def tables(res: dict) -> str:
    L = ["## C0 chain noise N_k (max(range of C0's D_k over seeds, 1.0))", "",
         "| fixture | metric | N_1 | N_2 | N_3 | N_4 | N_5 | N_6 | DK single-opening N |", "|---|---|---|---|---|---|---|---|---|"]
    for fixture, e in res["noise"].items():
        for m, v in e.items():
            L.append(f"| {fixture} | {m} | " + " | ".join(_f(r["N"], sign=False) for r in v["per_segment"]) + f" | {v['dk_N']} |")
    for fixture in dc.FIXTURES:
        for m in METRICS:
            L += ["", f"## {fixture} / {m}: chain dL* vs F0 (mean [seed min..max])", "",
                  "| arm | D_1 | D_2 | D_3 | D_4 | D_5 | D_6 | rule A | onset | sumW (N_W) | sumH (N_H) | start | rule B |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for arm in ARM_ORDER:
                a = res["arms"].get(arm, {}).get(fixture)
                if a is None:
                    continue
                e = a["metrics"][m]
                L.append(f"| {arm} | " + " | ".join(_st(st) for st in e["D"]) + f" | {e['verdict_A']} | {e['onset'] or '-'} | "
                         f"{_st(e['sumW'])} ({_f(e['sumW']['N'], 1, False)}) | {_st(e['sumH'])} ({_f(e['sumH']['N'], 1, False)}) | "
                         f"{_st(e['start_term'])} | {e['verdict_B']} |")  # fmt: skip
            L += ["", f"### {fixture} / {m}: per segment within-drift W_k and hand-off jump H_k (mean [range])", "",
                  "| arm | W_1 | H_1 | W_2 | H_2 | W_3 | H_3 | W_4 | H_4 | W_5 | H_5 | W_6 | control J mean (sd) | all H mean (sd) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for arm in ARM_ORDER:
                a = res["arms"].get(arm, {}).get(fixture)
                if a is None:
                    continue
                e = a["metrics"][m]
                cells = []
                for k in range(dc.SEGMENTS):
                    cells.append(_st(e["W"][k]))
                    if k < dc.SEGMENTS - 1:
                        cells.append(_st(e["H"][k]))
                L.append(f"| {arm} | " + " | ".join(cells) + f" | {_f(e['control_J']['mean'])} ({_f(e['control_J']['sd'], sign=False)}) | "
                         f"{_f(e['all_H']['mean'])} ({_f(e['all_H']['sd'], sign=False)}) |")  # fmt: skip
            if m == "frame":
                L += ["", f"### {fixture}: hand-offs, frame L* vs F0 (tail of k / head of k+1) and the seam step", "",
                      "| arm | 1->2 | 2->3 | 3->4 | 4->5 | 5->6 |", "|---|---|---|---|---|---|"]
                for arm in ARM_ORDER:
                    a = res["arms"].get(arm, {}).get(fixture)
                    if a is None:
                        continue
                    e = a["metrics"][m]
                    L.append(f"| {arm} | " + " | ".join(f"{_f(e['tail_vs_F0'][k]['mean'], 1)} / {_f(e['head_next_vs_F0'][k]['mean'], 1)}; "
                                                       f"seam {_f(e['seam'][k]['mean'], 2)}" for k in range(dc.SEGMENTS - 1)) + " |")  # fmt: skip
    L += ["", "## Bounce (rule D): seeds bouncing per segment (frame dip / face dip per seed)", "",
          "| fixture | arm | s1 | s2 | s3 | s4 | s5 | s6 | attributable (K) |", "|---|---|---|---|---|---|---|---|---|"]
    for fixture in dc.FIXTURES:
        for arm in ARM_ORDER:
            a = res["arms"].get(arm, {}).get(fixture)
            if a is None:
                continue
            cells = []
            for b in a["bounce"]:
                dips = "; ".join(f"{_f(v['frame_dip'], 1)}/{_f(v['face_dip'], 1)}" for v in b["seeds"].values())
                cells.append(f"{b['count']}/3{' B' if b['bounces'] else ''} ({dips})")
            kr = res["k"].get(fixture, {}).get(arm)
            L.append(f"| {fixture} | {arm} | " + " | ".join(cells) + f" | {kr['bounce_attributable'] if kr else '-'} |")
    L += ["", "## Identity S at each segment end (seeds 1001 / 2002 / 3003; T = 0.307)", "",
          "| fixture | arm | s1 | s2 | s3 | s4 | s5 | s6 | keeps identity (S_6 >= T in 2 of 3) |", "|---|---|---|---|---|---|---|---|---|"]
    for fixture in dc.FIXTURES:
        for arm in ARM_ORDER:
            a = res["arms"].get(arm, {}).get(fixture)
            if a is None:
                continue
            L.append(f"| {fixture} | {arm} | " + " | ".join(" / ".join(_f(v, 2, False) for v in row.values()) for row in a["S"])
                     + f" | {a['identity_kept']} |")  # fmt: skip
    L += ["", "## K arms (rules C, D) and K2a vs K2", "", "| fixture | arm | metric | effect vs C0 at s6 | N_6 | rule C | without bounce |",
          "|---|---|---|---|---|---|---|"]
    for fixture, arms in res["k"].items():
        for arm, kr in arms.items():
            for m in METRICS:
                L.append(f"| {fixture} | {arm} | {m} | {_f(kr[m]['effect_vs_C0'])} | {_f(kr[m]['N6'], sign=False)} | {kr[m]['verdict_C']} | "
                         f"{kr['without_bounce']} {kr['bounce_attributable']} |")  # fmt: skip
    for fixture, v in res["k2a_vs_k2"].items():
        for m in METRICS:
            L.append(f"| {fixture} | K2a - K2 | {m} | {_f(v[m]['diff_K2a_minus_K2'])} | {_f(v[m]['N6'], sign=False)} | equal: {v[m]['equal']} | |")
    c = res["costs"]
    L += ["", "## Cost", "", "| render | warm median s | warm, new prompt, median s | cold s | adapter load s | package median s | peak reserved GiB |",
          "|---|---|---|---|---|---|---|"]
    for key, e in sorted(c["render"].items()):
        L.append(f"| {key} | {e['warm']['median']} | {e['warm_new_prompt']['median']} | {e['cold']['values']} | {e['adapter_load']['values']} | {e['package']['median']} | "
                 f"{e['peak_reserved_gib']['median']} |")  # fmt: skip
    L += ["", "| edit run | images | model load s | per image s (median) | wall s |", "|---|---|---|---|---|"]
    for key, e in c["edit_runs"].items():
        per = float(np.median(e["per_image_s"])) if e["per_image_s"] else None
        L.append(f"| {key} | {e['images']} | {e['load_s']} | {_f(per, 2, False)} | {e['wall_s']} |")
    ac = res["app_cost"]
    L += ["", f"App cost per segment (s): C0 {ac['C0']}, CK2 {ac['CK2']}, CK2a {ac['CK2a']} (inputs: {json.dumps(ac)})"]
    L += ["", "## Determinism vs DK (segment 1)", ""] + [f"* {k}: {json.dumps(v)}" for k, v in res["dk_checks"].items()]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--no-media", action="store_true", help="skip plots, sheets and the DK checks")
    args = ap.parse_args()
    th = load_thresholds()  # refuses a changed thresholds file (the frozen yardstick)
    assert float(th.identity["T"]) == dc.T_IDENTITY
    models = FaceModels()
    clips = measure_all(models, th.gate)
    table_ref = reference_embedding(models, load_rgb(dc.TABLE_SOURCE))
    chains = {}
    for arm in ARM_ORDER:
        for fixture in dc.ARMS[arm].fixtures:
            for seed in dc.SEEDS:
                ch = chain(clips, arm, fixture, seed, table_ref if fixture == "table" else None)
                if ch is not None:
                    chains[(arm, fixture, seed)] = ch
    nz = noise(chains)
    dc.READ.mkdir(parents=True, exist_ok=True)
    (dc.READ / "noise.json").write_text(json.dumps(nz, indent=1), encoding="utf-8")
    print(json.dumps({f: {m: [r["N"] for r in v["per_segment"]] for m, v in e.items()} for f, e in nz.items()}, indent=1))
    res: dict = {"noise": nz, "arms": {}, "k": {}, "k2a_vs_k2": {}, "thresholds_sha256": th.sha256,
                 "chains": {f"{a}/{f}_{s}": v for (a, f, s), v in chains.items()}}  # fmt: skip
    for arm in ARM_ORDER:
        for fixture in dc.FIXTURES:
            s = arm_summary(chains, nz, arm, fixture)
            if s is not None:
                res["arms"].setdefault(arm, {})[fixture] = s
    if args.noise_only:
        (dc.READ / "results_noise.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(tables({**res, "costs": {"render": {}, "edit_runs": {}}, "app_cost": app_cost({"render": {}, "edit_runs": {}}),
                      "dk_checks": {}}))  # fmt: skip
        return 0
    for fixture in dc.FIXTURES:
        for arm in ("CK2", "CK2a"):
            kr = k_rules(res, nz, fixture, arm)
            if kr is not None:
                res["k"].setdefault(fixture, {})[arm] = kr
        v = k2a_vs_k2(res, nz, fixture)
        if v is not None:
            res["k2a_vs_k2"][fixture] = v
    res["costs"] = costs()
    res["app_cost"] = app_cost(res["costs"])
    if not args.no_media:
        res["dk_checks"] = dk_checks()
        res["plots"] = make_plots(clips, chains)
        res["sheets"] = make_sheets(chains)
    else:
        res["dk_checks"] = {}
    (dc.READ / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    text = tables(res)
    (dc.READ / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
