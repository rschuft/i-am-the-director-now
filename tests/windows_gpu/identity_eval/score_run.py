"""Score I1 protocol runs with the frozen thresholds: identity, ageing, seams, cost, falsifiers, stage 1.

Usage::

    python -I tests/windows_gpu/identity_eval/score_run.py --out <dir> --run A=<run dir>[:<memwatch dir>] [--run B=...]
        [--cost-baseline A]

Per run and fixture: every published segment (``media/published/<bundle>/action.mp4``) scored at the
frozen sampling rate against the fixture's tracked image (identity S_k, and the other fixture's image for
the cross check), skin CIELAB and texture (segment 1 -> 6), the slice-E seam metrics of every join and the
file timeline (288 frames, one-frame PTS steps), the worker's render time and peak VRAM per segment, the
memwatch minimum available RAM per segment and whether the 6 GiB guard tripped. Stage 1 (the worker
hook's ``<job>.stage1.npy``, sampled at the same frames) is upscaled x2 (bicubic) to the output size and
scored the same way, then compared with the final frames at the same indices. Writes ``<out>/score.json``,
``<out>/score.md`` and contact sheets.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from identity_eval import protocol as P  # noqa: E402
from identity_eval.d5d import REFERENCE_IMAGES  # noqa: E402
from identity_eval.faces import FaceModels, cosine  # noqa: E402
from identity_eval.media_io import NO_WINDOW, decode_frames, load_rgb, tools  # noqa: E402
from identity_eval.metrics import join_metrics, reference_embedding, sample_indices, score_frames, summarize  # noqa: E402
from identity_eval.sheets import grid  # noqa: E402
from identity_eval.thresholds import load as load_thresholds  # noqa: E402
from identity_eval.verdict import ageing_verdict, identity_verdict, seam_verdict  # noqa: E402

GIB = float(1 << 30)


def timeline(path: Path) -> dict:
    """Video packet PTS of the file: count and the distinct steps in frames (one-frame steps expected)."""
    _, ffprobe = tools()
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout  # fmt: skip
    pts = sorted(float(v) for v in out.split() if v.strip())
    steps = np.round(np.diff(pts) * 24.0, 3)
    return {"packets": len(pts), "first_pts_s": pts[0] if pts else None, "step_frames": sorted({float(s) for s in steps})}


def red_fraction(rgb: np.ndarray, box: tuple[float, float, float, float] | None) -> float | None:
    """Share of red pixels in the neck band right under the face (face width, 0.6 face heights): the scarf
    falsifier. Narrow on purpose: a wider band reached the table fixture's red chairs (i1-chain-1 runs)."""
    if box is None:
        return None
    x, y, w, h = box
    hgt, wid = rgb.shape[:2]
    x0, x1 = int(max(0, x)), int(min(wid, x + w))
    y0, y1 = int(max(0, y + h)), int(min(hgt, y + 1.6 * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((hue <= 10) | (hue >= 160)) & (sat >= 70) & (val >= 30)
    return float(red.mean())


def degrade_like_stage1(frame: np.ndarray) -> np.ndarray:
    """A final frame through the stage-1 size and back (area down, bicubic up): the matched-resolution control."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def memwatch_phases(mw: Path | None) -> tuple[dict, dict]:
    if mw is None or not (mw / "summary.json").is_file():
        return {}, {}
    summary = json.loads((mw / "summary.json").read_text(encoding="utf-8"))
    return summary.get("phases", {}), {"guard": summary.get("guard"), "exit_code": summary.get("exit_code"),
                                       "min_available": summary.get("min_available"), "guard_gib": summary.get("guard_gib")}  # fmt: skip


def _epoch_rev(name: str) -> str:
    return "-".join(name.split("-")[:2])  # e0001-r000002


def score_run(run_dir: Path, mw: Path | None, models: FaceModels, refs: dict, th, sheets_dir: Path, arm: str) -> dict:  # noqa: ANN001
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    renders = [json.loads(line) for line in (run_dir / "renders.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_rev = {_epoch_rev(r["job_id"]): r for r in renders}
    phases, guard = memwatch_phases(mw)
    published = run_dir / "roots" / "media" / "published"
    gate = th.gate
    out = {"arm": arm, "run": str(run_dir), "protocol": run["protocol"], "gpu_bundle": run["gpu_bundle"], "disabled": run["disabled"], "code": run["code"],
           "thresholds_sha256": run["thresholds_sha256"], "memwatch": guard, "fixtures": {}}  # fmt: skip
    for fixture, chain in run["fixtures"].items():
        other = next(n for n in REFERENCE_IMAGES if n != fixture)
        frames_by_seg, segs = {}, []
        for seg in chain["segments"]:
            bundle = seg["bundle"]
            path = published / bundle / "action.mp4"
            frames = decode_frames(path)
            frames_by_seg[seg["segment"]] = frames
            idx = sample_indices(frames.shape[0], 24.0, th.sampling_fps)
            samples = score_frames(models, frames, idx, refs, gate)
            score = summarize(samples, int(frames.shape[0]), gate, list(refs))
            render = by_rev[_epoch_rev(bundle)]
            t = render["timings"]
            worker_s = sum(t.get(k, 0.0) for k in ("conditioning_ms", "diffusion_ms", "decode_ms", "encode_ms")) / 1000.0
            sizes = [s.size for s in samples if s.size is not None]
            reds = [red_fraction(frames[s.index], s.box) for s in samples]
            reds = [r for r in reds if r is not None]
            entry = {
                "segment": seg["segment"], "kind": seg["kind"], "bundle": bundle, "job": render["job_id"], "seed": render["seed"],
                "prompt_ok": seg["prompt_ok"], "frames": int(frames.shape[0]), "timeline": timeline(path),
                "identity": score.summary(), "S": score.s[fixture], "S_cross": score.s[other],
                "L": score.lightness, "C": score.chroma, "a": score.a, "b": score.b, "texture": score.texture,
                "face_size_median": float(np.median(sizes)) if sizes else None,
                "face_size_first_last": [sizes[0], sizes[-1]] if sizes else None,
                "red_under_face_median": float(np.median(reds)) if reds else None,
                "render_worker_s": round(worker_s, 2), "render_wall_s": render["wall_s"], "timings_ms": t,
                "peak_vram_gib": round(render["peak_vram_bytes"] / GIB, 2), "peak_vram_reserved_gib": round(render["peak_vram_reserved_bytes"] / GIB, 2),
                "min_available_gib": (phases.get(f"{fixture}-s{seg['segment']}") or {}).get("min_available"),
            }  # fmt: skip
            entry["_samples"] = samples
            stage1 = run_dir / "sidecar" / f"{render['job_id']}.stage1.npy"
            if stage1.is_file():
                s1 = np.load(stage1)
                s1_up = np.stack([cv2.resize(f, (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_CUBIC) for f in s1])
                s1_idx = list(range(s1_up.shape[0]))
                s1_samples = score_frames(models, s1_up, s1_idx, refs, gate)
                s1_score = summarize(s1_samples, int(s1.shape[0]) * 12, gate, list(refs))
                lowres = np.stack([degrade_like_stage1(frames[i]) for i in idx[: s1.shape[0]]])
                lr_samples = score_frames(models, lowres, list(range(lowres.shape[0])), refs, gate)
                lr_score = summarize(lr_samples, int(frames.shape[0]), gate, list(refs))
                pair, pair_lr = [], []
                for k, smp in zip(s1_idx, s1_samples):
                    final_i = k * 12
                    fin = next((x for x in samples if x.index == final_i), None)
                    if smp.kept and fin is not None and fin.kept:
                        a = models.embed(models.align(s1_up[k], models.detect(s1_up[k])[0]))
                        b = models.embed(models.align(frames[final_i], models.detect(frames[final_i])[0]))
                        pair.append(cosine(a, b))
                    if smp.kept and k < len(lr_samples) and lr_samples[k].kept:
                        a = models.embed(models.align(s1_up[k], models.detect(s1_up[k])[0]))
                        b = models.embed(models.align(lowres[k], models.detect(lowres[k])[0]))
                        pair_lr.append(cosine(a, b))
                entry["final_lowres"] = {"S": lr_score.s[fixture], "L": lr_score.lightness, "C": lr_score.chroma, "kept": lr_score.kept}
                entry["stage1"] = {"S": s1_score.s[fixture], "L": s1_score.lightness, "C": s1_score.chroma, "texture": s1_score.texture,
                                   "kept": s1_score.kept, "sampled": s1_score.sampled,
                                   "stage1_vs_final_cos_median": float(np.median(pair)) if pair else None, "pairs": len(pair),
                                   "stage1_vs_final_lowres_cos_median": float(np.median(pair_lr)) if pair_lr else None,
                                   "decode": json.loads((run_dir / "sidecar" / f"{render['job_id']}.stage1.json").read_text(encoding="utf-8"))}  # fmt: skip
                entry["_stage1_frames"] = s1_up
                entry["_stage1_samples"] = s1_samples
            segs.append(entry)
        joins = []
        for left, right in zip(segs, segs[1:]):
            j = join_metrics(frames_by_seg[left["segment"]], frames_by_seg[right["segment"]], int(th.seams["window"]))
            joins.append({"join": f"{left['segment']}-{right['segment']}", **j})
        seams = seam_verdict(joins, [s["frames"] for s in segs], th.seams)
        timeline_ok = all(s["timeline"]["step_frames"] == [1.0] and s["timeline"]["packets"] == th.seams["frames_per_segment"] for s in segs)
        S = [s["S"] for s in segs]
        identity = identity_verdict(S, float(th.identity["T"]), th.identity)
        first_k, last_k = int(th.ageing["first_segment"]), int(th.ageing["last_segment"])
        if len(segs) >= last_k:
            ageing = ageing_verdict(segs[first_k - 1], segs[last_k - 1], th.ageing)
        else:  # a shorter (diagnostic) run: the frozen comparison needs segment last_k; nothing else changes
            ageing = {"status": f"not run (needs segment {last_k}; the run has {len(segs)})", "passed": False,
                      "partial_run": True}
        fx = {"segments": segs, "joins": joins, "seams": seams, "timeline_ok": timeline_ok, "identity": identity, "ageing": ageing,
              "falsifiers": falsifiers(segs), "attribution": attribution(segs)}  # fmt: skip
        fx["sheets"] = write_sheets(sheets_dir, arm, fixture, segs, frames_by_seg, models)
        for s in segs:
            for k in [k for k in s if k.startswith("_")]:
                s.pop(k)
        out["fixtures"][fixture] = fx
    return out


def falsifiers(segs: list[dict]) -> dict:
    by = {s["kind"]: s for s in segs}
    pre = [s["red_under_face_median"] for s in segs if s["segment"] <= 3 and s["red_under_face_median"] is not None]
    scarf, neutral = by.get("scarf", {}), by.get("neutral", {})  # absent in a shorter (diagnostic) run
    before_move, end = scarf.get("face_size_median"), neutral.get("face_size_median")
    ratio = (end / before_move) if (end and before_move) else None
    red_end = neutral.get("red_under_face_median")
    return {
        "camera_face_size_ratio_end_vs_before_move": ratio,
        "camera_move_persists": ratio is not None and ratio <= P.FALSIFIERS["camera_face_ratio_max"],
        "red_under_face_before_scarf_max": max(pre) if pre else None,
        "red_under_face_after_scarf": scarf.get("red_under_face_median"),
        "red_under_face_end": red_end,
        "scarf_persists": red_end is not None and red_end >= P.FALSIFIERS["scarf_neck_red_min"],
        "criteria": P.FALSIFIERS,
        "note": "automatic indicators; the contact sheets are the judge"
                + ("" if "neutral" in by else "; a shorter run: the end-of-chain indicators are not measured"),
    }


def _decompose(final: list[float | None], stage1: list[float | None]) -> dict | None:
    """Split the change from segment 1 to the last segment into stage 2's part (in every continuation, the
    final frames minus that segment's own stage-1 frames, summed) and the rest, stage 1's part (what each
    stage 1 changed on top of the frames it continued from). Continuations without a measure in both are
    left out of stage 2's sum and listed; segment 1's own stage-2 change is reported as the offset."""
    if final[0] is None or final[-1] is None:
        return None
    total = final[-1] - final[0]
    used = [k for k in range(1, len(final)) if final[k] is not None and stage1[k] is not None]
    s2 = sum(final[k] - stage1[k] for k in used)
    s1 = total - s2
    return {"total": total, "stage1_part": s1, "stage2_part": s2, "stage1_fraction": (s1 / total) if total else None,
            "segments_in_stage2_sum": [k + 1 for k in used],
            "segment1_offset_stage1_minus_final": (stage1[0] - final[0]) if stage1[0] is not None else None}  # fmt: skip


def attribution(segs: list[dict]) -> dict | None:
    """Stage 1 against the final frames. ``matched`` compares stage 1 with the final frames taken through the
    stage-1 size and back (the same effective resolution), so SFace's resolution sensitivity cancels."""
    if not all("stage1" in s for s in segs):
        return None
    out = {}
    for key in ("S", "L"):
        stage1 = [s["stage1"][key] for s in segs]
        for name, final in (("full", [s[key] for s in segs]), ("matched", [s["final_lowres"][key] for s in segs])):
            d = _decompose(final, stage1)
            simple = None
            if final[0] is not None and final[-1] is not None and stage1[-1] is not None and final[-1] != final[0]:
                simple = (stage1[-1] - final[0]) / (final[-1] - final[0])
            out[f"{key}_{name}"] = {"final": final, "stage1": stage1, "decomposition": d, "last_segment_stage1_share": simple}
    out["stage1_vs_final_cos_median"] = [s["stage1"]["stage1_vs_final_cos_median"] for s in segs]
    out["stage1_vs_final_lowres_cos_median"] = [s["stage1"]["stage1_vs_final_lowres_cos_median"] for s in segs]
    return out


def write_sheets(sheets_dir: Path, arm: str, fixture: str, segs: list[dict], frames_by_seg: dict, models: FaceModels) -> dict:
    rows = []
    for s in segs:
        f = frames_by_seg[s["segment"]]
        cells = [(f"f{i}", f[i]) for i in (0, 72, 144, 216, f.shape[0] - 1)]
        rows.append((f"{arm} {fixture} s{s['segment']} {s['kind']}\nS={_f(s['S'])} L={_f(s['L'], 1)}", cells))
    frames_sheet = grid(rows, (256, 149), sheets_dir / f"frames_{arm}_{fixture}.png", row_label_w=190)
    face_rows = []
    ref = load_rgb(REFERENCE_IMAGES[fixture])
    ref_face = models.align(ref, models.detect(ref)[0])
    for s in segs:
        kept = [x for x in s["_samples"] if x.kept]
        pick = [kept[i] for i in np.linspace(0, len(kept) - 1, min(8, len(kept))).astype(int)] if kept else []
        f = frames_by_seg[s["segment"]]
        cells = [("reference", ref_face)]
        for x in pick:
            faces = models.detect(f[x.index])
            cells.append((f"f{x.index} {x.cos[fixture]:.2f}", models.align(f[x.index], faces[0]) if faces else None))
        face_rows.append((f"s{s['segment']} {s['kind']} S={_f(s['S'])}", cells))
    faces_sheet = grid(face_rows, (112, 112), sheets_dir / f"faces_{arm}_{fixture}.png")
    out = {"frames": str(frames_sheet), "faces": str(faces_sheet)}
    if all("_stage1_frames" in s for s in segs):
        s1_rows = []
        for s in segs:
            f, s1 = frames_by_seg[s["segment"]], s["_stage1_frames"]
            cells = []
            for k in (0, 6, 12, 18, s1.shape[0] - 1):
                cells += [(f"stage1 f{k * 12}", s1[k]), (f"final f{k * 12}", f[k * 12])]
            s1_rows.append((f"s{s['segment']} S1={_f(s['stage1']['S'])}\nS={_f(s['S'])}", cells))
        out["stage1"] = str(grid(s1_rows, (192, 112), sheets_dir / f"stage1_{arm}_{fixture}.png"))
    return out


def _f(v, nd: int = 2) -> str:  # noqa: ANN001
    return "-" if v is None else f"{v:.{nd}f}"


def render_md(result: dict) -> str:
    th = result["thresholds"]
    lines = [f"# I1 protocol scores (runs on {', '.join(sorted({r['protocol'] for r in result['runs'].values()}))}; falsifiers of {result['protocol']})", "",
             f"Thresholds `{th['sha256']}` (T = {th['T']}); runs: " + ", ".join(f"{a}: `{r['run']}`" for a, r in result["runs"].items()), ""]  # fmt: skip
    for arm, r in result["runs"].items():
        lines += [f"## Arm {arm}: `{r['gpu_bundle']}` (disabled overrides: `{r['disabled'] or 'none'}`), code {r['code']['commit'][:8]}",
                  f"memwatch: guard {'TRIPPED ' + str(r['memwatch'].get('guard')) if (r['memwatch'] or {}).get('guard') else 'not tripped'}, "
                  f"lowest available {((r['memwatch'] or {}).get('min_available') or {}).get('gib')} GiB", ""]  # fmt: skip
        for fixture, fx in r["fixtures"].items():
            lines += [f"### {arm} / {fixture}", "",
                      "| Seg | Kind | S_k | S cross | kept/sampled | L* | C* | texture gain | stage-1 S | stage-1 L* | stage1~final cos | render s (worker / wall) | peak VRAM GiB (alloc / reserved) | min avail GiB | face px | red under face |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            t1 = fx["segments"][0]["texture"]
            for s in fx["segments"]:
                s1 = s.get("stage1") or {}
                gain = (s["texture"] / t1) if (s["texture"] and t1) else None
                lines.append(
                    f"| {s['segment']} | {s['kind']} | {_f(s['S'], 3)} | {_f(s['S_cross'], 3)} | {s['identity']['kept']}/{s['identity']['sampled']} | "
                    f"{_f(s['L'], 1)} | {_f(s['C'], 1)} | {_f(gain)} | {_f(s1.get('S'), 3)} | {_f(s1.get('L'), 1)} | "
                    f"{_f(s1.get('stage1_vs_final_cos_median'), 3)} | {s['render_worker_s']} / {s['render_wall_s']} | "
                    f"{s['peak_vram_gib']} / {s['peak_vram_reserved_gib']} | {_f(s['min_available_gib'], 1)} | {_f(s['face_size_median'], 0)} | "
                    f"{_f(s['red_under_face_median'], 3)} |"
                )  # fmt: skip
            idv, agv, sv = fx["identity"], fx["ageing"], fx["seams"]
            lines += ["", f"- identity: **{'pass' if idv['passed'] else 'FAIL'}** (measurable {idv['measurable']}, below T {idv['below_T']}, drop {_f((idv['drop'] or {}).get('drop'), 3)})",
                      f"- ageing 1->6: **{agv['status']}** (L* {_f(agv.get('lightness_shift'), 2)}, C* {_f(agv.get('chroma_shift'), 2)}, texture gain {_f(agv.get('texture_gain'), 2)})",
                      f"- seams: **{'pass' if sv['passed'] else 'FAIL'}**, 288 frames each: {sv['frames_ok']}, file timeline one-frame steps: {fx['timeline_ok']}"]  # fmt: skip
            for j, v in zip(fx["joins"], sv["joins"]):
                lines.append(f"  - join {j['join']}: {j['join_step_luma']:.2f} vs median / p90 / max {j['within_step_median']:.2f} / "
                             f"{j['within_step_p90']:.2f} / {j['within_step_max']:.2f} ({j['join_over_median']:.2f}x) {'ok' if v['passed'] else 'FAIL'}")  # fmt: skip
            fa = fx["falsifiers"]
            lines.append(f"- falsifiers: camera move persists **{fa['camera_move_persists']}** (face size end / before the move "
                         f"{_f(fa['camera_face_size_ratio_end_vs_before_move'])}, needs <= {fa['criteria']['camera_face_ratio_max']}); scarf persists "
                         f"**{fa['scarf_persists']}** (neck red end {_f(fa['red_under_face_end'], 3)}, needs >= {fa['criteria']['scarf_neck_red_min']}; "
                         f"before the scarf max {_f(fa['red_under_face_before_scarf_max'], 3)}, scarf segment {_f(fa['red_under_face_after_scarf'], 3)})")  # fmt: skip
            at = fx["attribution"]
            if at:
                lines.append(f"- stage1~final cos (matched resolution) per segment: {' '.join(_f(v, 3) for v in at['stage1_vs_final_lowres_cos_median'])}")
                for key in ("S_full", "S_matched", "L_full", "L_matched"):
                    d = at[key]["decomposition"]
                    lines.append(f"- stage-1 attribution {key}: " + (f"total {d['total']:+.3f}, stage-1 part {d['stage1_part']:+.3f}, stage-2 part "
                                 f"{d['stage2_part']:+.3f} (segments {d['segments_in_stage2_sum']}), stage-1 fraction {_f(d['stage1_fraction'])}, segment-1 offset {_f(d['segment1_offset_stage1_minus_final'], 3)}"
                                 if d else "not decomposable (an unmeasurable segment)") + f"; last-segment stage-1 share {_f(at[key]['last_segment_stage1_share'])}"
                                 + f" (final {' '.join(_f(v, 3) for v in at[key]['final'])}; stage 1 {' '.join(_f(v, 3) for v in at[key]['stage1'])})")  # fmt: skip
            lines.append("- sheets: " + ", ".join(f"`{v}`" for v in fx["sheets"].values()))
            lines.append("")
    if result.get("comparison"):
        lines += ["## Cost against the baseline arm", ""] + [f"- {k}: {v}" for k, v in result["comparison"].items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="ARM=<run dir>[::<memwatch dir>]")
    ap.add_argument("--cost-baseline", default=None)
    args = ap.parse_args()
    th = load_thresholds()
    models = FaceModels()
    refs = {name: reference_embedding(models, load_rgb(path)) for name, path in REFERENCE_IMAGES.items()}
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = {"protocol": P.PROTOCOL_ID, "thresholds": {"sha256": th.sha256, "T": th.identity["T"]}, "runs": {}}
    for spec in args.run:
        arm, _, rest = spec.partition("=")
        run_dir, _, mw = rest.partition("::")
        result["runs"][arm] = score_run(Path(run_dir).resolve(), Path(mw).resolve() if mw else None, models, refs, th, out / "sheets", arm)
    if args.cost_baseline and args.cost_baseline in result["runs"]:
        base = result["runs"][args.cost_baseline]
        comparison = {}
        for arm, r in result["runs"].items():
            for fixture, fx in r["fixtures"].items():
                b = base["fixtures"][fixture]["segments"]
                ratios = [s["render_worker_s"] / bs["render_worker_s"] for s, bs in zip(fx["segments"], b)]
                seeds_same = [s["seed"] for s in fx["segments"]] == [s["seed"] for s in b]
                comparison[f"{arm}/{fixture}"] = (f"render time / {args.cost_baseline}: {', '.join(f'{x:.2f}' for x in ratios)} "
                                                  f"(continuations median {np.median(ratios[1:]):.2f}); same seeds as {args.cost_baseline}: {seeds_same}")  # fmt: skip
        result["comparison"] = comparison
    (out / "score.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "score.md").write_text(render_md(result), encoding="utf-8")
    print(render_md(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
