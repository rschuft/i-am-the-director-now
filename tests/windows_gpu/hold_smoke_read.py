"""H1 smoke, read afterwards (CPU, not a test module): segment-end tone and identity vs the opening, contact sheets.

usage: .venv\\Scripts\\python.exe -I tests\\windows_gpu\\hold_smoke_read.py --out <the smoke's out dir> --sheets <dir>

Reads ``<out>/smoke.json`` and the published segments. Measures every segment with DC's measure (read only:
``dev/darkness_dc/analyze.py`` ``measure_clip`` on the frozen I1 yardstick, ``dev/identity_eval``, thresholds hash
checked on load) and reports, as DC does for its chains: D_k = the segment's end window (its last 24 frames) minus the
opening's frame 0, whole-frame mean L* and gated face skin L*; S_k = the median SFace cosine of the end window's kept
faces to the opening's frame-0 face. Information only (no rule): set beside DC's CK2a / C0 and AM's klein chain.
Contact sheets: per segment the hold reference, the end still and the segment's last frame (its committed anchor);
and the segment ends in a row. Writes ``<out>/read.json`` and ``<sheets>/*.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DC_DIR = REPO / "dev" / "darkness_dc"
sys.path.insert(0, str(DC_DIR))

import analyze as dca  # noqa: E402  (DC's measures, read only; it puts dev/ and dev/darkness_dk on the path)
import dc  # noqa: E402
from identity_eval.faces import FaceModels  # noqa: E402
from identity_eval.media_io import load_rgb  # noqa: E402
from identity_eval.sheets import grid  # noqa: E402
from identity_eval.thresholds import load as load_thresholds  # noqa: E402

# DC's / AM's table chain means (D frame, D face) per segment, for the side-by-side (dev/anchor_am/RESULTS.md M1).
DC_TABLE = {
    "C0": {"frame": (1.8, 3.5, 3.0, 4.3, 6.0, 6.6), "face": (-8.0, -1.4, -10.7, -19.0, -33.5, -38.1)},
    "CK2a": {"frame": (1.7, 1.8, 1.7, 1.8, 1.2, 1.5), "face": (2.6, 0.8, 2.8, 0.0, 0.6, 3.4)},
    "AK": {"frame": (3.0, 3.5, 3.8, 2.7, 2.5, 2.6), "face": (-8.7, -2.5, -1.1, -8.8, -2.3, -4.5)},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheets", type=Path, required=True)
    args = ap.parse_args()
    smoke = json.loads((args.out / "smoke.json").read_text(encoding="utf-8"))
    media = Path(smoke["media_root"])
    th = load_thresholds()  # refuses a changed thresholds file (the frozen yardstick)
    models = FaceModels()
    clips, rows = [], []
    for seg in smoke["segments"]:
        bundle = media / "published" / seg["bundle_id"]
        clip = dca.measure_clip(models, th.gate, bundle / "action.mp4")
        clips.append(clip)
    f0 = {"frame": float(clips[0]["L"][0])}
    f0["face"], emb0 = dca.face_start(clips[0])
    ref = None if emb0 is None else np.array(emb0)
    lo, hi = dc.END
    for seg, clip in zip(smoke["segments"], clips, strict=True):
        end = {"frame": dca.frame_window(clip, lo, hi), "face": dca.face_window(clip, lo, hi)}
        embs = [np.array(f["e"]) for f in clip["face"][lo:hi] if f["k"] and f.get("e") is not None]
        s = float(np.median([float(np.dot(e, ref)) for e in embs])) if ref is not None and len(embs) >= dc.FACE_NEED else None
        rows.append({"name": seg["name"], "held": seg["held"], "reason": seg["reason"],
                     "D_frame": dca.sub(end["frame"], f0["frame"]), "D_face": dca.sub(end["face"], f0["face"]),
                     "S": s, "S_kept": len(embs), "S_ge_T": None if s is None else s >= float(th.identity["T"]),
                     "face_kept": int((~np.isnan(dca.face_series(clip))).sum())})  # fmt: skip
    args.sheets.mkdir(parents=True, exist_ok=True)
    sheet_rows = []
    ends = []
    for seg in smoke["segments"]:
        bundle = media / "published" / seg["bundle_id"]
        anchor = load_rgb(bundle / "anchor.png")
        ref_path = (seg.get("reference") or {}).get("path")
        cells = [("hold reference" + ("" if not seg.get("reference") else f" ({seg['reference']['source']})"),
                  load_rgb(Path(ref_path)) if ref_path and Path(ref_path).is_file() else None),
                 ("end still", load_rgb(Path(seg["still_path"])) if seg.get("still_path") else None),
                 ("segment end (anchor)", anchor)]  # fmt: skip
        label = f"{seg['name']} {'held' if seg['held'] else 'not held'}"
        sheet_rows.append((label, cells))
        ends.append((f"{seg['name']} {'H' if seg['held'] else '-'}", anchor))
    opening = load_rgb(media.parent / "opening.png") if (media.parent / "opening.png").is_file() else None
    sheets = [str(grid(sheet_rows, (384, 224), args.sheets / "segments_reference_still_end.png")),
              str(grid([("opening + ends", [("opening", opening), *ends])], (256, 150), args.sheets / "segment_ends.png"))]
    result = {"F0": f0, "thresholds_sha256": th.sha256, "T": float(th.identity["T"]), "segments": rows,
              "dc_table": DC_TABLE, "sheets": sheets}  # fmt: skip
    (args.out / "read.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for r in rows:
        f = lambda v: "n/a" if v is None else f"{v:+.2f}"  # noqa: E731
        print(f"{r['name']}: held={r['held']} D_frame {f(r['D_frame'])} D_face {f(r['D_face'])} "
              f"S {('n/a' if r['S'] is None else f'{r['S']:.2f}')} ({r['S_kept']} faces)", flush=True)  # fmt: skip
    print("sheets:", *sheets, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
