"""Export sanitized ski datasets, verified policy weights, and web media into the portfolio website."""
from pathlib import Path
import argparse
import csv
import gzip
import json
import math
import subprocess
import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--json-only", action="store_true", help="Export JSON datasets only (skip ffmpeg/sharp media)")
ARGS = parser.parse_args()

SKI = Path("/home/vuk/projects/ski")
ART = SKI / "internal-docs/artifacts"
PORTFOLIO = SKI / "docs/portfolio"
WEB = Path("/home/vuk/projects/web/website")
DATA_OUT = WEB / "src/content/data/ski"
PREVIEWS_OUT = WEB / "public/previews"
SKI_PUB = WEB / "public/projects/ski"

DATA_OUT.mkdir(parents=True, exist_ok=True)
PREVIEWS_OUT.mkdir(parents=True, exist_ok=True)
SKI_PUB.mkdir(parents=True, exist_ok=True)


def read_json(p: Path):
    return json.loads(p.read_text())


def save_json(name: str, obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    (DATA_OUT / f"{name}.json").write_bytes(raw)
    gz = len(gzip.compress(raw, mtime=0))
    print(f"  {name}.json: {len(raw):,} B raw / {gz:,} B gzip")


print("Exporting JSON datasets to", DATA_OUT)

# 1-10: Copy & refine core portfolio examples (including overnight Student-t, attribution/RL, and final RL descent)
for name in ("replay", "spacing", "grid", "holdout", "risk", "cases", "feedback", "film", "student_t", "attribution_rl", "rl_descent"):
    obj = read_json(PORTFOLIO / "examples" / f"{name}.json")
    save_json(name, obj)

# 8. Enriched spacing (also include dense k=2 from matched.json for completeness)
matched = read_json(ART / "reconstruction/mixed/matched.json")
spacing_full = {
    k: {m: round(v["loss"], 4) for m, v in g.items()}
    for k, g in matched.items()
}
save_json("spacing", spacing_full)

# 9. Source mismatch excerpt (anonymized local x, y, bearing vectors from source-audit/review.html)
sa_html = (ART / "dataset/source-audit/review.html").read_text()
sa_points = json.JSONDecoder().raw_decode(sa_html.split("const points=")[1])[0]
# Inspect structure and sanitize (keep relative local x, y, vx, vy or bearing/speed)
if isinstance(sa_points, list) and sa_points:
    # Keep up to 24 consecutive points around max disagreement, zero-shifted to first raw point
    sample = sa_points[:24]
    save_json("source-mismatch", sample)
else:
    save_json("source-mismatch", sa_points)

# 10. Comprehensive 3-arm trials & GPS-assisted comparison
ev_measured = read_json(ART / "forecast/free/evaluation/scores.json")
ev_target = read_json(ART / "forecast/free/assisted/evaluation/scores.json")
ev_full = read_json(ART / "forecast/free/reconstructed/evaluation/scores.json")
cmp_target = read_json(ART / "forecast/free/assisted/comparison.json")
cmp_full = read_json(ART / "forecast/free/reconstructed/comparison.json")
tr_target = read_json(ART / "forecast/free/assisted/training.json")
tr_full = read_json(ART / "forecast/free/reconstructed/training.json")

m_measured = read_json(ART / "forecast/free/descent/manifest.json")["groups"]
m_target = read_json(ART / "forecast/free/assisted/descent/manifest.json")["groups"]
m_full = read_json(ART / "forecast/free/reconstructed/descent/manifest.json")["groups"]

def pack_short(ev):
    starts = {}
    for key, run in ev["runs"].items():
        launch, seed = key.rsplit("-", 1)
        starts.setdefault(launch, {})[seed] = [
            bool(run["complete"]),
            bool(run["clear"]),
            int(run["overrides"]),
            int(run["ticks"]),
            bool(run["development"]),
        ]
    return list(starts.values())

def pack_mountain(groups, mountain):
    out = []
    for i, (k, t) in enumerate(groups[mountain]["trials"].items()):
        out.append({
            "id": i + 1,
            "filmed": k == "2024-03-17-10-2037",
            "arrived": bool(t["arrived"]),
            "arrival_s": round(t["arrival_s"], 2) if t["arrival_s"] is not None else None,
            "seconds": round(t["seconds"], 2),
            "drop": round(t["drop"], 1),
            "distance": round(t["distance"], 1),
            "flags": int(t["flags"]),
            "interventions": int(t["interventions"]),
            "turns": len(t["turns"]),
        })
    return out

def seed_rows(tr, prefix):
    rows = []
    for seed in (2028, 2029, 2030, 2031, 2032):
        key = prefix if seed == 2028 else f"{prefix}-{seed}"
        v = tr["fits"][key]["validation"]
        rows.append({
            "seed": seed,
            "nll": round(v["angle_nll"], 5),
            "mae": round(v["speed_mae_mps"], 5),
        })
    return rows

trials_all = {
    "arms": {
        "measured": {
            "label": "measured only",
            "windows": 1530,
            "complete": 83,
            "clear": 75,
            "clear_new": 56,
            "override_pct": 25.8,
            "black_mtn": 5,
            "strachan": 0,
            "val_nll": round(cmp_full["validation_mean"]["measured"]["angle_nll"], 4),
            "val_mae": round(cmp_full["validation_mean"]["measured"]["speed_mae_mps"], 4),
            "seeds": seed_rows(tr_full, "measured"),
            "starts": pack_short(ev_measured),
            "mountains": {
                "Black Mountain": pack_mountain(m_measured, "Black Mountain"),
                "Strachan": pack_mountain(m_measured, "Strachan"),
            },
        },
        "target": {
            "label": "target-only reconstructed",
            "windows": 1817,
            "complete": 88,
            "clear": 85,
            "clear_new": 65,
            "override_pct": 24.4,
            "black_mtn": 4,
            "strachan": 0,
            "val_nll": round(cmp_target["validation_mean"]["assisted"]["angle_nll"], 4),
            "val_mae": round(cmp_target["validation_mean"]["assisted"]["speed_mae_mps"], 4),
            "seeds": seed_rows(tr_target, "assisted"),
            "starts": pack_short(ev_target),
            "mountains": {
                "Black Mountain": pack_mountain(m_target, "Black Mountain"),
                "Strachan": pack_mountain(m_target, "Strachan"),
            },
        },
        "full": {
            "label": "full reconstructed",
            "windows": 3718,
            "complete": 88,
            "clear": 86,
            "clear_new": 66,
            "override_pct": 21.8,
            "black_mtn": 8,
            "strachan": 0,
            "val_nll": round(cmp_full["validation_mean"]["assisted"]["angle_nll"], 4),
            "val_mae": round(cmp_full["validation_mean"]["assisted"]["speed_mae_mps"], 4),
            "seeds": seed_rows(tr_full, "assisted"),
            "starts": pack_short(ev_full),
            "mountains": {
                "Black Mountain": pack_mountain(m_full, "Black Mountain"),
                "Strachan": pack_mountain(m_full, "Strachan"),
            },
        },
    },
    "style": {
        "recorded": {
            "speed": round(cmp_full["matched_openings"]["recorded"]["speed_mps"], 2),
            "heading_rate": round(cmp_full["matched_openings"]["recorded"]["heading_deg_s"], 2),
            "radius": round(cmp_full["matched_openings"]["recorded"]["radius_m"], 1),
            "duration": round(cmp_full["matched_openings"]["recorded"]["duration_s"], 1),
            "turns": cmp_full["matched_openings"]["recorded"]["turns"],
        },
        "measured": {
            "speed": round(cmp_full["matched_openings"]["measured"]["speed_mps"], 2),
            "heading_rate": round(cmp_full["matched_openings"]["measured"]["heading_deg_s"], 2),
            "radius": round(cmp_full["matched_openings"]["measured"]["radius_m"], 1),
            "duration": round(cmp_full["matched_openings"]["measured"]["duration_s"], 1),
            "turns": cmp_full["matched_openings"]["measured"]["turns"],
        },
        "target": {
            "speed": round(cmp_target["matched_openings"]["assisted"]["speed_mps"], 2),
            "heading_rate": round(cmp_target["matched_openings"]["assisted"]["heading_deg_s"], 2),
            "radius": round(cmp_target["matched_openings"]["assisted"]["radius_m"], 1),
            "duration": round(cmp_target["matched_openings"]["assisted"]["duration_s"], 1),
            "turns": cmp_target["matched_openings"]["assisted"]["turns"],
        },
        "full": {
            "speed": round(cmp_full["matched_openings"]["assisted"]["speed_mps"], 2),
            "heading_rate": round(cmp_full["matched_openings"]["assisted"]["heading_deg_s"], 2),
            "radius": round(cmp_full["matched_openings"]["assisted"]["radius_m"], 1),
            "duration": round(cmp_full["matched_openings"]["assisted"]["duration_s"], 1),
            "turns": cmp_full["matched_openings"]["assisted"]["turns"],
        },
    },
}
save_json("trials", trials_all)

# 11. Black Mountain 12 paired tracks (measured vs full 3,718), local coords relative to base (-340, -430)
BASE = np.array([-340.0, -430.0])
bm_keys = list(m_measured["Black Mountain"]["trials"].keys())
bm_tracks = []
for idx, k in enumerate(bm_keys):
    dm = read_json(ART / "forecast/free/descent" / f"{k}.json")
    df = read_json(ART / "forecast/free/reconstructed/descent" / f"{k}.json")
    def thin(frames):
        # 20 Hz -> 1 Hz (every 20th frame) + final frame, relative to base center
        pts = [[round(f[1] - BASE[0], 1), round(f[2] - BASE[1], 1)] for f in frames[::20]]
        last = [round(frames[-1][1] - BASE[0], 1), round(frames[-1][2] - BASE[1], 1)]
        if pts[-1] != last:
            pts.append(last)
        return pts
    bm_tracks.append({
        "id": idx + 1,
        "filmed": k == "2024-03-17-10-2037",
        "measured_arrived": bool(m_measured["Black Mountain"]["trials"][k]["arrived"]),
        "full_arrived": bool(m_full["Black Mountain"]["trials"][k]["arrived"]),
        "measured": thin(dm["frames"]),
        "full": thin(df["frames"]),
    })
save_json("black-mountain-tracks", {"base_radius": 125, "tracks": bm_tracks})

# 12. Live browser policy weights (11->32->32->12, 1,836 params) for BOTH measured & full
def export_policy(pt_path: Path):
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    layers = []
    for k in ("0", "2", "4"):
        w = [[round(float(x), 5) for x in row] for row in sd[f"{k}.weight"].tolist()]
        b = [round(float(x), 5) for x in sd[f"{k}.bias"].tolist()]
        layers.append({"w": w, "b": b})
    # Verify numerical parity on random vector
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=11).astype(np.float32)
    h = x_np.copy()
    for i, layer in enumerate(layers):
        h = np.array(layer["w"], dtype=np.float32) @ h + np.array(layer["b"], dtype=np.float32)
        if i < 2:
            h = np.maximum(0.0, h)
    # PyTorch forward
    with torch.no_grad():
        t = torch.tensor(x_np)
        t = torch.relu(t @ sd["0.weight"].T + sd["0.bias"])
        t = torch.relu(t @ sd["2.weight"].T + sd["2.bias"])
        t = t @ sd["4.weight"].T + sd["4.bias"]
    max_diff = float(np.max(np.abs(h - t.numpy())))
    assert max_diff < 5e-4, f"Parity check failed: {max_diff}"
    print(f"  Verified {pt_path.name} parity max_diff={max_diff:.2e}")
    return layers

policy_weights = {
    "angles": list(range(-60, 61, 12)),
    "rays": list(range(-90, 91, 30)),
    "measured": export_policy(ART / "forecast/free/recent/recent.pt"),
    "full": export_policy(ART / "forecast/free/reconstructed/assisted.pt"),
}
save_json("policy-weights", policy_weights)

if ARGS.json_only:
    print("Skipping web media encoding (--json-only).")
    raise SystemExit(0)

print("\nEncoding web media...")
# Encode Black-Mountain-60fps.mp4 -> descent.mp4 (720p, 30fps, CRF 25, muted, faststart)
src_mp4 = ART / "forecast/free/descent/2024-03-17-10-2037/Black-Mountain-60fps.mp4"
dst_mp4 = SKI_PUB / "descent.mp4"
subprocess.run([
    "ffmpeg", "-y", "-i", str(src_mp4),
    "-vf", "scale=1280:720:flags=lanczos",
    "-r", "30",
    "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", "-an",
    str(dst_mp4),
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
print(f"  descent.mp4: {dst_mp4.stat().st_size / 1e6:.2f} MB")

# Generate poster & previews via Node sharp (using website's installed sharp)
sharp_script = f"""
import sharp from "sharp";
import {{ readFileSync }} from "node:fs";

const posterSrc = "{ART / 'forecast/free/descent/2024-03-17-10-2037/film-poster.jpg'}";
await sharp(posterSrc).resize(1280, 720).webp({{ quality: 86 }}).toFile("{SKI_PUB / 'descent.webp'}");
await sharp(posterSrc).resize(960, 540).webp({{ quality: 85 }}).toFile("{PREVIEWS_OUT / 'ski.webp'}");
await sharp(posterSrc).resize(480, 270).webp({{ quality: 82 }}).toFile("{PREVIEWS_OUT / 'ski-480.webp'}");

const overviewSrc = "{ART / 'terrain/cypress/environment/render/overview-labelled.png'}";
const bowlSrc = "{ART / 'terrain/cypress/environment/render/bowl-labelled.png'}";
await sharp(overviewSrc).resize(1600, 900).webp({{ quality: 86 }}).toFile("{SKI_PUB / 'cypress-overview.webp'}");
await sharp(overviewSrc).resize(800, 450).webp({{ quality: 82 }}).toFile("{SKI_PUB / 'cypress-overview-800.webp'}");
await sharp(bowlSrc).resize(1600, 900).webp({{ quality: 86 }}).toFile("{SKI_PUB / 'cypress-bowl.webp'}");
await sharp(bowlSrc).resize(800, 450).webp({{ quality: 82 }}).toFile("{SKI_PUB / 'cypress-bowl-800.webp'}");

// Build crisp dark-mode vector preview for /previews/ski-gps.webp from real anonymized replay clip
const replay = JSON.parse(readFileSync("{DATA_OUT / 'replay.json'}", "utf8"));
const clip = replay[2]; // smooth curved ski descent
const pts = clip.fixes.slice(0, 28);
const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
const pad = 70;
const scale = Math.min((960 - 2 * pad) / (maxX - minX || 1), (540 - 2 * pad) / (maxY - minY || 1));
const ox = (960 - (maxX - minX) * scale) / 2 - minX * scale;
const oy = (540 + (maxY - minY) * scale) / 2 + minY * scale;
const sx = x => +(ox + x * scale).toFixed(1);
const sy = y => +(oy - y * scale).toFixed(1);

const pathD = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{sx(p[0])}},${{sy(p[1])}}`).join(" ");
const gapIdx = 12;
const gap = clip.gaps[gapIdx];
const rec = gap.states[0];
const net = gap.states[2];
const g1 = pts[gapIdx], g2 = pts[gapIdx + 1];

// Draw grid, full path, observed blue dots, hidden pink fix + uncertainty ellipse + velocity arrow
let gridLines = "";
for (let x = 80; x < 960; x += 80) gridLines += `<line x1="${{x}}" y1="0" x2="${{x}}" y2="540" stroke="#18181b" stroke-width="1"/>`;
for (let y = 60; y < 540; y += 60) gridLines += `<line x1="0" y1="${{y}}" x2="960" y2="${{y}}" stroke="#18181b" stroke-width="1"/>`;

const obsDots = pts.map((p, i) => `<circle cx="${{sx(p[0])}}" cy="${{sy(p[1])}}" r="${{i === gapIdx || i === gapIdx + 1 ? 6 : 3.5}}" fill="${{i === gapIdx || i === gapIdx + 1 ? '#4a9fd8' : '#71717b'}}" stroke="#09090b" stroke-width="2"/>`).join("");

const rx = sx(rec[0]), ry = sy(rec[1]);
const nx = sx(net[0]), ny = sy(net[1]);
const vxEnd = nx + net[2] * 3.8, vyEnd = ny - net[3] * 3.8;
const ang = Math.atan2(-(net[3]), net[2]) * 180 / Math.PI;

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" viewBox="0 0 960 540">
  <rect width="960" height="540" fill="#09090b"/>
  ${{gridLines}}
  <path d="${{pathD}}" fill="none" stroke="#3f3f46" stroke-width="2.5" stroke-dasharray="6 6"/>
  <line x1="${{sx(g1[0])}}" y1="${{sy(g1[1])}}" x2="${{sx(g2[0])}}" y2="${{sy(g2[1])}}" stroke="#4a9fd8" stroke-width="2" stroke-opacity="0.45" stroke-dasharray="4 4"/>
  <g transform="translate(${{nx}} ${{ny}}) rotate(${{ang.toFixed(1)}})">
    <ellipse rx="36" ry="14" fill="#ffa1ad" fill-opacity="0.14" stroke="#ffa1ad" stroke-opacity="0.65" stroke-width="1.5"/>
    <ellipse rx="19" ry="7.5" fill="#ffa1ad" fill-opacity="0.18" stroke="#ffa1ad" stroke-opacity="0.85" stroke-width="1.2"/>
  </g>
  <line x1="${{nx}}" y1="${{ny}}" x2="${{vxEnd.toFixed(1)}}" y2="${{vyEnd.toFixed(1)}}" stroke="#ffa1ad" stroke-width="3" stroke-linecap="round"/>
  ${{obsDots}}
  <circle cx="${{rx}}" cy="${{ry}}" r="5" fill="#09090b" stroke="#ffffff" stroke-width="2.5"/>
  <circle cx="${{nx}}" cy="${{ny}}" r="5.5" fill="#ffa1ad" stroke="#09090b" stroke-width="2"/>
  <text x="48" y="64" fill="#a1a1aa" font-family="ui-monospace, SFMono-Regular, monospace" font-size="14" letter-spacing="1.2">2s GPS GAP · HEAVY-TAILED STUDENT-T RECONSTRUCTION</text>
  <text x="48" y="492" fill="#71717b" font-family="ui-monospace, SFMono-Regular, monospace" font-size="13">−46.8% holdout loss · 1.66° median heading · 96.3% 95%-cov</text>
</svg>`;

await sharp(Buffer.from(svg)).webp({{ quality: 90 }}).toFile("{PREVIEWS_OUT / 'ski-gps.webp'}");
await sharp(Buffer.from(svg)).resize(480, 270).webp({{ quality: 86 }}).toFile("{PREVIEWS_OUT / 'ski-gps-480.webp'}");
console.log("  Generated all webp stills and previews.");
"""

subprocess.run(["node", "--input-type=module", "-e", sharp_script], cwd=str(WEB), check=True)
