import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "sample_data" / "toy_sequence.json"
OUTPUT_DIR = ROOT / "report_outputs"


def load_sequence():
    return json.loads(INPUT_JSON.read_text(encoding="utf-8"))


def center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def distance(a, b):
    ax, ay = a
    bx, by = b
    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


def build_rows(sequence):
    rows = []
    for frame in sequence["frames"]:
        person = frame["people"][0]
        obj = frame["objects"][0]
        pc = center(person["bbox"])
        oc = center(obj["bbox"])
        rows.append(
            {
                "frame": frame["frame_index"],
                "person_center_x": round(pc[0], 4),
                "person_center_y": round(pc[1], 4),
                "object_center_x": round(oc[0], 4),
                "object_center_y": round(oc[1], 4),
                "distance": round(distance(pc, oc), 4),
                "risk_label": float(frame["labels"]["risk_scores"]["101"]),
                "unattended_label": 1 if 101 in frame["labels"]["unattended_object_ids"] else 0,
                "has_owner_pair": 1 if frame["labels"]["owner_pairs"] else 0,
            }
        )
    return rows


def polyline_points(values, x0, y0, w, h, vmin=None, vmax=None):
    if not values:
        return ""
    if vmin is None:
        vmin = min(values)
    if vmax is None:
        vmax = max(values)
    rng = max(vmax - vmin, 1e-9)
    pts = []
    for idx, value in enumerate(values):
        x = x0 + (w * idx / max(len(values) - 1, 1))
        y = y0 + h - ((value - vmin) / rng) * h
        pts.append(f"{x:.2f},{y:.2f}")
    return " ".join(pts)


def write_text(path: Path, content: str):
    path.write_text(content, encoding="utf-8")


def generate_pipeline_svg():
    boxes = [
        ("1. Input Sequence", "Tracked people, object, zones, labels"),
        ("2. Temporal Features", "Proximity, separation trend, motion, dwell"),
        ("3. Graph Builder", "Person, object, zone nodes with edge features"),
        ("4. Intent-GNN", "Shared embeddings and joint reasoning"),
        ("5. Outputs", "Unattended score, owner candidates, risk"),
        ("6. Postprocess", "Re-attendance suppression and pre-emptive alert"),
    ]
    width = 1500
    height = 320
    box_w = 210
    box_h = 110
    gap = 28
    start_x = 30
    y = 90
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f4ec"/>',
        '<text x="30" y="42" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#1f2937">Intent-GNN Pipeline Overview</text>',
        '<text x="30" y="66" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">Report-ready summary of the implemented toy-sequence pipeline</text>',
    ]
    colors = ["#dbeafe", "#dcfce7", "#fde68a", "#fecaca", "#ddd6fe", "#fbcfe8"]
    for i, (title, body) in enumerate(boxes):
        x = start_x + i * (box_w + gap)
        parts.append(
            f'<rect x="{x}" y="{y}" rx="18" ry="18" width="{box_w}" height="{box_h}" fill="{colors[i]}" stroke="#334155" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x + 16}" y="{y + 30}" font-size="18" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#0f172a">{escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 16}" y="{y + 58}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#1e293b">{escape(body)}</text>'
        )
        if i < len(boxes) - 1:
            x1 = x + box_w
            x2 = x + box_w + gap - 8
            parts.append(f'<line x1="{x1}" y1="{y + 55}" x2="{x2}" y2="{y + 55}" stroke="#475569" stroke-width="3"/>')
            parts.append(
                f'<polygon points="{x2}, {y + 55} {x2 - 14}, {y + 47} {x2 - 14}, {y + 63}" fill="#475569"/>'
            )
    parts.append("</svg>")
    write_text(OUTPUT_DIR / "pipeline_overview.svg", "\n".join(parts))


def generate_timeline_svg(rows):
    width = 1200
    height = 680
    chart_x = 80
    chart_y = 110
    chart_w = 1020
    chart_h = 220
    dist_values = [row["distance"] for row in rows]
    risk_values = [row["risk_label"] for row in rows]
    points_dist = polyline_points(dist_values, chart_x, chart_y, chart_w, chart_h)
    points_risk = polyline_points(risk_values, chart_x, chart_y + 320, chart_w, chart_h, 0.0, 1.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        '<text x="80" y="48" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Toy Sequence Temporal Behavior</text>',
        '<text x="80" y="74" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">Frames 0 to 9 show the person moving away while risk and unattended labels rise</text>',
    ]

    for y, title in [(chart_y, "Person-object center distance"), (chart_y + 320, "Risk label")]:
        parts.append(f'<rect x="{chart_x}" y="{y}" width="{chart_w}" height="{chart_h}" fill="#ffffff" stroke="#cbd5e1"/>')
        parts.append(f'<text x="{chart_x}" y="{y - 16}" font-size="18" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#1f2937">{title}</text>')
        for i in range(6):
            gy = y + i * (chart_h / 5)
            parts.append(f'<line x1="{chart_x}" y1="{gy}" x2="{chart_x + chart_w}" y2="{gy}" stroke="#e5e7eb" stroke-width="1"/>')

    for idx, row in enumerate(rows):
        x = chart_x + chart_w * idx / max(len(rows) - 1, 1)
        parts.append(f'<line x1="{x}" y1="{chart_y}" x2="{x}" y2="{chart_y + chart_h}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<line x1="{x}" y1="{chart_y + 320}" x2="{x}" y2="{chart_y + 320 + chart_h}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{x - 8}" y="{chart_y + chart_h + 24}" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#334155">F{row["frame"]}</text>')
        parts.append(f'<text x="{x - 8}" y="{chart_y + 320 + chart_h + 24}" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#334155">F{row["frame"]}</text>')
        if row["unattended_label"]:
            parts.append(f'<rect x="{x - 10}" y="{chart_y + chart_h + 32}" width="20" height="12" fill="#ef4444" rx="4"/>')

    parts.append(f'<polyline points="{points_dist}" fill="none" stroke="#2563eb" stroke-width="4"/>')
    parts.append(f'<polyline points="{points_risk}" fill="none" stroke="#dc2626" stroke-width="4"/>')

    for idx, row in enumerate(rows):
        x1 = chart_x + chart_w * idx / max(len(rows) - 1, 1)
        y1 = chart_y + chart_h - ((row["distance"] - min(dist_values)) / max(max(dist_values) - min(dist_values), 1e-9)) * chart_h
        y2 = chart_y + 320 + chart_h - row["risk_label"] * chart_h
        parts.append(f'<circle cx="{x1}" cy="{y1}" r="5" fill="#2563eb"/>')
        parts.append(f'<circle cx="{x1}" cy="{y2}" r="5" fill="#dc2626"/>')

    parts.extend(
        [
            '<text x="910" y="92" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#2563eb">Blue: separation distance</text>',
            '<text x="910" y="412" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#dc2626">Red: risk label</text>',
            '<text x="80" y="646" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#991b1b">Red markers below the top chart indicate frames labeled unattended</text>',
        ]
    )
    parts.append("</svg>")
    write_text(OUTPUT_DIR / "toy_sequence_timeline.svg", "\n".join(parts))


def generate_trajectory_svg(sequence, rows):
    width = 980
    height = 700
    pad = 90
    plot_w = 760
    plot_h = 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="90" y="46" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Toy Sequence Spatial Trajectory</text>',
        '<text x="90" y="72" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">Normalized coordinates from the JSON sequence</text>',
        f'<rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="#ffffff" stroke="#cbd5e1"/>',
    ]

    for i in range(6):
        x = pad + i * plot_w / 5
        y = pad + i * plot_h / 5
        parts.append(f'<line x1="{x}" y1="{pad}" x2="{x}" y2="{pad + plot_h}" stroke="#e5e7eb"/>')
        parts.append(f'<line x1="{pad}" y1="{y}" x2="{pad + plot_w}" y2="{y}" stroke="#e5e7eb"/>')

    def to_xy(cx, cy):
        return (pad + cx * plot_w, pad + (1.0 - cy) * plot_h)

    for zone in sequence["zones"]:
        pts = []
        for px, py in zone["polygon"]:
            x, y = to_xy(px, py)
            pts.append(f"{x:.2f},{y:.2f}")
        fill = "#fee2e2" if zone["zone_type"] == "exit" else "#dcfce7"
        parts.append(f'<polygon points="{" ".join(pts)}" fill="{fill}" opacity="0.8" stroke="#64748b"/>')
        cx = sum(p[0] for p in zone["polygon"]) / len(zone["polygon"])
        cy = sum(p[1] for p in zone["polygon"]) / len(zone["polygon"])
        tx, ty = to_xy(cx, cy)
        parts.append(f'<text x="{tx - 22:.2f}" y="{ty:.2f}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#0f172a">{escape(zone["zone_id"])}</text>')

    person_points = []
    object_points = []
    for row in rows:
        px, py = to_xy(row["person_center_x"], row["person_center_y"])
        ox, oy = to_xy(row["object_center_x"], row["object_center_y"])
        person_points.append((px, py, row["frame"]))
        object_points.append((ox, oy, row["frame"]))

    parts.append(
        '<polyline points="{}" fill="none" stroke="#2563eb" stroke-width="4"/>'.format(
            " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in person_points)
        )
    )
    parts.append(
        '<polyline points="{}" fill="none" stroke="#d97706" stroke-width="4"/>'.format(
            " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in object_points)
        )
    )

    def add_label(x, y, text, fill, text_fill, dx, dy):
        tx = x + dx
        ty = y + dy
        label_w = 28
        label_h = 18
        rect_x = tx - 4
        rect_y = ty - 13
        parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{tx:.2f}" y2="{ty - 2:.2f}" stroke="{fill}" stroke-width="1.5" opacity="0.8"/>')
        parts.append(f'<rect x="{rect_x:.2f}" y="{rect_y:.2f}" width="{label_w}" height="{label_h}" rx="5" fill="#ffffff" stroke="{fill}" stroke-width="1.2"/>')
        parts.append(f'<text x="{tx:.2f}" y="{ty:.2f}" font-size="11" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="{text_fill}">{text}</text>')

    for idx, (x, y, frame) in enumerate(person_points):
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="#2563eb"/>')
        dx = 12 if idx % 2 == 0 else -34
        dy = -14 if idx % 3 != 1 else -28
        add_label(x, y, f"P{frame}", "#2563eb", "#1e3a8a", dx, dy)

    for idx, (x, y, frame) in enumerate(object_points):
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="#d97706"/>')
        dx = 12 if idx % 2 == 0 else -34
        dy = 26 if idx % 3 != 1 else 40
        add_label(x, y, f"O{frame}", "#d97706", "#92400e", dx, dy)

    parts.extend(
        [
            '<text x="90" y="648" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#2563eb">Blue path: person center trajectory</text>',
            '<text x="340" y="648" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#d97706">Orange path: object center trajectory</text>',
        ]
    )
    parts.append("</svg>")
    write_text(OUTPUT_DIR / "toy_sequence_trajectory.svg", "\n".join(parts))


def generate_summary_files(rows):
    csv_lines = [
        "frame,person_center_x,person_center_y,object_center_x,object_center_y,distance,risk_label,unattended_label,has_owner_pair"
    ]
    for row in rows:
        csv_lines.append(
            "{frame},{person_center_x},{person_center_y},{object_center_x},{object_center_y},{distance},{risk_label},{unattended_label},{has_owner_pair}".format(
                **row
            )
        )
    write_text(OUTPUT_DIR / "toy_sequence_frame_summary.csv", "\n".join(csv_lines))

    md = [
        "# Report Summary",
        "",
        "## What The Toy Sequence Shows",
        "",
        "- One person starts close to one bag and then moves steadily away.",
        "- The bag stays almost fixed in place.",
        "- From frame 4 onward, the bag is labeled as unattended.",
        "- The risk label also rises from 0.70 to 0.97 in the final frames.",
        "",
        "## Why The Model Output Becomes High",
        "",
        "- The temporal window captures increasing person-object separation.",
        "- The object remains present while the person leaves the scene.",
        "- Later labels in the sequence reinforce unattended and high-risk behavior.",
        "",
        "## Final Inference Example",
        "",
        "```text",
        "{'object_track_id': 101, 'unattended_probability': 0.7687, 'risk_score': 0.6761, 'suppressed_by_reattendance': False, 'preemptive_alert': False, 'owner_candidates': []}",
        "```",
        "",
        "## Frame Table",
        "",
        "| Frame | Distance | Risk Label | Unattended | Owner Pair |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        md.append(
            f"| {row['frame']} | {row['distance']:.4f} | {row['risk_label']:.2f} | {row['unattended_label']} | {row['has_owner_pair']} |"
        )
    write_text(OUTPUT_DIR / "report_summary.md", "\n".join(md))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sequence = load_sequence()
    rows = build_rows(sequence)
    generate_pipeline_svg()
    generate_timeline_svg(rows)
    generate_trajectory_svg(sequence, rows)
    generate_summary_files(rows)
    print("Generated:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.name)


if __name__ == "__main__":
    main()
