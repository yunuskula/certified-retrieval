"""Render deterministic standalone SVGs from the validated raw workers."""
import argparse
from statistics import median, mean

from .report import ROOT, load, ids, recall

NAVY, TEAL, RUST = "#18354c", "#007568", "#b3441a"


def draw(title, subtitle, data, labels, colors, maximum, unit):
    height = 155 + 46 * len(data)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" '
             f'width="920" height="{height}" font-family="Arial,sans-serif" fill="{NAVY}">',
             f'<title>{title}</title>', '<rect width="100%" height="100%" fill="#f7fafc"/>']

    def text(x, y, s, size=15, color=NAVY, weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}">{s}</text>')

    text(24, 34, title, 23, weight=700)
    text(24, 60, subtitle)
    for j, label in enumerate(labels):
        x = 170 + 360*j
        text(x, 95, label, 16, colors[j], 700)
        for i, (name, values) in enumerate(data.items()):
            y = 115 + 46*i
            if j == 0:
                text(24, y+15, name, 16)
            for width, fill in [(235, "#e1e9ef"), (235*values[j]/maximum, colors[j])]:
                parts.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="18" '
                             f'rx="2" fill="{fill}"/>')
            text(x+245, y+15, f"{values[j]:.3f}" if unit == "ms" else f"{values[j]:.3f}%",
                 15, colors[j], 700)
    text(24, height-17, f"Shared scale  0 – {maximum} {unit}     /     Source  evidence/raw", 14)
    return ("\n".join(parts) + "\n</svg>\n").encode()


def figures():
    records, _ = load(ROOT / "evidence/raw")
    times, quality = {}, {}
    for name, rows in records.items():
        times[name] = [median(s["ns"][m] for r in rows for s in r["samples"])/1e6
                       for m in ("exact", "certified")]
        r = rows[0]
        work = mean(r["evaluations"]["certified"])/r["params"]["n"]
        hit = recall(map(ids, r["rankings"]["shortlist"]), map(ids, r["gold"]))
        quality[name] = [100*work, 100*hit]
    yield "latency", draw("Blocked exact search had lower median latency in every case",
                          "Milliseconds per batch across all timed passes. Compare within each row.",
                          times, ["Exact", "Certified"], [NAVY, RUST], 8, "ms")
    yield "screening", draw("Screening work and retrieval quality",
                            "Less work is better on the left. Higher recall is better on the right.",
                            quality, ["Certified · rows scored exactly", "Shortlist · canonical recall@k"],
                            [TEAL, NAVY], 100, "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    for name, svg in figures():
        path = ROOT / "evidence" / (name + ".svg")
        if parser.parse_args().check:
            if path.read_bytes() != svg:
                raise ValueError("stale chart " + name)
        else:
            path.write_bytes(svg)
