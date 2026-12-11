"""Draw docs/assets/benchmarks-{light,dark}.svg, the README's benchmark chart.

Every value is copied from docs/BENCHMARKS.md, all-questions columns (LongMemEval-S all 500, LoCoMo all 1,540,
BEAM-1M 700), so that the question sets match mem0's published platform numbers. Run from the repo root:

    python docs/assets/make_benchmark_chart.py
"""
from __future__ import annotations

from pathlib import Path

# (label, score, ci_low, ci_high, series). ci None = a published number without an interval.
PANELS = [
    ("LongMemEval-S · all 500 questions", [
        ("OPM (fast mode)", 90.2, 87.6, 92.6, "opm"),
        ("OPM first alpha", 81.4, 78.0, 84.8, "alpha"),
        ("RAG, same model", 73.2, 69.2, 77.0, "rag"),
        ("mem0 platform, published *", 94.4, None, None, "mem0p"),
    ]),
    ("LoCoMo · all 1,540 questions (categories 1–4)", [
        ("OPM (fast mode)", 89.4, 87.8, 90.8, "opm"),
        ("OPM first alpha", 84.4, 82.5, 86.1, "alpha"),
        ("mem0 open-source, same model", 81.8, 79.9, 83.8, "mem0"),
        ("RAG, same model", 76.7, 74.5, 78.7, "rag"),
        ("mem0 platform, published *", 92.5, None, None, "mem0p"),
    ]),
    ("BEAM-1M · 700 questions", [
        ("OPM (fast mode)", 65.2, 62.5, 68.0, "opm"),
        ("OPM first alpha", 62.2, 59.5, 65.1, "alpha"),
        ("RAG, same model", 58.1, 55.1, 61.0, "rag"),
        ("mem0 platform, published *", 64.1, None, None, "mem0p"),
    ]),
]

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", axis="#bdbdbd",
                  opm="#257de0", mem0="#f47230", rag="#00b894", alpha="#8c8c8c"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#2a2f36", axis="#4a5059",
                 opm="#338ced", mem0="#e76624", rag="#00a888", alpha="#8c8c8c"),
}

W, LABEL_W, RIGHT = 860, 250, 70
X0, X1 = 50.0, 100.0
ROW, PANEL_GAP, TITLE_H, TOP, BOTTOM = 26, 22, 26, 54, 80


def x(v: float) -> float:
    return LABEL_W + (v - X0) / (X1 - X0) * (W - LABEL_W - RIGHT)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def draw(theme: str) -> str:
    t = THEMES[theme]
    n_rows = sum(len(rows) for _, rows in PANELS)
    h = TOP + len(PANELS) * (TITLE_H + PANEL_GAP) + n_rows * ROW + BOTTOM
    font = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" {font} '
         f'role="img" aria-labelledby="t d">',
         '<title id="t">OPM benchmark scores with 95% confidence intervals</title>',
         '<desc id="d">Accuracy on LongMemEval-S, LoCoMo and BEAM-1M for OPM, its first alpha, mem0 open-source and RAG, '
         'all with DeepSeek V4.1 Flash answering, plus mem0\'s published managed-platform numbers. '
         'The same values are in the tables in the README.</desc>',
         f'<rect width="{W}" height="{h}" fill="{t["surface"]}"/>',
         f'<text x="16" y="24" font-size="15" font-weight="600" fill="{t["text"]}">Score (%), 95% CI. '
         f'Every row except the mem0 platform uses DeepSeek V4.1 Flash to answer.</text>',
         f'<text x="16" y="42" font-size="12" fill="{t["muted"]}">Primary judge Qwen3.8 Flash with each benchmark\'s '
         f'official judge prompt. One run per question.</text>']
    y = TOP
    plot_top = y
    for title, rows in PANELS:
        o.append(f'<text x="16" y="{y + 17}" font-size="13" font-weight="600" fill="{t["text"]}">{esc(title)}</text>')
        y += TITLE_H
        for label, v, lo, hi, s in rows:
            cy = y + ROW / 2
            o.append(f'<line x1="{LABEL_W}" y1="{cy}" x2="{W - RIGHT}" y2="{cy}" stroke="{t["grid"]}" stroke-width="1"/>')
            bold = ' font-weight="600"' if s == "opm" else ""
            o.append(f'<text x="{LABEL_W - 10}" y="{cy + 4}" font-size="12" text-anchor="end" fill="{t["text"]}"{bold}>'
                     f'{esc(label)}</text>')
            color = t["mem0"] if s in ("mem0", "mem0p") else t[s]
            if lo is not None:
                o.append(f'<line x1="{x(lo):.1f}" y1="{cy}" x2="{x(hi):.1f}" y2="{cy}" stroke="{color}" '
                         f'stroke-width="2" stroke-linecap="round"/>')
                for e in (lo, hi):
                    o.append(f'<line x1="{x(e):.1f}" y1="{cy - 4}" x2="{x(e):.1f}" y2="{cy + 4}" stroke="{color}" '
                             f'stroke-width="2" stroke-linecap="round"/>')
                o.append(f'<circle cx="{x(v):.1f}" cy="{cy}" r="5" fill="{color}" stroke="{t["surface"]}" '
                         f'stroke-width="2"/>')
                lx = x(hi) + 8
            else:
                d = 6
                o.append(f'<path d="M{x(v):.1f},{cy - d} L{x(v) + d:.1f},{cy} L{x(v):.1f},{cy + d} L{x(v) - d:.1f},{cy} Z" '
                         f'fill="{t["surface"]}" stroke="{color}" stroke-width="2"/>')
                lx = x(v) + 10
            o.append(f'<text x="{lx:.1f}" y="{cy + 4}" font-size="12" fill="{t["text"]}"{bold}>{v:.1f}</text>')
            y += ROW
        y += PANEL_GAP
    ax = y - PANEL_GAP + 6
    o.append(f'<line x1="{LABEL_W}" y1="{ax}" x2="{W - RIGHT}" y2="{ax}" stroke="{t["axis"]}" stroke-width="1"/>')
    for tick in range(50, 101, 10):
        o.append(f'<line x1="{x(tick):.1f}" y1="{plot_top}" x2="{x(tick):.1f}" y2="{ax}" stroke="{t["grid"]}" '
                 f'stroke-width="1" stroke-dasharray="2 4"/>')
        o.append(f'<text x="{x(tick):.1f}" y="{ax + 16}" font-size="11" text-anchor="middle" fill="{t["muted"]}">'
                 f'{tick}</text>')
    o.append(f'<text x="16" y="{ax + 38}" font-size="11" fill="{t["muted"]}">* mem0 platform: mem0\'s own published '
             f'numbers for its managed platform. Models not stated (its evaluation code defaults to GPT-5);</text>')
    o.append(f'<text x="16" y="{ax + 54}" font-size="11" fill="{t["muted"]}">its own judge prompt. Shown for reference, '
             f'not as a controlled comparison.</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for theme in THEMES:
        (here / f"benchmarks-{theme}.svg").write_text(draw(theme), encoding="utf-8", newline="\n")
        print("wrote", here / f"benchmarks-{theme}.svg")
