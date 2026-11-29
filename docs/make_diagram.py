"""Draw the pipeline diagram used in the README, once for light and once for dark pages.

    python docs/make_diagram.py
"""
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).parent
WIDTH, HEIGHT = 920, 452
BOX_W, BOX_H, GAP, LEFT = 152, 58, 30, 20

THEMES = {
    "light": {"text": "#1f2328", "muted": "#59636e", "fill": "#f6f8fa", "line": "#d1d9e0",
              "flow": "#59636e", "loop": "#0969da", "ml": "#bc4c00"},
    "dark": {"text": "#f0f6fc", "muted": "#9198a1", "fill": "#151b23", "line": "#3d444d",
             "flow": "#9198a1", "loop": "#4493f8", "ml": "#f0883e"},
}


def x(column):
    return LEFT + column * (BOX_W + GAP)


def draw(theme):
    c = THEMES[theme]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
           f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           "<defs>"]
    for name in ("flow", "loop"):
        out.append(f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                   f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c[name]}"/></marker>')
    out.append("</defs>")

    def text(px, py, words, size=12, colour="muted", anchor="middle", weight=400):
        out.append(f'<text x="{px}" y="{py}" font-size="{size}" fill="{c[colour]}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{escape(words)}</text>')

    def box(column, top, title, note, kind="line"):
        dash = ' stroke-dasharray="6 4"' if kind == "ml" else ""
        out.append(f'<rect x="{x(column)}" y="{top}" width="{BOX_W}" height="{BOX_H}" rx="8" fill="{c["fill"]}" '
                   f'stroke="{c[kind]}" stroke-width="1.5"{dash}/>')
        text(x(column) + BOX_W / 2, top + 25, title, 14, "ml" if kind == "ml" else "text", weight=600)
        text(x(column) + BOX_W / 2, top + 44, note)

    def path(points, kind="flow"):
        d = "M" + " L".join(f"{px} {py}" for px, py in points)
        out.append(f'<path d="{d}" fill="none" stroke="{c[kind]}" stroke-width="1.6" marker-end="url(#{kind})"/>')

    def row(top, first=0):
        for column in range(first, 4):
            path([(x(column) + BOX_W, top + BOX_H / 2), (x(column + 1) - 2, top + BOX_H / 2)])

    def lane(top, title, note):
        out.append(f'<text x="{LEFT}" y="{top}" font-size="14" font-weight="700" fill="{c["text"]}">'
                   f'{escape(title)}<tspan font-weight="400" font-size="12" fill="{c["muted"]}" dx="12">'
                   f'{escape(note)}</tspan></text>')

    # 1. a full run
    lane(22, "Full run", "evsim2real run  ·  inputs: simulator, controller, vehicle logs")
    for column, (title, note) in enumerate([("Pre-flight gate", "do logs match the sim?"),
                                            ("Time alignment", "delay model, not log"),
                                            ("Fit physics", "8 parameters ± σ"),
                                            ("ML correction", "learns log − physics"),
                                            ("Verify", "on later trips")]):
        box(column, 36, title, note, "ml" if column == 3 else "line")
    row(36)
    text(x(3) + BOX_W / 2, 110, "battery power only; not in the loops below", 11, "ml")

    # 2. the update loop
    lane(148, "Update loop", "evsim2real update  ·  physics parameters only")
    for column, (title, note) in enumerate([("New logs", "unseen trips only"),
                                            ("Pre-flight gate", "fail: nothing changes"),
                                            ("Predict, then learn", "Kalman filter, per trip"),
                                            ("Promotion gate", "on errors before learning"),
                                            ("Version registry", "parameters and lineage")]):
        box(column, 162, title, note, "loop" if column in (2, 3, 4) else "line")
    row(162)
    path([(x(4) + BOX_W / 2, 94), (x(4) + BOX_W / 2, 160)])
    text(x(4) + BOX_W / 2 - 8, 132, "promoted if physics alone passes", 11, anchor="end")
    path([(x(4) + BOX_W / 2, 220), (x(4) + BOX_W / 2, 246), (x(2) + BOX_W / 2, 246), (x(2) + BOX_W / 2, 222)], "loop")
    text((x(2) + x(4) + BOX_W) / 2, 263, "the next update starts from the latest promoted version", 11, "loop")

    # 3. the stress loop
    lane(310, "Stress loop", "closed-loop simulation on the fitted physics")
    for column, (title, note) in enumerate([("Controller", "sets the pedal"),
                                            ("Vehicle simulator", "speed, current, charge"),
                                            ("Search for failure", "worst-case drives"),
                                            ("Fix controller", "add a current limit"),
                                            ("Search again", "is the limit held?")]):
        box(column, 324, title, note, "loop" if column in (0, 1) else "line")
    path([(x(0) + BOX_W, 342), (x(1) - 2, 342)], "loop")
    path([(x(1), 364), (x(0) + BOX_W + 2, 364)], "loop")
    row(324, first=1)
    path([(x(3) + BOX_W / 2, 382), (x(3) + BOX_W / 2, 408), (x(0) + BOX_W / 2, 408), (x(0) + BOX_W / 2, 384)], "loop")
    text((x(0) + x(3) + BOX_W) / 2, 425, "the fix is written by hand and switched on when the limit is broken", 11, "loop")

    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for name in THEMES:
        (HERE / f"pipeline-{name}.svg").write_bytes(draw(name).encode("utf-8"))
        print(f"wrote pipeline-{name}.svg")
