```python
import os
from io import BytesIO
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

fig = plt.figure(figsize=(10, 9), dpi=130, facecolor="white")
ax = fig.add_axes([0.10, 0.28, 0.80, 0.65])
ax.set_aspect("equal")
ax.axis("off")

def board(rows, cols, blocked=(), labels=None, start=None, goal=None):
    # Every coordinate is a zero-based (row, column); row zero is at the top.
    if not isinstance(rows, int) or not isinstance(cols, int) or not (1 <= rows <= 18 and 1 <= cols <= 18):
        raise ValueError("Board must have 1..18 rows and columns; split larger layouts into panels")
    blocked = {tuple(cell) for cell in blocked}
    labels = dict(labels or {})
    cells = blocked | set(labels) | ({tuple(start)} if start is not None else set()) | ({tuple(goal)} if goal is not None else set())
    if any(not (isinstance(r, int) and isinstance(c, int) and 0 <= r < rows and 0 <= c < cols) for r, c in cells):
        raise ValueError("Cell outside board")
    font = max(8, min(17, 130 / max(rows, cols)))
    for r in range(rows):
        for c in range(cols):
            cell = (r, c)
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#40464f" if cell in blocked else "white",
                                   edgecolor="#777777", linewidth=0.8))
            value = str(labels.get(cell, ""))
            marks = []
            if start is not None and cell == tuple(start): marks.append("S")
            if goal is not None and cell == tuple(goal): marks.append("G")
            text = "\n".join(marks + ([value] if value else []))
            if text:
                if any(len(line) > 8 for line in text.splitlines()):
                    raise ValueError("Cell labels must be short; put explanations in rule()")
                ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=font,
                        color="white" if cell in blocked else "#111111", linespacing=1.1)
    ax.set_xlim(-0.15, cols + 0.15)
    ax.set_ylim(rows + 0.15, -0.15)

def rule(text):
    lines = textwrap.wrap(str(text), width=105)
    if len(lines) > 7:
        raise ValueError("Rule text exceeds reserved strip; shorten without dropping constraints")
    fig.text(0.08, 0.21, "\n".join(lines), ha="left", va="top", fontsize=12, linespacing=1.4)

# DRAW_PLAN_HERE
# board(6, 7, blocked=[(1,2)], labels={(2,3):"4"}, start=(0,0), goal=(5,6))
# rule("S: start. G: goal. Dark cells are blocked. [Exact movement rules from plan.]")

with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
