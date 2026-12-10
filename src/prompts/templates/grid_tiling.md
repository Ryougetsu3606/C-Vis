```python
import os
from io import BytesIO
import textwrap
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

fig = plt.figure(figsize=(12, 9), dpi=130, facecolor="white")
ax = fig.add_axes([0.06, 0.29, 0.49, 0.62])
ax.set_aspect("equal")
ax.axis("off")

def board(rows, cols, blocked=(), labels=None):
    # A board is a given region, not a solved tiling. Coordinates: (row, column).
    if not isinstance(rows, int) or not isinstance(cols, int) or not (1 <= rows <= 18 and 1 <= cols <= 18):
        raise ValueError("Board must have 1..18 rows and columns")
    blocked = {tuple(cell) for cell in blocked}
    labels = dict(labels or {})
    if any(not (isinstance(r, int) and isinstance(c, int) and 0 <= r < rows and 0 <= c < cols) for r, c in blocked | set(labels)):
        raise ValueError("Cell outside board")
    for r in range(rows):
        for c in range(cols):
            cell = (r, c)
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#40464f" if cell in blocked else "white",
                                   edgecolor="#777777", linewidth=0.8))
            if cell in labels:
                text = str(labels[cell])
                if len(text) > 6: raise ValueError("Use short cell labels")
                ax.text(c + 0.5, r + 0.5, text, ha="center", va="center",
                        color="white" if cell in blocked else "black",
                        fontsize=max(8, min(15, 100/max(rows, cols))))
    ax.set_xlim(-0.15, cols + 0.15)
    ax.set_ylim(rows + 0.15, -0.15)
    ax.set_title("Board", fontsize=14, pad=10)

def pieces(items):
    # items = [(piece_label, [(row, col), ...]), ...]; each piece gets its own axes.
    if not 1 <= len(items) <= 8: raise ValueError("Show 1..8 distinct piece previews")
    ncols = min(2, len(items))
    nrows = math.ceil(len(items)/ncols)
    cellw, cellh = 0.37/ncols, 0.62/nrows
    for label, cells in items:
        if not cells or len(set(map(tuple, cells))) != len(cells):
            raise ValueError("Piece cells must be nonempty and unique")
        if any(not isinstance(r, int) or not isinstance(c, int) for r,c in cells):
            raise ValueError("Piece cells must use integer row/column indices")
    # All previews share the same unit scale, even for differently shaped pieces.
    preview_width = max(max(c for r,c in cells)-min(c for r,c in cells)+1 for _,cells in items)
    preview_height = max(max(r for r,c in cells)-min(r for r,c in cells)+1 for _,cells in items)
    for i, (label, cells) in enumerate(items):
        if len(str(label)) > 20: raise ValueError("Use a short piece label")
        r0, c0 = min(r for r,c in cells), min(c for r,c in cells)
        normalized = [(r-r0, c-c0) for r,c in cells]
        height = max(r for r,c in normalized)+1
        width = max(c for r,c in normalized)+1
        col, row = i % ncols, i // ncols
        panel = fig.add_axes([0.60+col*cellw, 0.29+(nrows-row-1)*cellh, cellw-0.04, cellh-0.06])
        panel.set_aspect("equal")
        panel.axis("off")
        for r,c in normalized:
            panel.add_patch(Rectangle((c,r),1,1,facecolor="#b9d5ec",edgecolor="#243746",linewidth=1.3))
        xpad, ypad = (preview_width-width)/2, (preview_height-height)/2
        panel.set_xlim(-0.25-xpad,width+0.25+xpad)
        panel.set_ylim(height+0.25+ypad,-0.25-ypad)
        panel.set_title(str(label), fontsize=12, pad=5)

def rule(text):
    lines = textwrap.wrap(str(text), width=125)
    if len(lines) > 7: raise ValueError("Rule text exceeds reserved strip")
    fig.text(0.06, 0.21, "\n".join(lines), ha="left", va="top", fontsize=12, linespacing=1.4)

# DRAW_PLAN_HERE
# board(6, 6, blocked=[(0,0)], labels={(2,2):"X"})
# pieces([("A",[(0,0),(1,0),(1,1)]), ("B",[(0,0),(0,1),(0,2)])])
# rule("[Piece counts and allowed rotations/reflections exactly as specified.]")

with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
