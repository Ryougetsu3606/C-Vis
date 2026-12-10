```python
import os
from io import BytesIO
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle, Polygon, Arc, Wedge
from PIL import Image

plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(figsize=(10, 8), dpi=120, facecolor="white")
fig.subplots_adjust(left=0.12, right=0.92, bottom=0.22, top=0.90)

ax.set_aspect("equal", adjustable="box")
ax.axis("off")

def shape(kind, color, x, y, size=0.64):
    radius = size / 2
    if kind == "circle":
        patch = Circle((x, y), radius, facecolor=color, edgecolor="black")
    elif kind == "square":
        patch = Rectangle((x-radius, y-radius), size, size,
                          facecolor=color, edgecolor="black")
    elif kind == "triangle":
        patch = Polygon([(x,y-radius),(x-radius,y+radius),(x+radius,y+radius)],
                        closed=True, facecolor=color, edgecolor="black")
    elif kind == "star":
        angles = np.arange(10)*np.pi/5 - np.pi/2
        radii = np.where(np.arange(10)%2 == 0, radius, radius*0.42)
        patch = Polygon(np.column_stack((x+radii*np.cos(angles), y+radii*np.sin(angles))),
                        closed=True, facecolor=color, edgecolor="black")
    else:
        raise ValueError("Use a standard matplotlib patch for unsupported shape: " + kind)
    ax.add_patch(patch)

def shape_grid(items, offset=(0,0), title=""):
    # items[row][col] is (shape_name, color_name); row0 is the top row.
    ox, oy = offset
    for row, values in enumerate(items):
        for col, (kind, color) in enumerate(values):
            shape(kind, color, ox+col+0.5, oy+row+0.5)
    if title:
        ax.text(ox+len(items[0])/2, oy-0.15, title, ha="center", va="bottom")

def rule(text):
    fig.text(0.08, 0.13, textwrap.fill(text, width=110), ha="left", va="top", fontsize=12)

# DRAW_PLAN_HERE
# For a mathematical coordinate task use ax.axis("on"), set explicit ticks and labels,
# and use ax.invert_yaxis() once here to cancel the final screen-coordinate inversion.
# Keep all rule text in rule(text), away from the objects.
# Use shape_grid(items); for two boards give offsets such as (0,0) and (5,0).
# For a grid plan draw S/G/C as centered text in their specified cells, not as shape_grid circles.
# Keep every marker inside one cell; set exact grid bounds and row direction from the plan.
# Pass exactly one (shape,color) pair per item. For colored-dot boards use circle pairs.

ax.relim()
ax.autoscale_view()
ax.margins(0.12)
ax.invert_yaxis()


with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
