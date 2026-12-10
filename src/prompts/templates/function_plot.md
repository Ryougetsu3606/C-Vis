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

fig.subplots_adjust(left=0.12, right=0.94, bottom=0.16, top=0.78)
# DRAW_PLAN_HERE
# Use exact construction formulas internally. Curve labels are identifiers such as f or g;
# print a formula only if the plan explicitly says that formula is visible given information.
# If the plan hides an equation, keep it out of titles, legends, annotations and inset labels too.
# Use f(x) as the curve label; do not copy the construction expression into visible text.
# For a constant curve use np.full_like(x, value).
# Set the requested limits/ticks and x/y labels; grid lines should be light.
# For a shaded region use a single boolean mask and mark only true intersections.
# Plot separate continuous branches separately rather than joining across a discontinuity.

handles, labels = ax.get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95),
               frameon=False, ncol=min(2, len(handles)))


with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
