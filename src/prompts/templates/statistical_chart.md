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

fig.subplots_adjust(left=0.12, right=0.88, bottom=0.18, top=0.82)
# DRAW_PLAN_HERE
# Use ax.bar(x, heights), ax.plot(x, y), or ax.bxp(stats) for the requested topic.
# Scatter plots are outside the current taxonomy.
# A constant line uses np.full_like(x, value), not a one-element y array.
# Matplotlib colors are names or hex strings, e.g. "blue" or "#808080".
# Before creating any multi-panel layout remove the initial ax; do not leave its default 0..1 frame.
# Use one axes per requested panel and the same explicit category positions/labels across panels.
# A horizontal lollipop puts category labels on y and values on x; annotate each matching mark.
# Put each chart on its own axes and keep both in this fig; label every source value.


with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
