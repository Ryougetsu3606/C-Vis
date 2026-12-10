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

ax.axis("off")

def table(headers, rows, footer=""):
    chart = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                     bbox=[0.02, 0.22, 0.96, 0.72])
    chart.auto_set_font_size(False)
    chart.set_fontsize(12)
    for (row, col), cell in chart.get_celld().items():
        cell.set_edgecolor("#444444")
        cell.set_facecolor("#eeeeee" if row == 0 else "white")
    if footer:
        fig.text(0.10, 0.13, textwrap.fill(footer, width=100),
                 ha="left", va="top", fontsize=12)

# DRAW_PLAN_HERE
# Call table(headers, rows, footer="") with flat headers and equal-length rows.


with BytesIO() as buffer:
    fig.savefig(buffer, format="png", facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as picture:
        picture.convert("RGB").save(os.environ["OUTPUT_IMAGE"], format="PNG")
plt.close(fig)
```
