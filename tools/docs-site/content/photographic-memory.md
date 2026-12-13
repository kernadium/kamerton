{"title":"Photographic Memory","summary":"See how a network learns to draw a picture from pixel addresses."}
---
# Photographic Memory

:::guided
One network sees where each pixel sits. The other also sees smooth ripples that repeat across the picture. Both try to guess the same colours.

Look at the edge of the circle and the corners of the checks. Which details survive?
:::

:::expert
The plain model uses horizontal and vertical pixel coordinates and a constant input. The second model adds sine and cosine features. Compare their predictions at the same number of updates, using the same pixel batches.
:::

[Open Photographic Memory](assets/photographic-memory/index.html). You can view the starter and the results from disk. In a live build, step through training and try a picture from your device.
