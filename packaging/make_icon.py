"""Draw the app icon (256x256 PNG): a heart with a pulse trace."""

import sys

import cv2
import numpy as np

S = 4  # supersampling
N = 256 * S
img = np.zeros((N, N, 4), np.uint8)
cv2.rectangle(img, (0, 0), (N - 1, N - 1), (0, 0, 0, 0), -1)
r = 56 * S  # rounded square background
bg = (23, 17, 15, 255)  # BGR of #0f1117
cv2.rectangle(img, (r, 0), (N - r, N), bg, -1)
cv2.rectangle(img, (0, r), (N, N - r), bg, -1)
for cx, cy in ((r, r), (N - r, r), (r, N - r), (N - r, N - r)):
    cv2.circle(img, (cx, cy), r, bg, -1, cv2.LINE_AA)
# heart (parametric curve)
t = np.linspace(0, 2 * np.pi, 400)
x = 16 * np.sin(t) ** 3
y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
pts = np.column_stack([N / 2 + x * 6.2 * S, N / 2 + 8 * S + y * 6.2 * S]).astype(np.int32)
cv2.fillPoly(img, [pts], (109, 77, 255, 255), cv2.LINE_AA)  # #ff4d6d
# pulse trace
trace = [(-110, 0), (-40, 0), (-22, -38), (-4, 46), (14, -70), (30, 18), (44, 0), (110, 0)]
tp = np.array([(N / 2 + a * S, N / 2 + 4 * S + b * S) for a, b in trace], np.int32)
cv2.polylines(img, [tp], False, (255, 255, 255, 255), 9 * S, cv2.LINE_AA)
out = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else "packaging/rppg.png", out)
