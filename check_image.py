"""
check_image.py
==============
Quick sanity check: print shape, dtype, channel stats, and
confirm whether the image is true colour or grayscale.

Usage:
    python check_image.py [image_path]

Defaults to baboon.png if no argument is given.
"""

import cv2
import numpy as np
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "baboon.png"

img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

if img is None:
    print(f"❌ Cannot read: {path}")
    sys.exit(1)

print(f"\n{'='*40}")
print(f"  Image : {path}")
print(f"{'='*40}")
print(f"  Shape   : {img.shape}")
print(f"  Dtype   : {img.dtype}")
print(f"  Min/Max : {img.min()} / {img.max()}")

if len(img.shape) == 3:
    channels = img.shape[2]
    print(f"  Channels: {channels}")

    if channels >= 3:
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        if np.array_equal(b, g) and np.array_equal(g, r):
            print("\n  ⚠️  Image is GRAYSCALE stored as BGR (all channels identical).")
            print("      Consider using a true-colour image for best results.")
        else:
            print("\n  ✅ Image is TRUE COLOUR (channels differ).")

        print(f"\n  Channel means  — R: {r.mean():.2f}  G: {g.mean():.2f}  B: {b.mean():.2f}")
        print(f"  Channel std    — R: {r.std():.2f}  G: {g.std():.2f}  B: {b.std():.2f}")
else:
    print("  ⚠️  Single-channel (grayscale) image.")

print(f"{'='*40}\n")