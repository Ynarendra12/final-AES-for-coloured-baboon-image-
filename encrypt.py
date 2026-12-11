"""
encrypt.py
==========
Encrypt baboon.png using a biometric palm image as the key.

Usage:
    python encrypt.py

You will be prompted for the path to your palm image.
Output: encrypted.png  +  results/encrypted/encrypted.png
        keys.npy  (used by decrypt.py and attack scripts)
"""

import cv2
import numpy as np
import os
from crypto_core import load_resize, encrypt

os.makedirs("results/encrypted", exist_ok=True)

print("\n=== IMAGE ENCRYPTION USING BIOMETRIC PALM KEY ===\n")

plain_path = "baboon.png"
palm_path  = input("Enter palm image path (biometric key): ").strip()

img     = load_resize(plain_path)
key_img = load_resize(palm_path)

print("\nEncrypting ...")
enc, keys = encrypt(img, key_img)

# Save encrypted image
cv2.imwrite("encrypted.png", enc)
cv2.imwrite("results/encrypted/encrypted.png", enc)

# Persist keys so decrypt.py / attack scripts can reload without re-keying
np.save("keys.npy", keys, allow_pickle=True)

print("\n✅ Encrypted image saved  : encrypted.png")
print("✅ Keys saved             : keys.npy")
print("✅ Copy also in           : results/encrypted/encrypted.png")