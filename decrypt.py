"""
decrypt.py
==========
Decrypt an encrypted image produced by encrypt.py.

Usage:
    python decrypt.py

You will be prompted for the encrypted image path and the SAME palm image
that was used during encryption.

Output: decrypted.png  +  results/decrypted/decrypted.png
"""

import cv2
import numpy as np
import os

from crypto_core import (load_resize, derive_channel_keys, derive_md_sd,
                         decrypt, SIZE)

os.makedirs("results/decrypted", exist_ok=True)

print("\n=== IMAGE DECRYPTION USING BIOMETRIC PALM KEY ===\n")

enc_path  = input("Enter encrypted image path [encrypted.png]: ").strip() or "encrypted.png"
palm_path = input("Enter SAME palm image path used for encryption: ").strip()

enc     = load_resize(enc_path)
key_img = load_resize(palm_path)

# ── Option A: load saved keys (fast, exact) ──────────────────────────────────
keys_path = "keys.npy"
if os.path.exists(keys_path):
    print(f"\nLoading keys from {keys_path} ...")
    keys = np.load(keys_path, allow_pickle=True).item()
else:
    # ── Option B: re-derive from palm + original plain image ────────────────
    print("\nkeys.npy not found — re-deriving keys from palm + baboon.png ...")
    plain = load_resize("baboon.png")
    B0, G0, R0 = cv2.split(plain)
    K_R, K_G, K_B, KR_X, KG_X, KB_X, aesR, aesG, aesB = derive_channel_keys(key_img)
    _, SD_R = derive_md_sd(R0, K_R)
    _, SD_G = derive_md_sd(G0, K_G)
    _, SD_B = derive_md_sd(B0, K_B)
    seed = (int(K_R, 2) ^ int(K_G, 2) ^ int(K_B, 2)) & 0xffffffff
    PD   = np.random.default_rng(seed).integers(0, 256, (SIZE, SIZE), dtype=np.uint8)
    keys = dict(K_R=K_R, K_G=K_G, K_B=K_B,
                KR_X=KR_X, KG_X=KG_X, KB_X=KB_X,
                aesR=aesR, aesG=aesG, aesB=aesB,
                SD_R=SD_R, SD_G=SD_G, SD_B=SD_B, PD=PD)

print("\nDecrypting ...")
dec = decrypt(enc, keys)

cv2.imwrite("decrypted.png", dec)
cv2.imwrite("results/decrypted/decrypted.png", dec)

print("\n✅ Decryption complete.")
print("✅ Saved : decrypted.png")
print("✅ Copy  : results/decrypted/decrypted.png")