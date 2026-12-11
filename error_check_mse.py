"""
error_check_mse.py
==================
Verify decryption quality: compute MSE & PSNR between the original
plain image and the decrypted image, channel by channel.

Usage:
    python error_check_mse.py

Prerequisites: encrypt.py and decrypt.py must have been run first.
"""

import cv2
import numpy as np
from math import log10

# ─────────────────────────────────────────────────────────
# Load images
# ─────────────────────────────────────────────────────────

original  = cv2.imread("baboon.png")
decrypted = cv2.imread("decrypted.png")

if original is None:
    raise FileNotFoundError("baboon.png not found.")
if decrypted is None:
    raise FileNotFoundError("decrypted.png not found — run decrypt.py first.")

# Resize if shapes differ (e.g. after load_resize vs. original file)
if original.shape != decrypted.shape:
    print(f"⚠️  Shape mismatch: original={original.shape}, decrypted={decrypted.shape}")
    decrypted = cv2.resize(decrypted, (original.shape[1], original.shape[0]))
    print(f"   Resized decrypted to {decrypted.shape}\n")

oB, oG, oR = cv2.split(original)
dB, dG, dR = cv2.split(decrypted)


# ─────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────

def mse_ch(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)

def psnr_val(m, max_pixel=255.0):
    if m == 0:
        return float('inf')
    return 10 * log10(max_pixel ** 2 / m)


mse_R = mse_ch(oR, dR)
mse_G = mse_ch(oG, dG)
mse_B = mse_ch(oB, dB)
mse_overall = mse_ch(original, decrypted)

psnr_R       = psnr_val(mse_R)
psnr_G       = psnr_val(mse_G)
psnr_B       = psnr_val(mse_B)
psnr_overall = psnr_val(mse_overall)

def fmt_psnr(p):
    return "∞ (perfect)" if p == float('inf') else f"{p:.4f}"


print("\n========== MSE & PSNR: Original vs Decrypted ==========\n")
print(f"{'Channel':>8} {'MSE':>20} {'PSNR (dB)':>16}")
print("-" * 48)
print(f"{'R':>8} {mse_R:>20.6f} {fmt_psnr(psnr_R):>16}")
print(f"{'G':>8} {mse_G:>20.6f} {fmt_psnr(psnr_G):>16}")
print(f"{'B':>8} {mse_B:>20.6f} {fmt_psnr(psnr_B):>16}")
print("-" * 48)
print(f"{'Overall':>8} {mse_overall:>20.6f} {fmt_psnr(psnr_overall):>16}")


# ─────────────────────────────────────────────────────────
# Verdict
# ─────────────────────────────────────────────────────────

print("\n========== VERDICT ==========\n")

if mse_overall == 0:
    print("✅ PERFECT — decrypted image is IDENTICAL to original.")
    print("   Encryption/decryption is 100% lossless.")
elif mse_overall < 1.0:
    print("✅ NEAR-PERFECT — negligible difference (rounding only).")
    print(f"   PSNR = {psnr_overall:.2f} dB — visually identical.")
elif psnr_overall >= 30:
    print(f"⚠️  GOOD RECOVERY — some noise from attack.")
    print(f"   PSNR = {psnr_overall:.2f} dB — image is recognisable.")
elif psnr_overall >= 20:
    print(f"⚠️  MODERATE DEGRADATION — visible noise.")
    print(f"   PSNR = {psnr_overall:.2f} dB — image is partially recognisable.")
else:
    print(f"❌ HEAVY DEGRADATION.")
    print(f"   PSNR = {psnr_overall:.2f} dB — image is heavily distorted.")


# ─────────────────────────────────────────────────────────
# Pixel difference summary
# ─────────────────────────────────────────────────────────

diff          = cv2.absdiff(original, decrypted)
diff_gray     = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
changed       = np.count_nonzero(diff_gray)
total         = diff_gray.size

print(f"\n   Changed pixels  : {changed} / {total}")
print(f"   Pixels same     : {(1 - changed/total)*100:.4f}%")
print("\n--- ERROR CHECK COMPLETED ---")