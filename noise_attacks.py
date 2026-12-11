"""
noise_attacks.py
================
Apply Gaussian and Salt-and-Pepper noise to the encrypted image,
then decrypt and measure quality degradation (MSE / PSNR).

Produces
--------
  results/noise/gaussian_noise_results.png
  results/noise/sp_noise_results.png
  Console table with MSE & PSNR for each attack level.

Usage:
    python noise_attacks.py

Run encrypt.py first (or this script will encrypt internally).
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from math import log10

from crypto_core import load_resize, encrypt, decrypt, mse, psnr

os.makedirs("results/noise", exist_ok=True)

# ─────────────────────────────────────────────────────────
# Noise functions
# ─────────────────────────────────────────────────────────

def add_gaussian(img, variance=0.01):
    """Add zero-mean Gaussian noise; variance is in [0,1] normalised scale."""
    sigma = np.sqrt(variance) * 255
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, intensity=0.01):
    """Add salt (255) and pepper (0) pixels at given intensity fraction."""
    out   = img.copy()
    total = img.size
    n     = int(total * intensity / 2)
    # Salt
    coords = [np.random.randint(0, d, n) for d in img.shape]
    out[coords[0], coords[1]] = 255
    # Pepper
    coords = [np.random.randint(0, d, n) for d in img.shape]
    out[coords[0], coords[1]] = 0
    return out


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

print("\n=== NOISE ATTACK ANALYSIS — BIOMETRIC PALM KEY ===\n")

img       = load_resize("baboon.png")
palm_path = input("Enter palm image path: ").strip()
key_img   = load_resize(palm_path)

print("\nEncrypting baboon.png ...")
enc, keys = encrypt(img, key_img)
print("Encryption done.\n")

gauss_vars = [0.01, 0.1]
sp_intens  = [0.01, 0.05]

# ── Baseline (no attack) ──────────────────────────────────
dec_clean = decrypt(enc, keys)
m0 = mse(img, dec_clean)

print(f"{'Attack':<38} {'MSE':>12} {'PSNR (dB)':>12}")
print("-" * 65)
psnr_str = '∞ (perfect)' if m0 == 0 else f"{psnr(m0):.4f}"
print(f"{'No attack (baseline)':<38} {m0:>12.4f} {psnr_str:>12}")

# ── Gaussian attacks ──────────────────────────────────────
g_enc_list, g_dec_list = [], []
for var in gauss_vars:
    ne  = add_gaussian(enc, var)
    nd  = decrypt(ne, keys)
    mv  = mse(img, nd)
    pv  = psnr(mv)
    print(f"{'Gaussian  variance=' + str(var):<38} {mv:>12.4f} {pv:>12.4f}")
    g_enc_list.append(ne)
    g_dec_list.append((nd, var, mv, pv))

# ── Salt & Pepper attacks ─────────────────────────────────
s_enc_list, s_dec_list = [], []
for inten in sp_intens:
    ne  = add_salt_pepper(enc, inten)
    nd  = decrypt(ne, keys)
    mv  = mse(img, nd)
    pv  = psnr(mv)
    print(f"{'Salt&Pepper intensity=' + str(inten):<38} {mv:>12.4f} {pv:>12.4f}")
    s_enc_list.append(ne)
    s_dec_list.append((nd, inten, mv, pv))

print("-" * 65)


# ─────────────────────────────────────────────────────────
# Figure 1 – Gaussian noise
# ─────────────────────────────────────────────────────────

fig1, ax1 = plt.subplots(2, 2, figsize=(9, 9))
fig1.suptitle("Gaussian Noise Attack — Baboon Image (Biometric Palm Key)",
              fontsize=12, fontweight='bold')

row_labels_enc = ['(a)', '(b)']
row_labels_dec = ['(c)', '(d)']

for col in range(2):
    nd, var, mv, pv = g_dec_list[col]
    ax1[0][col].imshow(cv2.cvtColor(g_enc_list[col], cv2.COLOR_BGR2RGB))
    ax1[0][col].set_title(f"Encrypted\nGaussian var = {var}", fontsize=9)
    ax1[0][col].set_xlabel(row_labels_enc[col], fontsize=12, fontweight='bold')
    ax1[0][col].set_xticks([]); ax1[0][col].set_yticks([])

    ax1[1][col].imshow(cv2.cvtColor(nd, cv2.COLOR_BGR2RGB))
    ax1[1][col].set_title(f"Decrypted\nPSNR = {pv:.2f} dB", fontsize=9)
    ax1[1][col].set_xlabel(row_labels_dec[col], fontsize=12, fontweight='bold')
    ax1[1][col].set_xticks([]); ax1[1][col].set_yticks([])

ax1[0][0].set_ylabel("Noisy Encrypted", fontsize=10, fontweight='bold')
ax1[1][0].set_ylabel("Decrypted",       fontsize=10, fontweight='bold')

fig1.text(0.5, -0.02,
          "Figure. Gaussian noise attack results with variance (a)(c) 0.01 and (b)(d) 0.1.",
          ha='center', fontsize=9, style='italic')

plt.tight_layout()
out1 = "results/noise/gaussian_noise_results.png"
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✅ Figure saved: {out1}")


# ─────────────────────────────────────────────────────────
# Figure 2 – Salt & Pepper noise
# ─────────────────────────────────────────────────────────

fig2, ax2 = plt.subplots(2, 2, figsize=(9, 9))
fig2.suptitle("Salt-and-Pepper Noise Attack — Baboon Image (Biometric Palm Key)",
              fontsize=12, fontweight='bold')

for col in range(2):
    nd, inten, mv, pv = s_dec_list[col]
    ax2[0][col].imshow(cv2.cvtColor(s_enc_list[col], cv2.COLOR_BGR2RGB))
    ax2[0][col].set_title(f"Encrypted\nS&P intensity = {inten}", fontsize=9)
    ax2[0][col].set_xlabel(['(a)', '(b)'][col], fontsize=12, fontweight='bold')
    ax2[0][col].set_xticks([]); ax2[0][col].set_yticks([])

    ax2[1][col].imshow(cv2.cvtColor(nd, cv2.COLOR_BGR2RGB))
    ax2[1][col].set_title(f"Decrypted\nPSNR = {pv:.2f} dB", fontsize=9)
    ax2[1][col].set_xlabel(['(c)', '(d)'][col], fontsize=12, fontweight='bold')
    ax2[1][col].set_xticks([]); ax2[1][col].set_yticks([])

ax2[0][0].set_ylabel("Noisy Encrypted", fontsize=10, fontweight='bold')
ax2[1][0].set_ylabel("Decrypted",       fontsize=10, fontweight='bold')

fig2.text(0.5, -0.02,
          "Figure. Salt-and-pepper noise attack results with intensity (a)(c) 0.01 and (b)(d) 0.05.",
          ha='center', fontsize=9, style='italic')

plt.tight_layout()
out2 = "results/noise/sp_noise_results.png"
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Figure saved: {out2}")

print("\n--- NOISE ATTACK ANALYSIS COMPLETED ---")