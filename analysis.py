"""
analysis.py
===========
Security & quality analysis of the biometric palm-key encryption.

Metrics computed
----------------
  1. Entropy         (per channel, plain vs encrypted)
  2. NPCR & UACI     (sensitivity to 1-pixel change in plain image)
  3. MSE & PSNR      (plain vs decrypted — measures losslessness)
  4. Histogram plots (plain / encrypted / decrypted)

Prerequisites
-------------
  Run encrypt.py first so that encrypted.png, decrypted.png, and keys.npy exist.
  For NPCR/UACI we also generate encrypted_modified.png here automatically.

Usage:
    python analysis.py
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless – safe for all environments
import matplotlib.pyplot as plt
from math import log2, log10
import os

from crypto_core import load_resize, encrypt

os.makedirs("results/analysis", exist_ok=True)

# ─────────────────────────────────────────────────────────
# Load images
# ─────────────────────────────────────────────────────────
plain     = cv2.imread("baboon.png")
enc_orig  = cv2.imread("encrypted.png")
dec_img   = cv2.imread("decrypted.png")

if plain is None:
    raise FileNotFoundError("baboon.png not found. Place it in the working directory.")
if enc_orig is None:
    raise FileNotFoundError("encrypted.png not found. Run encrypt.py first.")

palm_path = input("Enter palm image path (same key used for encryption): ").strip()
key_img   = load_resize(palm_path)

# ── Generate encrypted_modified.png (1-pixel change → avalanche) ─────────────
plain_mod       = load_resize("baboon.png").copy()
plain_mod[0, 0, 0] = (int(plain_mod[0, 0, 0]) + 1) % 256  # flip one pixel
enc_mod, _      = encrypt(plain_mod, key_img)
cv2.imwrite("encrypted_modified.png", enc_mod)
cv2.imwrite("results/analysis/encrypted_modified.png", enc_mod)

# Re-read as BGR arrays of same size
plain    = load_resize("baboon.png")
enc_orig = load_resize("encrypted.png")

pB, pG, pR   = cv2.split(plain)
e1B, e1G, e1R = cv2.split(enc_orig)
e2B, e2G, e2R = cv2.split(enc_mod)


# ─────────────────────────────────────────────────────────
# 1. Entropy
# ─────────────────────────────────────────────────────────

def entropy(channel):
    hist = np.histogram(channel.flatten(), 256, [0, 256])[0]
    prob = hist / hist.sum()
    return -sum(p * log2(p) for p in prob if p > 0)


print("\n========== ENTROPY ANALYSIS ==========\n")
print(f"{'Image':<15} {'R':>10} {'G':>10} {'B':>10}")
print("-" * 48)
print(f"{'Plain':<15} {entropy(pR):>10.6f} {entropy(pG):>10.6f} {entropy(pB):>10.6f}")
print(f"{'Encrypted':<15} {entropy(e1R):>10.6f} {entropy(e1G):>10.6f} {entropy(e1B):>10.6f}")
print("\n  Ideal encryption entropy ≈ 8.0 bits per channel")


# ─────────────────────────────────────────────────────────
# 2. NPCR & UACI
# ─────────────────────────────────────────────────────────

def npcr(c1, c2):
    return np.sum(c1 != c2) / c1.size * 100

def uaci(c1, c2):
    return np.sum(np.abs(c1.astype(np.int16) - c2.astype(np.int16))) / (255 * c1.size) * 100


print("\n========== NPCR & UACI (1-pixel change sensitivity) ==========\n")
print(f"{'Channel':>8} {'NPCR (%)':>12} {'UACI (%)':>12}   (ideal: NPCR≈99.6%, UACI≈33.5%)")
print("-" * 50)
for ch, c1, c2 in [('R', e1R, e2R), ('G', e1G, e2G), ('B', e1B, e2B)]:
    print(f"{ch:>8} {npcr(c1, c2):>12.4f} {uaci(c1, c2):>12.4f}")


# ─────────────────────────────────────────────────────────
# 3. MSE & PSNR (plain vs decrypted)
# ─────────────────────────────────────────────────────────

def mse_ch(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)

def psnr_val(m):
    return float('inf') if m == 0 else 10 * log10(255 ** 2 / m)


print("\n========== MSE & PSNR (Plain vs Decrypted) ==========\n")

if dec_img is None:
    print("  decrypted.png not found — skipping (run decrypt.py first).")
else:
    dec_img  = cv2.resize(dec_img, (plain.shape[1], plain.shape[0]))
    dB, dG, dR = cv2.split(dec_img)

    mR = mse_ch(pR, dR); mG = mse_ch(pG, dG); mB = mse_ch(pB, dB)
    mOv = mse_ch(plain, dec_img)

    print(f"{'Channel':>8} {'MSE':>18} {'PSNR (dB)':>14}")
    print("-" * 44)
    for ch, m in [('R', mR), ('G', mG), ('B', mB)]:
        pv = psnr_val(m)
        print(f"{ch:>8} {m:>18.6f} {'∞ (perfect)' if pv == float('inf') else f'{pv:>14.4f}'}")
    print("-" * 44)
    pv = psnr_val(mOv)
    print(f"{'Overall':>8} {mOv:>18.6f} {'∞ (perfect)' if pv == float('inf') else f'{pv:>14.4f}'}")

    print("\n  Interpretation:")
    print("  MSE = 0   → perfect lossless reconstruction")
    print("  PSNR > 30 → good quality despite any attack")
    if pv == float('inf'):
        print("\n  ✅ PERFECT — decryption is 100% lossless.")
    elif pv >= 30:
        print(f"\n  ✅ GOOD   — PSNR = {pv:.2f} dB")
    else:
        print(f"\n  ⚠️  DEGRADED — PSNR = {pv:.2f} dB")


# ─────────────────────────────────────────────────────────
# 4. Histogram plots
# ─────────────────────────────────────────────────────────

def plot_hist(ax, channel, title, color):
    hist = cv2.calcHist([channel], [0], None, [256], [0, 256])
    ax.plot(hist, color=color)
    ax.set_title(title, fontsize=9)
    ax.set_xlim([0, 256])
    ax.set_yticks([])


rows = 3 if dec_img is not None else 2
fig, axes = plt.subplots(rows, 3, figsize=(12, rows * 3))
fig.suptitle("Histogram Analysis — Biometric Palm Key Encryption", fontsize=13, fontweight='bold')

for col, (ch, pc, ec, color) in enumerate(
        [('R', pR, e1R, 'red'), ('G', pG, e1G, 'green'), ('B', pB, e1B, 'blue')]):
    plot_hist(axes[0][col], pc, f"Plain {ch}",     color)
    plot_hist(axes[1][col], ec, f"Encrypted {ch}", color)
    if rows == 3:
        dc = [dR, dG, dB][col]
        plot_hist(axes[2][col], dc, f"Decrypted {ch}", color)

axes[0][0].set_ylabel("Plain",     fontsize=10, fontweight='bold')
axes[1][0].set_ylabel("Encrypted", fontsize=10, fontweight='bold')
if rows == 3:
    axes[2][0].set_ylabel("Decrypted", fontsize=10, fontweight='bold')

plt.tight_layout()
out = "results/analysis/histogram_analysis.png"
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\n✅ Histogram saved: {out}")
plt.close()

print("\n--- ANALYSIS COMPLETED ---")