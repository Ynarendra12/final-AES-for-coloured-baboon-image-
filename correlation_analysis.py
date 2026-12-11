"""
correlation_analysis.py
=======================
Correlation Analysis — R, G, B channels.
Output figure format matches research paper style:
  2 rows x 3 cols per channel
  Row 1: Plain    — Horizontal, Vertical, Diagonal
  Row 2: Encrypted — Horizontal, Vertical, Diagonal
  Labels: (a)(b)(c)(d)(e)(f)
Separate figure saved for each channel.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

from crypto_core import load_resize, encrypt, decrypt

os.makedirs("results/correlation", exist_ok=True)

N_PAIRS = 5000


def correlation_coefficient(x, y):
    Ex  = np.mean(x); Ey = np.mean(y)
    Dx  = np.mean((x - Ex)**2)
    Dy  = np.mean((y - Ey)**2)
    cov = np.mean((x - Ex) * (y - Ey))
    denom = np.sqrt(Dx * Dy)
    return float(cov / denom) if denom != 0 else 0.0


def sample_pairs(channel, direction, n=N_PAIRS, seed=42):
    rng = np.random.default_rng(seed)
    h, w = channel.shape
    if direction == 'horizontal':
        rows = rng.integers(0, h,     n)
        cols = rng.integers(0, w - 1, n)
        x = channel[rows, cols].astype(np.float64)
        y = channel[rows, cols + 1].astype(np.float64)
    elif direction == 'vertical':
        rows = rng.integers(0, h - 1, n)
        cols = rng.integers(0, w,     n)
        x = channel[rows,     cols].astype(np.float64)
        y = channel[rows + 1, cols].astype(np.float64)
    elif direction == 'diagonal':
        rows = rng.integers(0, h - 1, n)
        cols = rng.integers(0, w - 1, n)
        x = channel[rows,     cols    ].astype(np.float64)
        y = channel[rows + 1, cols + 1].astype(np.float64)
    return x, y


print("\n=== CORRELATION ANALYSIS — BIOMETRIC PALM KEY ===\n")

palm_path = input("Enter palm image path: ").strip()

plain   = load_resize("baboon.png")
key_img = load_resize(palm_path)

print("Encrypting ..."); enc, keys = encrypt(plain, key_img)
print("Decrypting ..."); dec = decrypt(enc, keys)

pB, pG, pR = cv2.split(plain)
eB, eG, eR = cv2.split(enc)
dB, dG, dR = cv2.split(dec)

channels = {
    'R': {'plain': pR, 'enc': eR, 'dec': dR, 'color': '#CC0000'},
    'G': {'plain': pG, 'enc': eG, 'dec': dG, 'color': '#006600'},
    'B': {'plain': pB, 'enc': eB, 'dec': dB, 'color': '#0000CC'},
}
directions = ['horizontal', 'vertical', 'diagonal']

# ── Print table ───────────────────────────────────────────
for ch_name, ch in channels.items():
    print(f"\n{'='*65}")
    print(f"  Correlation Analysis — {ch_name} Channel")
    print(f"{'='*65}")
    print(f"  {'Direction':<14} {'Plain':>12} {'Encrypted':>12} {'Decrypted':>12}")
    print(f"  {'-'*54}")
    for dirn in directions:
        corrs = []
        for img_ch in [ch['plain'], ch['enc'], ch['dec']]:
            x, y = sample_pairs(img_ch, dirn)
            corrs.append(correlation_coefficient(x, y))
        print(f"  {dirn.capitalize():<14} {corrs[0]:>12.6f} {corrs[1]:>12.6f} {corrs[2]:>12.6f}")
    print(f"  {'-'*54}")
    print(f"  Ideal: Plain ≈ 0.9+  |  Encrypted ≈ 0.0  |  Decrypted ≈ Plain")

# ── Research paper style figures ─────────────────────────
print("\nGenerating research paper style figures ...")

dir_labels = ['Horizontal', 'Vertical', 'Diagonal']
abc_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

for ch_name, ch in channels.items():
    color = ch['color']

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle(
        f"Correlation between Adjacent Pixels in {ch_name} Channel\n"
        f"Baboon Image (Biometric Palm Key Encryption)",
        fontsize=13, fontweight='bold'
    )

    for col, dirn in enumerate(directions):
        # Row 0 — Plain
        ax = axes[0][col]
        x, y = sample_pairs(ch['plain'], dirn)
        corr = correlation_coefficient(x, y)
        ax.scatter(x, y, s=1, alpha=0.4, color=color)
        ax.set_xlim([0, 255]); ax.set_ylim([0, 255])
        
        
        ax.set_title(f"{dir_labels[col]} (Plain)\nr = {corr:.4f}", fontsize=10)
        ax.tick_params(labelsize=8)
        # label below
        ax.text(0.5, -0.18, abc_labels[col],
                transform=ax.transAxes, ha='center',
                fontsize=13, fontweight='bold')

        # Row 1 — Encrypted
        ax = axes[1][col]
        x, y = sample_pairs(ch['enc'], dirn)
        corr = correlation_coefficient(x, y)
        ax.scatter(x, y, s=1, alpha=0.4, color=color)
        ax.set_xlim([0, 255]); ax.set_ylim([0, 255])
        
        
        ax.set_title(f"{dir_labels[col]} (Encrypted)\nr = {corr:.4f}", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.text(0.5, -0.18, abc_labels[col + 3],
                transform=ax.transAxes, ha='center',
                fontsize=13, fontweight='bold')

    # Row labels
    axes[0][0].annotate('Plain\nImage', xy=(-0.25, 0.5),
                        xycoords='axes fraction', fontsize=11,
                        fontweight='bold', va='center', ha='center',
                        rotation=90)
    axes[1][0].annotate('Encrypted\nImage', xy=(-0.25, 0.5),
                        xycoords='axes fraction', fontsize=11,
                        fontweight='bold', va='center', ha='center',
                        rotation=90)

    # Caption

    plt.tight_layout(rect=[0.05, 0.02, 1, 0.95])
    out = f"results/correlation/correlation_{ch_name}_channel.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {out}")

print("\n--- CORRELATION ANALYSIS COMPLETED ---")