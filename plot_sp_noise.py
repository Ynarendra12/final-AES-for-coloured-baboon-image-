"""
plot_sp_noise.py
================
Plot the Salt-and-Pepper noise attack results from previously saved images.

Prerequisites:
    Run noise_attacks.py first.

Output:
    results/figure_sp_noise_baboon.png
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import log10
import os

# ── Paths produced by noise_attacks.py ───────────────────
# noise_attacks.py saves its arrays but not individual pngs by default.
# This script re-reads results/noise/ if available, or reruns the attack.

SP_ENC = "results/noise/sp_noise_results.png"
GAUSS  = "results/noise/gaussian_noise_results.png"

if os.path.exists(SP_ENC):
    # Just re-display the already-saved composite figure
    for path, title in [(SP_ENC, "Salt-and-Pepper noise results"),
                        (GAUSS,  "Gaussian noise results")]:
        if os.path.exists(path):
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            fig, ax = plt.subplots(figsize=(9, 9))
            ax.imshow(img); ax.axis('off')
            ax.set_title(title, fontsize=12, fontweight='bold')
            out = f"results/figure_{os.path.basename(path)}"
            plt.tight_layout()
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"✅ Re-saved: {out}")
else:
    # Regenerate from scratch
    print("results/noise/ not found — running noise attack pipeline ...")

    from crypto_core import load_resize, encrypt, decrypt, mse, psnr

    def add_salt_pepper(img, intensity=0.01):
        out   = img.copy()
        total = img.size
        n     = int(total * intensity / 2)
        coords = [np.random.randint(0, d, n) for d in img.shape]
        out[coords[0], coords[1]] = 255
        coords = [np.random.randint(0, d, n) for d in img.shape]
        out[coords[0], coords[1]] = 0
        return out

    os.makedirs("results/noise", exist_ok=True)

    img       = load_resize("baboon.png")
    palm_path = input("Enter palm image path: ").strip()
    key_img   = load_resize(palm_path)
    enc, keys = encrypt(img, key_img)

    sp_intens = [0.01, 0.05]
    sp_enc_list, sp_dec_list = [], []

    for inten in sp_intens:
        ne = add_salt_pepper(enc, inten)
        nd = decrypt(ne, keys)
        mv = mse(img, nd); pv = psnr(mv)
        sp_enc_list.append(ne)
        sp_dec_list.append((nd, inten, mv, pv))

    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    fig.suptitle("Salt-and-Pepper Noise Attack — Baboon Image (Biometric Palm Key)",
                 fontsize=12, fontweight='bold')

    for col in range(2):
        nd, inten, mv, pv = sp_dec_list[col]
        axes[0][col].imshow(cv2.cvtColor(sp_enc_list[col], cv2.COLOR_BGR2RGB))
        axes[0][col].set_title(f"Encrypted\nS&P intensity = {inten}", fontsize=9)
        axes[0][col].set_xlabel(['(a)', '(b)'][col], fontsize=12, fontweight='bold')
        axes[0][col].set_xticks([]); axes[0][col].set_yticks([])

        axes[1][col].imshow(cv2.cvtColor(nd, cv2.COLOR_BGR2RGB))
        axes[1][col].set_title(f"Decrypted\nPSNR = {pv:.2f} dB", fontsize=9)
        axes[1][col].set_xlabel(['(c)', '(d)'][col], fontsize=12, fontweight='bold')
        axes[1][col].set_xticks([]); axes[1][col].set_yticks([])

    axes[0][0].set_ylabel("Noisy Encrypted", fontsize=10, fontweight='bold')
    axes[1][0].set_ylabel("Decrypted",       fontsize=10, fontweight='bold')

    fig.text(0.5, -0.02,
             "Figure. Salt-and-pepper noise decryption results with intensity "
             "(a)(c) 0.01 and (b)(d) 0.05.",
             ha='center', fontsize=9, style='italic')

    plt.tight_layout()
    out = "results/noise/sp_noise_results.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✅ Figure saved: {out}")

print("\n--- PLOT COMPLETED ---")