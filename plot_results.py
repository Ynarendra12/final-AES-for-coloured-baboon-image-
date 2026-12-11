"""
plot_results.py
===============
Plot the occlusion attack results grid from previously saved images.

Prerequisites:
    Run occlusion_attack.py first.

Output:
    results/figure_occlusion_baboon.png
"""

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

enc_paths = {
    '(a) 25% Occ':  'results/occlusion_encrypted/occ_25.png',
    '(b) 50% Occ':  'results/occlusion_encrypted/occ_50.png',
    '(c) 75% Occ':  'results/occlusion_encrypted/occ_75.png',
    '(d) Plus Occ': 'results/occlusion_encrypted/occ_plus.png',
}
dec_paths = {
    '(e) Dec 25%':  'results/occlusion_decrypted/dec_25.png',
    '(f) Dec 50%':  'results/occlusion_decrypted/dec_50.png',
    '(g) Dec 75%':  'results/occlusion_decrypted/dec_75.png',
    '(h) Dec Plus': 'results/occlusion_decrypted/dec_plus.png',
}

# Check all files exist
missing = [p for p in list(enc_paths.values()) + list(dec_paths.values())
           if not os.path.exists(p)]
if missing:
    print("❌ Missing files — run occlusion_attack.py first:")
    for p in missing:
        print(f"   {p}")
    raise SystemExit(1)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Figure: Occlusion Attack Results — Baboon Image (Biometric Palm Key)",
             fontsize=13, fontweight='bold')

for i, (label, path) in enumerate(enc_paths.items()):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    axes[0][i].imshow(img)
    axes[0][i].set_title(label, fontsize=10)
    axes[0][i].axis('off')

for i, (label, path) in enumerate(dec_paths.items()):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    axes[1][i].imshow(img)
    axes[1][i].set_title(label, fontsize=10)
    axes[1][i].axis('off')

axes[0][0].set_ylabel("Occluded Encrypted", fontsize=10, fontweight='bold')
axes[1][0].set_ylabel("Decrypted",          fontsize=10, fontweight='bold')

plt.tight_layout()
out = "results/figure_occlusion_baboon.png"
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Figure saved: {out}")