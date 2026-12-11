# Biometric Palm-Key Image Encryption — Full Pipeline

## Project Structure

```
palm_crypto/
├── crypto_core.py        ← shared encrypt/decrypt engine (all others import this)
├── encrypt.py            ← encrypt baboon.png with palm image
├── decrypt.py            ← decrypt back using same palm image
├── analysis.py           ← entropy, NPCR/UACI, MSE/PSNR, histograms
├── nist_test.py          ← 16 NIST SP800-22 randomness tests
├── noise_attacks.py      ← Gaussian + Salt&Pepper noise attacks
├── occlusion_attack.py   ← 25/50/75/plus occlusion attacks
├── error_check_mse.py    ← pixel-level MSE/PSNR verification
├── check_image.py        ← sanity check image properties
├── plot_results.py       ← plot occlusion results from saved files
└── plot_sp_noise.py      ← plot noise results from saved files
```

## Prerequisites

```bash
pip install opencv-python numpy pycryptodome scipy matplotlib
```

Place `baboon.png` (256×256 or any size) in the same directory.
Place your private `Palm.png` in the same directory before running encryption
or decryption. Do not commit `Palm.png` or the generated `keys.npy`; both are
excluded by `.gitignore`.

---

## Recommended Run Order

### Step 1 — Check your plain image
```bash
python check_image.py baboon.png
```

### Step 2 — Encrypt
```bash
python encrypt.py
# → encrypted.png  +  keys.npy
```

### Step 3 — Decrypt
```bash
python decrypt.py
# → decrypted.png
```

### Step 4 — Verify decryption quality
```bash
python error_check_mse.py
# MSE should be 0, PSNR should be ∞ (perfect lossless)
```

### Step 5 — Full security analysis
```bash
python analysis.py
# Entropy, NPCR, UACI, MSE/PSNR, histogram plots
# → results/analysis/histogram_analysis.png
```

### Step 6 — NIST randomness tests
```bash
python nist_test.py
# Takes ~1-2 minutes; runs all 16 NIST SP800-22 tests
```

### Step 7 — Noise attack robustness
```bash
python noise_attacks.py
# → results/noise/gaussian_noise_results.png
# → results/noise/sp_noise_results.png
```

### Step 8 — Occlusion attack robustness
```bash
python occlusion_attack.py
# → results/occlusion_results.png
# → results/occlusion_encrypted/
# → results/occlusion_decrypted/
```

### Step 9 — Re-plot results (optional)
```bash
python plot_results.py    # re-plots occlusion grid
python plot_sp_noise.py   # re-plots S&P noise grid
```

---

## Encryption Algorithm Summary

```
Palm Image
    │
    ▼
SHA-256 → K_R, K_G, K_B (per-channel binary keys, 32 bits each)
    │
    ├─ AES-MD5 keys: aesR, aesG, aesB
    └─ XOR scalars: KR_X, KG_X, KB_X

For each channel (R, G, B):
    MD5(channel) → hidden layer → MD → SD (scramble seed)

Encryption pipeline:
    1. AES-CTR block scramble  (seed = SD)
    2. XOR with scalar key     (KR_X / KG_X / KB_X)
    3. AES-CTR block scramble  (seed = SD ⊕ constant)
    4. RGB inter-channel mix   (roll-XOR)
    5. XOR with pseudo-random diffusion layer PD
```

---

## Notes

- All images are resized to 256×256 internally.
- `keys.npy` stores all derived keys — keep it secret alongside the palm image.
- The palm image **must** be identical (same file, same resize) for decryption to work.
- For attack tests, `encrypt()` is called internally so no pre-existing `encrypted.png` is required.