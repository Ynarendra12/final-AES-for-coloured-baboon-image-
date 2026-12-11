"""
crypto_core.py
==============
Shared encryption / decryption primitives for the Biometric Palm Key project.
All other scripts import from here — no code duplication.
"""

import cv2
import numpy as np
import hashlib
import struct
from Crypto.Cipher import AES

SIZE  = 256   # All images are resized to SIZE x SIZE
BLOCK = 16    # AES block-scramble tile size


# ─────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────

def load_resize(path):
    """Read an image from disk and resize to SIZE x SIZE."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.resize(img, (SIZE, SIZE))


# ─────────────────────────────────────────────────────────
# Key derivation
# ─────────────────────────────────────────────────────────

def xor_bin(a, b):
    return ''.join('0' if x == y else '1' for x, y in zip(a, b))


def derive_channel_keys(key_img):
    """
    SHA-256 hash of palm image → per-channel keys K_R, K_G, K_B
    and derived AES keys + XOR scalars.
    """
    sha     = hashlib.sha256(key_img.tobytes()).digest()
    sha_bin = ''.join(format(b, '08b') for b in sha)
    D       = [sha_bin[i*32:(i+1)*32] for i in range(8)]

    K_R = xor_bin(xor_bin(D[0], D[1]), xor_bin(D[2], D[3]))
    K_G = xor_bin(xor_bin(D[1], D[2]), xor_bin(D[3], D[4]))
    K_B = xor_bin(xor_bin(D[2], D[3]), xor_bin(D[4], D[5]))

    KR_X = int(K_R, 2) % 256
    KG_X = int(K_G, 2) % 256
    KB_X = int(K_B, 2) % 256

    aesR = hashlib.md5(K_R.encode()).digest()
    aesG = hashlib.md5(K_G.encode()).digest()
    aesB = hashlib.md5(K_B.encode()).digest()

    return K_R, K_G, K_B, KR_X, KG_X, KB_X, aesR, aesG, aesB


# ─────────────────────────────────────────────────────────
# Hidden layer + MD/SD derivation
# ─────────────────────────────────────────────────────────

def _hidden_layer(val, key):
    v   = int(val, 2)
    k   = int(key[:32], 2)
    rot = ((v << 7) | (v >> (32 - 7))) & 0xffffffff
    return format(rot ^ k, '032b')


def derive_md_sd(channel, key):
    """
    MD5 of a channel → MDK → hidden-layer MD → SD.
    Returns (MD, SD) as 32-char binary strings.
    """
    md5  = hashlib.md5(channel.tobytes()).hexdigest()
    M1, M2, M3, M4 = (int(md5[i*8:(i+1)*8], 16) for i in range(4))
    MDK  = format(M1 ^ M2 ^ M3 ^ M4, '032b')
    MD   = _hidden_layer(MDK, key)
    SD   = xor_bin(key[:32], MD)
    return MD, SD


# ─────────────────────────────────────────────────────────
# AES-CTR permutation
# ─────────────────────────────────────────────────────────

def aes_perm(n, aes_key, seed):
    """Generate a permutation of length n using AES-CTR stream."""
    nonce  = struct.pack(">Q", seed & 0xffffffffffffffff)
    cipher = AES.new(aes_key, AES.MODE_CTR, nonce=nonce)
    stream = cipher.encrypt(bytes(n * 4))
    vals   = [int.from_bytes(stream[i*4:(i+1)*4], 'big') for i in range(n)]
    return sorted(range(n), key=lambda i: vals[i])


# ─────────────────────────────────────────────────────────
# Block scrambling / inverse
# ─────────────────────────────────────────────────────────

def scramble(channel, aes_key, seed):
    h, w   = channel.shape
    blocks = [channel[i:i+BLOCK, j:j+BLOCK]
              for i in range(0, h, BLOCK)
              for j in range(0, w, BLOCK)]
    perm      = aes_perm(len(blocks), aes_key, seed)
    scrambled = [blocks[i] for i in perm]
    out = np.zeros_like(channel)
    k   = 0
    for i in range(0, h, BLOCK):
        for j in range(0, w, BLOCK):
            out[i:i+BLOCK, j:j+BLOCK] = scrambled[k]
            k += 1
    return out


def inverse_scramble(channel, aes_key, seed):
    h, w   = channel.shape
    blocks = [channel[i:i+BLOCK, j:j+BLOCK]
              for i in range(0, h, BLOCK)
              for j in range(0, w, BLOCK)]
    perm     = aes_perm(len(blocks), aes_key, seed)
    inv      = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    restored = [blocks[i] for i in inv]
    out = np.zeros_like(channel)
    k   = 0
    for i in range(0, h, BLOCK):
        for j in range(0, w, BLOCK):
            out[i:i+BLOCK, j:j+BLOCK] = restored[k]
            k += 1
    return out


# ─────────────────────────────────────────────────────────
# RGB mixing / inverse
# ─────────────────────────────────────────────────────────

def rgb_mix(R, G, B):
    Bp = B
    Gp = G ^ np.roll(Bp, 1, axis=0)
    Rp = R ^ np.roll(Gp, 1, axis=1)
    return Rp, Gp, Bp


def inverse_rgb_mix(Rp, Gp, Bp):
    B = Bp
    G = Gp ^ np.roll(B,  1, axis=0)
    R = Rp ^ np.roll(Gp, 1, axis=1)
    return R, G, B


# ─────────────────────────────────────────────────────────
# High-level encrypt / decrypt (in-memory, returns all keys)
# ─────────────────────────────────────────────────────────

def encrypt(img, key_img):
    """
    Encrypt a BGR image using a palm biometric key image.

    Returns
    -------
    enc  : encrypted BGR image (numpy uint8)
    keys : dict of all derived keys / seeds needed for decryption
    """
    B, G, R = cv2.split(img)

    K_R, K_G, K_B, KR_X, KG_X, KB_X, aesR, aesG, aesB = \
        derive_channel_keys(key_img)

    _, SD_R = derive_md_sd(R, K_R)
    _, SD_G = derive_md_sd(G, K_G)
    _, SD_B = derive_md_sd(B, K_B)

    # Pass 1 – block scramble
    ZR = scramble(R, aesR, int(SD_R, 2))
    ZG = scramble(G, aesG, int(SD_G, 2))
    ZB = scramble(B, aesB, int(SD_B, 2))

    # XOR confusion
    ZR ^= np.uint8(KR_X)
    ZG ^= np.uint8(KG_X)
    ZB ^= np.uint8(KB_X)

    # Pass 2 – block scramble (different seeds)
    ZR = scramble(ZR, aesR, int(SD_R, 2) ^ 0xA5A5A5A5)
    ZG = scramble(ZG, aesG, int(SD_G, 2) ^ 0x5A5A5A5A)
    ZB = scramble(ZB, aesB, int(SD_B, 2) ^ 0xF0F0F0F0)

    # RGB inter-channel mixing
    ZR, ZG, ZB = rgb_mix(ZR, ZG, ZB)

    # Pseudo-random diffusion layer
    seed = (int(K_R, 2) ^ int(K_G, 2) ^ int(K_B, 2)) & 0xffffffff
    PD   = np.random.default_rng(seed).integers(0, 256, (SIZE, SIZE), dtype=np.uint8)

    ER = ZR ^ PD
    EG = ZG ^ PD
    EB = ZB ^ PD

    enc  = cv2.merge((EB, EG, ER))
    keys = dict(K_R=K_R, K_G=K_G, K_B=K_B,
                KR_X=KR_X, KG_X=KG_X, KB_X=KB_X,
                aesR=aesR, aesG=aesG, aesB=aesB,
                SD_R=SD_R, SD_G=SD_G, SD_B=SD_B,
                PD=PD)
    return enc, keys


def decrypt(enc, keys):
    """
    Decrypt an encrypted BGR image using the keys dict returned by encrypt().
    """
    K_R  = keys['K_R'];  K_G  = keys['K_G'];  K_B  = keys['K_B']
    KR_X = keys['KR_X']; KG_X = keys['KG_X']; KB_X = keys['KB_X']
    aesR = keys['aesR']; aesG = keys['aesG']; aesB = keys['aesB']
    SD_R = keys['SD_R']; SD_G = keys['SD_G']; SD_B = keys['SD_B']
    PD   = keys['PD']

    EB, EG, ER = cv2.split(enc)

    ZR = ER ^ PD
    ZG = EG ^ PD
    ZB = EB ^ PD

    ZR, ZG, ZB = inverse_rgb_mix(ZR, ZG, ZB)

    ZR = inverse_scramble(ZR, aesR, int(SD_R, 2) ^ 0xA5A5A5A5)
    ZG = inverse_scramble(ZG, aesG, int(SD_G, 2) ^ 0x5A5A5A5A)
    ZB = inverse_scramble(ZB, aesB, int(SD_B, 2) ^ 0xF0F0F0F0)

    ZR ^= np.uint8(KR_X)
    ZG ^= np.uint8(KG_X)
    ZB ^= np.uint8(KB_X)

    ZR = inverse_scramble(ZR, aesR, int(SD_R, 2))
    ZG = inverse_scramble(ZG, aesG, int(SD_G, 2))
    ZB = inverse_scramble(ZB, aesB, int(SD_B, 2))

    return cv2.merge((ZB, ZG, ZR))


# ─────────────────────────────────────────────────────────
# Quality metrics
# ─────────────────────────────────────────────────────────

def mse(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)

def psnr(mse_val, max_pixel=255.0):
    from math import log10
    if mse_val == 0:
        return float('inf')
    return 10 * log10(max_pixel ** 2 / mse_val)