"""
=====================================
Author  : (Neel Dutta)
Purpose : Implements the SHA-256 cryptographic hash function as specified
          in FIPS PUB 180-4, without using any external libraries.

How SHA-256 works (high level):
  1. Pre-processing  — pad the message so its length ≡ 448 (mod 512)
  2. Parsing         — split into 512-bit (64-byte) blocks
  3. Compression     — run 64 rounds of mixing on each block, updating
                       eight 32-bit working variables (a–h)
  4. Final hash      — concatenate the eight 32-bit state words → 256 bits

Key operations used:
  - Ch(x,y,z)  = (x AND y) XOR (NOT x AND z)   — "choose"
  - Maj(x,y,z) = (x AND y) XOR (x AND z) XOR (y AND z)  — "majority"
  - ROTR(x, n) = circular right rotation of 32-bit word x by n bits
  - Σ0, Σ1     = fixed rotations applied to working variables a and e
  - σ0, σ1     = fixed rotations applied during message schedule expansion
"""

import struct


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# First 32 bits of the fractional parts of the cube roots of the first
# 64 prime numbers.  These are the per-round constants K[0..63].
K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]

# First 32 bits of the fractional parts of the square roots of the first
# 8 prime numbers.  These are the initial hash values H[0..7].
INITIAL_HASH = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]


# ---------------------------------------------------------------------------
# Bit operations (all operate on unsigned 32-bit integers)
# ---------------------------------------------------------------------------

MASK32 = 0xFFFFFFFF  # used to keep arithmetic inside 32 bits


def rotr(x: int, n: int) -> int:
    """Circular right rotation of 32-bit word x by n positions."""
    return ((x >> n) | (x << (32 - n))) & MASK32


def ch(x: int, y: int, z: int) -> int:
    """Choose: for each bit position, x selects from y (if 1) or z (if 0)."""
    return (x & y) ^ (~x & z) & MASK32


def maj(x: int, y: int, z: int) -> int:
    """Majority: output bit is whichever value (0 or 1) appears most."""
    return (x & y) ^ (x & z) ^ (y & z)


def sigma0(x: int) -> int:
    """Upper-case Sigma-0 (applied to working variable a each round)."""
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def sigma1(x: int) -> int:
    """Upper-case Sigma-1 (applied to working variable e each round)."""
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def gamma0(x: int) -> int:
    """Lower-case sigma-0 (used in message schedule expansion)."""
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)


def gamma1(x: int) -> int:
    """Lower-case sigma-1 (used in message schedule expansion)."""
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)


# ---------------------------------------------------------------------------
# Pre-processing: padding
# ---------------------------------------------------------------------------

def pad_message(message: bytes) -> bytes:
    """
    Pad the message so its bit length ≡ 448 (mod 512).

    Padding rule (FIPS 180-4 §5.1.1):
      1. Append a single '1' bit  (i.e. byte 0x80)
      2. Append '0' bits until length ≡ 448 bits (mod 512)
      3. Append the original message length as a 64-bit big-endian integer

    The final padded length is always a multiple of 512 bits (64 bytes).
    """
    msg_len_bits = len(message) * 8          # original length in bits

    message += b'\x80'                        # step 1: append 1-bit

    # step 2: append 0x00 bytes until len ≡ 56 (mod 64)  [56 bytes = 448 bits]
    while len(message) % 64 != 56:
        message += b'\x00'

    # step 3: append original length as 8-byte big-endian integer
    message += struct.pack('>Q', msg_len_bits)

    return message


# ---------------------------------------------------------------------------
# Core compression: process one 512-bit block
# ---------------------------------------------------------------------------

def process_block(block: bytes, hash_values: list[int]) -> list[int]:
    """
    Run the SHA-256 compression function on a single 64-byte block.

    Steps:
      1. Prepare the 64-word message schedule W[0..63]
         - W[0..15]  : 16 words parsed directly from the block
         - W[16..63] : expanded using γ0 / γ1 mixing
      2. Initialise working variables a–h from the current hash state
      3. Run 64 rounds of mixing
      4. Add compressed values back into hash state (mod 2^32)
    """
    # --- 1. Message schedule ---
    W = list(struct.unpack('>16I', block))   # 16 big-endian 32-bit words
    for i in range(16, 64):
        w = (gamma1(W[i - 2]) + W[i - 7] + gamma0(W[i - 15]) + W[i - 16]) & MASK32
        W.append(w)

    # --- 2. Initialise working variables ---
    a, b, c, d, e, f, g, h = hash_values

    # --- 3. 64 rounds ---
    for i in range(64):
        T1 = (h + sigma1(e) + ch(e, f, g) + K[i] + W[i]) & MASK32
        T2 = (sigma0(a) + maj(a, b, c)) & MASK32

        h = g
        g = f
        f = e
        e = (d + T1) & MASK32
        d = c
        c = b
        b = a
        a = (T1 + T2) & MASK32

    # --- 4. Add back into hash state ---
    return [
        (hash_values[0] + a) & MASK32,
        (hash_values[1] + b) & MASK32,
        (hash_values[2] + c) & MASK32,
        (hash_values[3] + d) & MASK32,
        (hash_values[4] + e) & MASK32,
        (hash_values[5] + f) & MASK32,
        (hash_values[6] + g) & MASK32,
        (hash_values[7] + h) & MASK32,
    ]


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def sha256(message: bytes) -> str:
    """
    Compute the SHA-256 digest of `message` and return it as a hex string.

    Args:
        message: The raw bytes to hash.

    Returns:
        A 64-character lowercase hex string (256 bits).
    """
    padded = pad_message(message)

    hash_values = INITIAL_HASH[:]              # work on a copy

    # Process each 64-byte (512-bit) block
    for block_start in range(0, len(padded), 64):
        block = padded[block_start : block_start + 64]
        hash_values = process_block(block, hash_values)

    # Pack the eight 32-bit words into the final 256-bit digest
    digest = struct.pack('>8I', *hash_values)
    return digest.hex()


# ---------------------------------------------------------------------------
# Demo / self-test
# ---------------------------------------------------------------------------

def _verify(label: str, data: bytes, expected: str) -> None:
    """Helper that prints PASS / FAIL for each test vector."""
    result = sha256(data)
    status = "PASS" if result == expected else "FAIL"
    print(f"[{status}] {label}")
    if status == "FAIL":
        print(f"       got      : {result}")
        print(f"       expected : {expected}")


if __name__ == "__main__":
    import hashlib

    print("=" * 60)
    print("SHA-256 from scratch — self-test against hashlib")
    print("=" * 60)

    # NIST test vectors
    test_vectors = [
        ("empty string",       b""),
        ("'abc'",              b"abc"),
        ("NIST vector 2",      b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        ("1 million 'a'",      b"a" * 1_000_000),
        ("short phrase",       b"hello, world!"),
        ("binary data",        bytes(range(256))),
    ]

    all_pass = True
    for label, data in test_vectors:
        expected = hashlib.sha256(data).hexdigest()
        result   = sha256(data)
        ok = result == expected
        if not ok:
            all_pass = False
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<30}  {result[:16]}...")

    print()
    print("All tests passed!" if all_pass else "Some tests FAILED — check output above.")

    # Interactive demo
    print()
    print("=" * 60)
    print("Interactive demo")
    print("=" * 60)
    demos = [
        b"Hello, World!",
        b"Hello, World!",    # same input → same hash (determinism)
        b"Hello, world!",    # 1-bit difference → completely different hash (avalanche)
    ]
    prev = None
    for msg in demos:
        h = sha256(msg)
        note = ""
        if prev is not None:
            note = " ← same hash" if h == prev else " ← avalanche effect!"
        print(f"  sha256({msg!r:<22}) = {h}{note}")
        prev = h
