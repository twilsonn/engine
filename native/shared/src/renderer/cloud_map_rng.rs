//! NumPy's `np.random.default_rng(seed)` (SeedSequence + PCG64) and the two
//! draws the cloud-map generator makes from it, bit for bit, so the live GPU
//! maps (`cloud_map_gen`) come out of the same random lattices as a game's
//! offline bake (scripts/cloud-noise.py in Bloom Car POC). Any other use
//! would do better with a plain hash; this one exists to match that script.
//!
//! Follows numpy/random/bit_generator.pyx (SeedSequence), numpy/random/src/
//! pcg64 (PCG64 XSL-RR 128/64 with numpy's 32-bit half buffer) and
//! distributions.c (`next_float`, `buffered_bounded_lemire_uint32`).

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

/// SeedSequence(seed).pool for a seed below 2^64 with no spawn key.
fn seed_pool(seed: u64) -> [u32; POOL_SIZE] {
    let entropy: Vec<u32> = if seed == 0 {
        vec![0]
    } else if seed >> 32 == 0 {
        vec![seed as u32]
    } else {
        vec![seed as u32, (seed >> 32) as u32]
    };
    let mut hash_const = INIT_A;
    let mut hashmix = |value: u32| {
        let mut value = value ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_A);
        value = value.wrapping_mul(hash_const);
        value ^ (value >> XSHIFT)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        r ^ (r >> XSHIFT)
    };
    let mut pool = [0u32; POOL_SIZE];
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for src in 0..POOL_SIZE {
        for dst in 0..POOL_SIZE {
            if src != dst {
                let h = hashmix(pool[src]);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    pool
}

/// SeedSequence.generate_state(4, np.uint64).
fn generate_state(pool: [u32; POOL_SIZE]) -> [u64; 4] {
    let mut hash_const = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % POOL_SIZE] ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash_const);
        *w = v ^ (v >> XSHIFT);
    }
    std::array::from_fn(|i| words[i * 2] as u64 | (words[i * 2 + 1] as u64) << 32)
}

const PCG_MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// `np.random.default_rng(seed)`: PCG64 plus numpy's buffered upper half for
/// 32-bit draws, which carries over between draws of different kinds.
#[derive(Clone)]
pub(super) struct NumpyRng {
    state: u128,
    inc: u128,
    half: Option<u32>,
}

impl NumpyRng {
    pub(super) fn new(seed: u64) -> Self {
        let s = generate_state(seed_pool(seed));
        let init_state = (s[0] as u128) << 64 | s[1] as u128;
        let init_seq = (s[2] as u128) << 64 | s[3] as u128;
        let mut rng = Self {
            state: 0,
            inc: (init_seq << 1) | 1,
            half: None,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    /// Skip `n` 64-bit draws in O(log n) (PCG's jump ahead), so threads can
    /// each draw their own stretch of the stream. Only before any 32-bit draw
    /// (the buffered half would be skipped wrongly).
    pub(super) fn advance(&mut self, n: u64) {
        debug_assert!(self.half.is_none());
        let (mut acc_mult, mut acc_plus) = (1u128, 0u128);
        let (mut cur_mult, mut cur_plus) = (PCG_MULT, self.inc);
        let mut delta = n;
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    pub(super) fn next_u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next_u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    /// `rng.random(dtype=np.float32)`: 24 random bits in 0..1.
    pub(super) fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// One of `rng.integers(0, n)` (n <= 2^32 - 1): Lemire's method on 32
    /// bits, with numpy's rejection threshold.
    pub(super) fn below(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        let mut m = self.next_u32() as u64 * n as u64;
        let mut leftover = m as u32;
        if leftover < n {
            let threshold = (u32::MAX - (n - 1)) % n;
            while leftover < threshold {
                m = self.next_u32() as u64 * n as u64;
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values printed by NumPy 2.5: np.random.SeedSequence(1).pool,
    // .generate_state(4, np.uint64), default_rng(1).bit_generator.random_raw(3),
    // .integers(0, 12, size=10), .random(5, dtype=np.float32), .integers(0, 12, size=3).

    #[test]
    fn seed_sequence_matches_numpy() {
        assert_eq!(
            seed_pool(1),
            [0xa137e185, 0x0de2fab1, 0x950eae78, 0x54dd0a81]
        );
        assert_eq!(
            generate_state(seed_pool(1)),
            [
                0x672d8ee56d6791ff,
                0x8ae19ca14eb1072c,
                0x4915796d1322fc4a,
                0xd0cc2bdcaba049bd
            ]
        );
    }

    #[test]
    fn raw_draws_match_numpy() {
        let mut rng = NumpyRng::new(1);
        assert_eq!(
            [rng.next_u64(), rng.next_u64(), rng.next_u64()],
            [0x8306bdf37922e4ff, 0xf35196bbc152a866, 0x24e7a4f608ec18cd]
        );
    }

    #[test]
    fn integers_and_floats_share_numpys_half_buffer() {
        let mut rng = NumpyRng::new(1);
        let ints: Vec<u32> = (0..10).map(|_| rng.below(12)).collect();
        assert_eq!(ints, [5, 6, 9, 11, 0, 1, 9, 11, 2, 3]);
        let floats: Vec<f32> = (0..5).map(|_| rng.next_f32()).collect();
        let expected: [f32; 5] = [
            f32::from_bits(0x3f5e7870),
            f32::from_bits(0x3ed8be3e),
            f32::from_bits(0x3e8bdcda),
            f32::from_bits(0x3f53e451),
            f32::from_bits(0x3e839474),
        ];
        assert_eq!(floats, expected);
        let more: Vec<u32> = (0..3).map(|_| rng.below(12)).collect();
        assert_eq!(more, [4, 7, 6]);
    }

    #[test]
    fn other_seeds_match_numpy() {
        let mut rng = NumpyRng::new(7);
        assert_eq!(
            (0..5).map(|_| rng.below(12)).collect::<Vec<_>>(),
            [11, 7, 8, 10, 6]
        );
        let mut rng = NumpyRng::new(123456789012);
        assert_eq!(
            (0..5).map(|_| rng.below(12)).collect::<Vec<_>>(),
            [11, 6, 8, 1, 2]
        );
    }

    #[test]
    fn advancing_skips_as_many_draws() {
        for n in [0u64, 1, 2, 3, 1000, 123_457] {
            let mut stepped = NumpyRng::new(5);
            for _ in 0..n {
                stepped.next_u64();
            }
            let mut jumped = NumpyRng::new(5);
            jumped.advance(n);
            assert_eq!(
                (jumped.next_u64(), jumped.next_u64()),
                (stepped.next_u64(), stepped.next_u64()),
                "after {n} draws"
            );
        }
    }
}
