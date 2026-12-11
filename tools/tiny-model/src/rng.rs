//! Deterministic PRNG (splitmix64) plus the exact splitmix-based helpers used by
//! the HF `qwen4_moe` reference implementation for the PLE n-gram tables.
//!
//! Everything here is pure integer/deterministic floating point math, so two runs
//! with the same seed produce byte-identical weights.

/// SplitMix64 mixing constants (same as the HF reference).
pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

/// A splitmix64 stream. Used for all weight initialisation.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        // Mix the user seed once so that seed=0 is not degenerate.
        let mut rng = Self { state: seed };
        rng.state = rng.next_u64() ^ 0xD1B5_4A32_D192_ED03;
        rng
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_M1);
        z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_M2);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0) // 2^-53
    }

    /// Uniform in `(0, 1)`.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        loop {
            let u = self.next_f64();
            if u > 0.0 {
                return u;
            }
        }
    }

    /// Standard normal, Box-Muller.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Uniform in `[lo, hi)`.
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// Byte-for-byte port of the HF reference `_splitmix64`.
fn hf_splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Port of `_build_layer_multipliers` from the HF reference implementation.
pub fn build_layer_multipliers(
    unigram_vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            let multiplier = 2 * (hf_splitmix64(value) % half_bound) + 1;
            multiplier as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Port of `_find_nth_prime_after` from the HF reference implementation.
pub fn find_nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Derives the per-head vocabulary sizes / offsets / padded total for the PLE
/// n-gram embedding, exactly like `Qwen4MoeTextNGramEmbedding.__init__`.
pub struct NGramSpec {
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub total_vocab: u64,
    pub padded_vocab: u64,
    pub rows_per_shard: u64,
}

pub fn ngram_spec(
    ngram_vocab_size_base: u64,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_layer_index: u64,
    divisor: u64,
    split_parts: u64,
) -> NGramSpec {
    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let mut vocab_sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total: u64 = 0;
    for head_idx in 0..ngram_heads {
        let global_head_idx = ple_layer_index * ngram_heads as u64 + head_idx as u64;
        let size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1);
        vocab_sizes.push(size as i64);
        offsets.push(total as i64);
        total += size;
    }
    let padded_vocab = total.div_ceil(divisor) * divisor;
    let rows_per_shard = padded_vocab / split_parts;
    NGramSpec {
        vocab_sizes,
        offsets,
        total_vocab: total,
        padded_vocab,
        rows_per_shard,
    }
}
