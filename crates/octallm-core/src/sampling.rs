//! Sampling: temperature / top-k / top-p / min-p / penalties.
//!
//! The engine runs the expensive part on the device (a top-128 logits
//! reduction) and finishes here. Because every penalty below can only *decrease*
//! a logit, restricting the sampler to the top-128 candidates is equivalent to
//! sampling over the full vocabulary up to the truncation that top-k/top-p
//! already perform.

use std::collections::HashMap;

/// Sampling parameters, resolved per request.
#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        SampleParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.08,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }
}


/// Small, fast, deterministic RNG (xoshiro256** seeded by splitmix64).
#[derive(Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        Rng { s: [next(), next(), next(), next()] }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    pub fn next_f32(&mut self) -> f32 {
        // 24 random mantissa bits in [0, 1)
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }
}

/// Applies repetition/presence/frequency penalties (all of which only lower a
/// logit) to a dense candidate vector.
pub fn apply_penalties(vals: &mut [f32], ids: &[u32], p: &SampleParams, counts: &HashMap<u32, u32>) {
    if p.repetition_penalty <= 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 {
        return;
    }
    for (v, &id) in vals.iter_mut().zip(ids.iter()) {
        let c = match counts.get(&id) {
            Some(&c) => c as f32,
            None => continue,
        };
        if p.repetition_penalty > 1.0 {
            if *v > 0.0 {
                *v /= p.repetition_penalty;
            } else {
                *v *= p.repetition_penalty;
            }
        }
        if p.presence_penalty != 0.0 {
            *v -= p.presence_penalty;
        }
        if p.frequency_penalty != 0.0 {
            *v -= p.frequency_penalty * c;
        }
    }
}

/// Samples one token from `(vals, ids)` candidates (already the top-k logits).
///
/// `counts` maps token id -> occurrence count in the sequence so far (used by the
/// penalties).
pub fn sample(
    vals: &[f32],
    ids: &[u32],
    p: &SampleParams,
    counts: &HashMap<u32, u32>,
    rng: &mut Rng,
) -> u32 {
    let k = vals.len();
    if k == 0 {
        return 0;
    }
    let mut v = vals.to_vec();
    let mut id = ids.to_vec();
    apply_penalties(&mut v, &id, p, counts);

    if p.temperature <= 0.0 {
        // greedy
        let mut best = 0usize;
        for i in 1..k {
            if v[i] > v[best] {
                best = i;
            }
        }
        return id[best];
    }

    // sort descending by penalised logit
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then_with(|| id[a].cmp(&id[b])));
    v = order.iter().map(|&i| v[i]).collect();
    id = order.iter().map(|&i| id[i]).collect();

    // temperature
    let inv_t = 1.0 / p.temperature;
    for x in v.iter_mut() {
        *x *= inv_t;
    }
    // softmax over candidates (max subtraction for stability)
    let mx = v[0];
    let mut probs: Vec<f32> = v.iter().map(|&x| (x - mx).exp()).collect();
    let mut sum: f32 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return id[0];
    }
    for x in probs.iter_mut() {
        *x /= sum;
    }

    // top-k
    let kmax = if p.top_k == 0 { k } else { p.top_k.min(k) };
    // min-p relative to the best candidate
    let p_max = probs[0];
    let min_p = if p.min_p > 0.0 { p.min_p * p_max } else { 0.0 };

    // top-p / min-p truncation over the sorted candidates
    let mut cut = kmax;
    let mut cum = 0.0f32;
    for i in 0..kmax {
        cum += probs[i];
        if probs[i] < min_p || cum > p.top_p {
            cut = i + 1;
            break;
        }
    }
    let cut = cut.max(1);
    sum = probs[..cut].iter().sum();
    if !(sum > 0.0) {
        return id[0];
    }
    let mut r = rng.next_f32() * sum;
    for i in 0..cut {
        r -= probs[i];
        if r <= 0.0 {
            return id[i];
        }
    }
    id[cut - 1]
}

/// Greedy token choice (used by `temperature == 0` paths and tests).
pub fn argmax(vals: &[f32], ids: &[u32]) -> u32 {
    let mut best = 0usize;
    for i in 1..vals.len() {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    ids[best]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let x = a.next_f32();
            assert_eq!(x, b.next_f32());
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn greedy_matches_argmax() {
        let mut p = SampleParams::default();
        p.temperature = 0.0;
        let vals = [1.0, 5.0, 3.0];
        let ids = [7, 8, 9];
        let mut rng = Rng::new(1);
        assert_eq!(sample(&vals, &ids, &p, &HashMap::new(), &mut rng), 8);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut p = SampleParams::default();
        p.top_k = 1;
        p.temperature = 1.0;
        let vals = [1.0, 5.0, 3.0];
        let ids = [7, 8, 9];
        let mut rng = Rng::new(1);
        assert_eq!(sample(&vals, &ids, &p, &HashMap::new(), &mut rng), 8);
    }
}
