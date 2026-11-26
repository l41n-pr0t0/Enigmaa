//! Trajectory prediction for traffic vehicles.
//!
//! * `ConstVel`: constant-velocity baseline with a hand-set spread.
//! * `Learned`: MLP (candle) predicting the residual over constant velocity,
//!   heteroscedastic Gaussian head (aleatoric) + MC dropout (epistemic).
//!
//! Both spreads are rescaled by a split-conformal factor `q` so that the whole
//! K-step box `|err| <= q * sigma` covers 90 % of held-out trajectories.

use crate::agent::{self, Action};
use crate::scenario::Scenario;
use crate::sim::{EGO, POLICY_DT, POLICY_EVERY, World};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{AdamW, Linear, Optimizer, ParamsAdamW, VarBuilder, VarMap, linear};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Prediction steps and their spacing: 10 x 0.4 s = 4 s horizon.
pub const K: usize = 10;
pub const PRED_DT: f64 = 0.4;
const TICKS_PER_STEP: usize = (PRED_DT / POLICY_DT + 0.5) as usize;
pub const NF: usize = 16;
const OUT: usize = 2 * K;
const HID: usize = 128;
const P_DROP: f64 = 0.1;
const MC_SAMPLES: usize = 8;
/// Residual targets are divided by this before training.
const SCALE: f32 = 10.0;
pub const ALPHA: f64 = 0.10;

#[derive(Clone, Copy, Debug, Default)]
pub struct PredPoint {
    pub dx: f64,
    pub dy: f64,
    pub sx: f64,
    pub sy: f64,
}
pub type Traj = [PredPoint; K];

pub trait Predictor: Sync {
    /// Future displacements (world frame, metres) of `ids`, with calibrated spreads.
    fn predict(&self, world: &World, ids: &[usize]) -> Vec<Traj>;
}

/// Observation of vehicle `i`, in its own driving frame (x forward, y to the
/// side of increasing lane index for forward traffic).
pub fn features(world: &World, i: usize) -> [f32; NF] {
    let road = &world.road;
    let v = &world.vehicles[i];
    let e = &world.vehicles[EGO];
    let d = v.dir;
    let lane = road.lane_of(v.y);
    let mut f = [0f32; NF];
    f[0] = (v.speed / 30.0) as f32;
    f[1] = (v.vy() * d / 2.0) as f32;
    f[2] = ((v.y - road.center(lane)) * d / 2.0) as f32;
    f[3] = (v.accel / 3.0) as f32;
    let (g, dv, has) = match world.leader(i, lane, true) {
        Some((j, gap)) => (
            gap.min(150.0) / 100.0,
            (v.speed - world.vehicles[j].vx() * d) / 10.0,
            1.0,
        ),
        None => (1.5, 0.0, 0.0),
    };
    (f[4], f[5], f[6]) = (g as f32, dv as f32, has as f32);
    // Neighbour lanes: +lateral side first, then -lateral side.
    for (slot, side) in [d as i64, -d as i64].into_iter().enumerate() {
        let l = lane as i64 + side;
        let base = 7 + 3 * slot;
        if l < 0 || l as usize >= road.lanes || road.dir(l as usize) != d {
            continue;
        }
        let l = l as usize;
        f[base] = 1.0;
        f[base + 1] = world
            .leader(i, l, true)
            .map_or(1.5, |(_, g)| g.min(150.0) / 100.0) as f32;
        f[base + 2] = world
            .follower(i, l)
            .map_or(1.5, |(_, g)| g.min(150.0) / 100.0) as f32;
    }
    f[13] = ((e.x - v.x) * d / 100.0).clamp(-1.5, 1.5) as f32;
    f[14] = ((e.y - v.y) * d / 8.0) as f32;
    f[15] = ((v.speed - e.vx() * d) / 10.0) as f32;
    f
}

/// Constant-velocity displacement in the vehicle's own frame.
fn cv_own(world: &World, i: usize) -> [f32; OUT] {
    let v = &world.vehicles[i];
    let mut out = [0f32; OUT];
    for k in 0..K {
        let t = (k + 1) as f64 * PRED_DT;
        out[2 * k] = (v.vx() * v.dir * t) as f32;
        out[2 * k + 1] = (v.vy() * v.dir * t) as f32;
    }
    out
}

fn cv_sigma(k: usize) -> (f64, f64) {
    let t = (k + 1) as f64 * PRED_DT;
    (0.5 + 0.5 * t, 0.2 + 0.25 * t)
}

/// Own-frame mean + spread -> world-frame trajectory.
fn to_world(dir: f64, mean: &[f32], sigma: impl Fn(usize) -> (f64, f64), q: f64) -> Traj {
    std::array::from_fn(|k| {
        let (sx, sy) = sigma(k);
        PredPoint {
            dx: dir * mean[2 * k] as f64,
            dy: dir * mean[2 * k + 1] as f64,
            sx: q * sx,
            sy: q * sy,
        }
    })
}

pub struct ConstVel {
    pub q: f64,
}

impl Predictor for ConstVel {
    fn predict(&self, world: &World, ids: &[usize]) -> Vec<Traj> {
        ids.iter()
            .map(|&i| to_world(world.vehicles[i].dir, &cv_own(world, i), cv_sigma, self.q))
            .collect()
    }
}

pub struct Learned {
    varmap: VarMap,
    l1: Linear,
    l2: Linear,
    out: Linear,
    pub q: f64,
}

/// Inverted-dropout mask from our own seeded RNG, so runs are reproducible.
fn mask(rng: &mut StdRng, rows: usize) -> candle_core::Result<Tensor> {
    let keep = (1.0 / (1.0 - P_DROP)) as f32;
    let m: Vec<f32> = (0..rows * HID)
        .map(|_| if rng.random_bool(P_DROP) { 0.0 } else { keep })
        .collect();
    Tensor::from_vec(m, (rows, HID), &Device::Cpu)
}

impl Learned {
    fn fresh() -> Result<Self> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        Ok(Self {
            l1: linear(NF, HID, vb.pp("l1"))?,
            l2: linear(HID, HID, vb.pp("l2"))?,
            out: linear(HID, 2 * OUT, vb.pp("out"))?,
            varmap,
            q: 1.0,
        })
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let mut m = Self::fresh()?;
        let weights = dir.join("predictor.safetensors");
        m.varmap.load(&weights).with_context(|| {
            format!("loading {} (run `enigmaa train` first)", weights.display())
        })?;
        m.q = Calibration::load(dir)?.q_learned;
        Ok(m)
    }

    /// Returns (mean, log-variance) in scaled residual space.
    fn forward(&self, x: &Tensor, rng: &mut StdRng) -> candle_core::Result<(Tensor, Tensor)> {
        let rows = x.dim(0)?;
        let h = self.l1.forward(x)?.relu()?.mul(&mask(rng, rows)?)?;
        let h = self.l2.forward(&h)?.relu()?.mul(&mask(rng, rows)?)?;
        let o = self.out.forward(&h)?;
        let logvar = o
            .narrow(1, OUT, OUT)?
            .affine(0.25, 0.0)?
            .tanh()?
            .affine(4.0, 0.0)?;
        Ok((o.narrow(1, 0, OUT)?, logvar))
    }

    /// Own-frame residual mean and total std (metres) for each feature row.
    pub fn predict_feats(
        &self,
        feats: &[[f32; NF]],
        seed: u64,
    ) -> candle_core::Result<Vec<([f32; OUT], [f32; OUT])>> {
        let n = feats.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let x = Tensor::from_vec(feats.concat(), (n, NF), &Device::Cpu)?.repeat((MC_SAMPLES, 1))?;
        let (mean, logvar) = self.forward(&x, &mut rng)?;
        let (mean, logvar): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (mean.to_vec2()?, logvar.to_vec2()?);
        Ok((0..n)
            .map(|i| {
                let mut mu = [0f32; OUT];
                let mut sd = [0f32; OUT];
                for o in 0..OUT {
                    let s = (0..MC_SAMPLES).map(|s| (mean[s * n + i][o], logvar[s * n + i][o]));
                    let (m1, m2, alea) = s.fold((0.0, 0.0, 0.0), |(a, b, c), (m, lv)| {
                        (a + m, b + m * m, c + lv.exp())
                    });
                    let k = MC_SAMPLES as f32;
                    let epistemic = (m2 / k - (m1 / k).powi(2)).max(0.0);
                    mu[o] = m1 / k * SCALE;
                    sd[o] = (epistemic + alea / k).sqrt() * SCALE;
                }
                (mu, sd)
            })
            .collect())
    }
}

impl Predictor for Learned {
    fn predict(&self, world: &World, ids: &[usize]) -> Vec<Traj> {
        let feats: Vec<_> = ids.iter().map(|&i| features(world, i)).collect();
        let seed = (world.time / POLICY_DT).round() as u64;
        let out = self
            .predict_feats(&feats, seed)
            .expect("predictor shapes are fixed");
        ids.iter()
            .zip(out)
            .map(|(&i, (mu, sd))| {
                let cv = cv_own(world, i);
                let mean: Vec<f32> = cv.iter().zip(mu).map(|(c, m)| c + m).collect();
                to_world(
                    world.vehicles[i].dir,
                    &mean,
                    |k| (sd[2 * k] as f64, sd[2 * k + 1] as f64),
                    self.q,
                )
            })
            .collect()
    }
}

// ---------------------------------------------------------------- data

#[derive(Clone)]
pub struct Sample {
    pub feat: [f32; NF],
    /// True own-frame displacement at each step.
    pub truth: [f32; OUT],
    pub cv: [f32; OUT],
}

/// Drives one episode with a random (shielded) ego and records every nearby
/// vehicle's features and its real future. Windows that cross a respawn are dropped.
pub fn collect(sc: &Scenario, seed: u64) -> Vec<Sample> {
    let mut world = sc.build(seed);
    let mut rng = StdRng::seed_from_u64(seed ^ 0x9e37_79b9);
    let ticks = (sc.duration / POLICY_DT) as usize;
    let mut history: Vec<Vec<(u32, f64, f64)>> = Vec::with_capacity(ticks);
    let mut pending = Vec::new();
    for tick in 0..ticks {
        history.push(
            world
                .vehicles
                .iter()
                .map(|v| (v.generation, v.x, v.y))
                .collect(),
        );
        if tick % 2 == 0 {
            let ex = world.vehicles[EGO].x;
            for i in 1..world.vehicles.len() {
                if (world.vehicles[i].x - ex).abs() < 80.0 {
                    pending.push((
                        tick,
                        i,
                        features(&world, i),
                        cv_own(&world, i),
                        world.vehicles[i].dir,
                    ));
                }
            }
        }
        let proposed = match rng.random_range(0..20) {
            0..=1 => Action::LaneLeft,
            2..=3 => Action::LaneRight,
            4..=5 => Action::Faster,
            6..=7 => Action::Slower,
            _ => Action::Idle,
        };
        let s = agent::shield(&world, proposed);
        agent::apply(
            &mut world,
            &agent::Decision {
                action: s.action,
                aeb: s.aeb,
                overridden: s.overridden,
                plan: None,
            },
        );
        for _ in 0..POLICY_EVERY {
            world.step();
        }
        if world.crash.is_some() {
            break;
        }
    }
    pending
        .into_iter()
        .filter_map(|(tick, i, feat, cv, dir)| {
            let (g0, x0, y0) = history[tick][i];
            let mut truth = [0f32; OUT];
            for k in 0..K {
                let (g, x, y) = *history.get(tick + (k + 1) * TICKS_PER_STEP)?.get(i)?;
                if g != g0 {
                    return None;
                }
                truth[2 * k] = ((x - x0) * dir) as f32;
                truth[2 * k + 1] = ((y - y0) * dir) as f32;
            }
            Some(Sample { feat, truth, cv })
        })
        .collect()
}

pub fn scenario_seed(sc: &Scenario, episode: u64, base: u64) -> u64 {
    // FNV-1a of the name, so each scenario gets its own seed stream.
    let h = sc.name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x1000_0000_01b3)
    });
    h ^ (base + episode)
}

// ---------------------------------------------------------------- training & calibration

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Metrics {
    /// Average / final displacement error (m).
    pub ade: f64,
    pub fde: f64,
    /// Fraction of test trajectories fully inside the calibrated box.
    pub coverage: f64,
    /// Mean calibrated half-width at the final step, longitudinal and lateral (m).
    pub final_sx: f64,
    pub final_sy: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Calibration {
    pub alpha: f64,
    pub q_cv: f64,
    pub q_learned: f64,
    pub n_train: usize,
    pub n_calib: usize,
    pub n_test: usize,
    pub test_cv: Metrics,
    pub test_learned: Metrics,
}

impl Calibration {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("predictor.json");
        let text = std::fs::read_to_string(&p)
            .with_context(|| format!("reading {} (run `enigmaa train` first)", p.display()))?;
        Ok(serde_json::from_str(&text)?)
    }
}

/// Split-conformal quantile with the finite-sample correction.
pub fn conformal_q(mut scores: Vec<f64>, alpha: f64) -> f64 {
    assert!(!scores.is_empty(), "no calibration scores");
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let k = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    scores[k.clamp(1, n) - 1]
}

/// Largest normalised error over the whole trajectory (box nonconformity score).
fn score(err: impl Iterator<Item = f64>, sigma: impl Iterator<Item = f64>) -> f64 {
    err.zip(sigma)
        .map(|(e, s)| e.abs() / s.max(1e-3))
        .fold(0.0, f64::max)
}

fn metrics(errs: &[[f32; OUT]], sigmas: &[Vec<f64>], q: f64) -> Metrics {
    let n = errs.len() as f64;
    let mut m = Metrics::default();
    for (e, s) in errs.iter().zip(sigmas) {
        let d: Vec<f64> = (0..K)
            .map(|k| (e[2 * k] as f64).hypot(e[2 * k + 1] as f64))
            .collect();
        m.ade += d.iter().sum::<f64>() / K as f64 / n;
        m.fde += d[K - 1] / n;
        m.coverage += (score(e.iter().map(|&x| x as f64), s.iter().copied()) <= q) as u8 as f64 / n;
        m.final_sx += q * s[OUT - 2] / n;
        m.final_sy += q * s[OUT - 1] / n;
    }
    m
}

pub struct TrainConfig {
    pub episodes: u64,
    pub epochs: usize,
    pub seed: u64,
}

pub fn train(scenarios: &[Scenario], out_dir: &Path, cfg: &TrainConfig) -> Result<Calibration> {
    // Episodes split 7 / 1 / 2 into train / calibration / test, by episode so nothing leaks.
    let jobs: Vec<(usize, u64)> = (0..scenarios.len())
        .flat_map(|s| (0..cfg.episodes).map(move |e| (s, e)))
        .collect();
    eprintln!("collecting data from {} episodes ...", jobs.len());
    let chunks: Vec<(u64, Vec<Sample>)> = jobs
        .par_iter()
        .map(|&(s, e)| {
            (
                e % 10,
                collect(&scenarios[s], scenario_seed(&scenarios[s], e, cfg.seed)),
            )
        })
        .collect();
    let split = |pred: fn(u64) -> bool| -> Vec<Sample> {
        chunks
            .iter()
            .filter(|(b, _)| pred(*b))
            .flat_map(|(_, v)| v.iter().cloned())
            .collect()
    };
    let (train, calib, test) = (split(|b| b < 7), split(|b| b == 7), split(|b| b >= 8));
    eprintln!(
        "samples: {} train, {} calibration, {} test",
        train.len(),
        calib.len(),
        test.len()
    );

    let model = Learned::fresh()?;
    let n = train.len();
    let x = Tensor::from_vec(
        train.iter().flat_map(|s| s.feat).collect::<Vec<_>>(),
        (n, NF),
        &Device::Cpu,
    )?;
    let y_vec: Vec<f32> = train
        .iter()
        .flat_map(|s| s.truth.iter().zip(&s.cv).map(|(t, c)| (t - c) / SCALE))
        .collect();
    let y = Tensor::from_vec(y_vec, (n, OUT), &Device::Cpu)?;
    let mut opt = AdamW::new(
        model.varmap.all_vars(),
        ParamsAdamW {
            lr: 1e-3,
            weight_decay: 1e-4,
            ..Default::default()
        },
    )?;
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<u32> = (0..n as u32).collect();
    for epoch in 0..cfg.epochs {
        order.shuffle(&mut rng);
        let (mut total, mut batches) = (0.0, 0);
        for batch in order.chunks(512) {
            let idx = Tensor::from_slice(batch, batch.len(), &Device::Cpu)?;
            let (bx, by) = (x.index_select(&idx, 0)?, y.index_select(&idx, 0)?);
            let (mean, logvar) = model.forward(&bx, &mut rng)?;
            // Gaussian negative log-likelihood (heteroscedastic head).
            let nll = ((by - mean)?.sqr()? * logvar.neg()?.exp()?)?
                .add(&logvar)?
                .affine(0.5, 0.0)?
                .mean_all()?;
            opt.backward_step(&nll)?;
            total += nll.to_scalar::<f32>()? as f64;
            batches += 1;
        }
        eprintln!(
            "epoch {:>2}/{}  nll {:.4}",
            epoch + 1,
            cfg.epochs,
            total / batches as f64
        );
    }

    // Spreads for calibration and test sets.
    let cv_sig: Vec<f64> = (0..K)
        .flat_map(|k| [cv_sigma(k).0, cv_sigma(k).1])
        .collect();
    let learned_out = |set: &[Sample]| -> Result<Vec<([f32; OUT], [f32; OUT])>> {
        let feats: Vec<_> = set.iter().map(|s| s.feat).collect();
        let mut out = Vec::with_capacity(set.len());
        for (c, chunk) in feats.chunks(4096).enumerate() {
            out.extend(model.predict_feats(chunk, cfg.seed + c as u64)?);
        }
        Ok(out)
    };
    let errs = |set: &[Sample], pred: &[([f32; OUT], [f32; OUT])]| -> Vec<[f32; OUT]> {
        set.iter()
            .zip(pred)
            .map(|(s, (mu, _))| std::array::from_fn(|o| s.truth[o] - s.cv[o] - mu[o]))
            .collect()
    };
    let cv_errs = |set: &[Sample]| -> Vec<[f32; OUT]> {
        set.iter()
            .map(|s| std::array::from_fn(|o| s.truth[o] - s.cv[o]))
            .collect()
    };
    let sig = |pred: &[([f32; OUT], [f32; OUT])]| -> Vec<Vec<f64>> {
        pred.iter()
            .map(|(_, sd)| sd.iter().map(|&v| v as f64).collect())
            .collect()
    };

    let calib_pred = learned_out(&calib)?;
    let cv_s: Vec<Vec<f64>> = vec![cv_sig.clone(); calib.len()];
    let q_cv = conformal_q(
        cv_errs(&calib)
            .iter()
            .zip(&cv_s)
            .map(|(e, s)| score(e.iter().map(|&x| x as f64), s.iter().copied()))
            .collect(),
        ALPHA,
    );
    let l_s = sig(&calib_pred);
    let q_learned = conformal_q(
        errs(&calib, &calib_pred)
            .iter()
            .zip(&l_s)
            .map(|(e, s)| score(e.iter().map(|&x| x as f64), s.iter().copied()))
            .collect(),
        ALPHA,
    );

    let test_pred = learned_out(&test)?;
    let cal = Calibration {
        alpha: ALPHA,
        q_cv,
        q_learned,
        n_train: train.len(),
        n_calib: calib.len(),
        n_test: test.len(),
        test_cv: metrics(&cv_errs(&test), &vec![cv_sig; test.len()], q_cv),
        test_learned: metrics(&errs(&test, &test_pred), &sig(&test_pred), q_learned),
    };
    std::fs::create_dir_all(out_dir)?;
    model.varmap.save(out_dir.join("predictor.safetensors"))?;
    std::fs::write(
        out_dir.join("predictor.json"),
        serde_json::to_string_pretty(&cal)?,
    )?;
    Ok(cal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conformal_quantile_has_finite_sample_correction() {
        let scores: Vec<f64> = (1..=9).map(f64::from).collect();
        // n = 9, alpha = 0.1: rank ceil(10 * 0.9) = 9 -> the largest score.
        assert_eq!(conformal_q(scores.clone(), 0.1), 9.0);
        assert_eq!(conformal_q(scores, 0.5), 5.0);
    }

    #[test]
    fn collected_futures_match_the_simulator() {
        let sc = Scenario::load(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/scenarios/overtake.toml"
        )))
        .unwrap();
        let samples = collect(&sc, 7);
        assert!(samples.len() > 100);
        // Traffic never reverses and can't beat its acceleration limit.
        let t = K as f64 * PRED_DT;
        for s in &samples {
            let v = s.feat[0] as f64 * 30.0;
            let x_final = s.truth[OUT - 2] as f64;
            assert!(
                x_final > -0.5 && x_final <= v * t + 0.5 * crate::sim::A_MAX * t * t + 0.5,
                "v {v}, x {x_final}"
            );
        }
    }
}
