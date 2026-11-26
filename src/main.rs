mod agent;
mod predict;
mod render;
mod scenario;
mod sim;

use agent::{Agent, EpisodeResult, Policy, Weights, run_episode};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use predict::{Calibration, ConstVel, Learned, Predictor, TrainConfig, scenario_seed};
use rayon::prelude::*;
use scenario::Scenario;
use std::path::{Path, PathBuf};

/// Benchmark episodes use seeds from 0; training uses `TRAIN_SEED` and up, so they never overlap.
const TRAIN_SEED: u64 = 1_000_000;

#[derive(Parser)]
#[command(
    name = "enigmaa",
    version,
    about = "Highway driving agent: traffic simulator, learned predictor, MPC planner, safety shield"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Collect driving data, train the predictor, calibrate it and report prediction error.
    Train {
        #[arg(long, default_value = "scenarios")]
        scenarios: PathBuf,
        #[arg(long, default_value = "models")]
        out: PathBuf,
        /// Episodes per scenario.
        #[arg(long, default_value_t = 40)]
        episodes: u64,
        #[arg(long, default_value_t = 15)]
        epochs: usize,
    },
    /// Run every policy on every scenario with fixed seeds. Never trains.
    Bench {
        #[arg(long, default_value = "scenarios")]
        scenarios: PathBuf,
        #[arg(long, default_value = "models")]
        model: PathBuf,
        #[arg(long, default_value_t = 30)]
        episodes: u64,
        #[arg(
            long,
            value_enum,
            value_delimiter = ',',
            default_value = "idle,shield,mpc-cv,mpc-learned"
        )]
        policies: Vec<Policy>,
        /// Run the MPC policies without the safety shield.
        #[arg(long)]
        no_shield: bool,
    },
    /// Record one episode as an animated GIF.
    Record {
        #[arg(long)]
        scenario: PathBuf,
        #[arg(long, value_enum, default_value = "mpc-learned")]
        policy: Policy,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "models")]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        no_shield: bool,
    },
}

struct Predictors {
    cv: Option<ConstVel>,
    learned: Option<Learned>,
}

impl Predictors {
    fn load(dir: &Path, policies: &[Policy]) -> Result<Self> {
        let cv = match policies.contains(&Policy::MpcCv) {
            true => Some(ConstVel {
                q: Calibration::load(dir)?.q_cv,
            }),
            false => None,
        };
        let learned = match policies.contains(&Policy::MpcLearned) {
            true => Some(Learned::load(dir)?),
            false => None,
        };
        Ok(Self { cv, learned })
    }

    fn agent(&self, policy: Policy, use_shield: bool) -> Agent<'_> {
        let predictor: Option<&dyn Predictor> = match policy {
            Policy::MpcCv => self.cv.as_ref().map(|p| p as &dyn Predictor),
            Policy::MpcLearned => self.learned.as_ref().map(|p| p as &dyn Predictor),
            _ => None,
        };
        // Idle and shield-only policies are their own baselines; the flag only affects MPC.
        let use_shield = use_shield || matches!(policy, Policy::Shield);
        Agent {
            policy,
            use_shield,
            predictor,
            weights: Weights::default(),
        }
    }
}

fn policy_name(p: Policy) -> &'static str {
    match p {
        Policy::Idle => "idle",
        Policy::Shield => "shield",
        Policy::MpcCv => "mpc-cv",
        Policy::MpcLearned => "mpc-learned",
    }
}

fn bench(
    scenarios: &[Scenario],
    preds: &Predictors,
    policies: &[Policy],
    episodes: u64,
    use_shield: bool,
) {
    let jobs: Vec<(usize, usize, u64)> = (0..scenarios.len())
        .flat_map(|s| (0..policies.len()).flat_map(move |p| (0..episodes).map(move |e| (s, p, e))))
        .collect();
    eprintln!("running {} episodes ...", jobs.len());
    let results: Vec<EpisodeResult> = jobs
        .par_iter()
        .map(|&(s, p, e)| {
            let sc = &scenarios[s];
            run_episode(
                sc,
                scenario_seed(sc, e, 0),
                &preds.agent(policies[p], use_shield),
                |_, _| {},
            )
        })
        .collect();
    let cell = |s: usize, p: usize| -> &[EpisodeResult] {
        let start = (s * policies.len() + p) * episodes as usize;
        &results[start..start + episodes as usize]
    };
    let summary = |rs: &[EpisodeResult]| {
        let crashes = rs.iter().filter(|r| r.crash.is_some()).count();
        let (dist, time) = rs
            .iter()
            .fold((0.0, 0.0), |a, r| (a.0 + r.distance, a.1 + r.time));
        (crashes, rs.len(), 3.6 * dist / time.max(1e-9))
    };

    println!(
        "Crashes out of {episodes} seeded episodes, and mean ego speed. Lower crashes are better.\n"
    );
    print!("| Scenario |");
    policies
        .iter()
        .for_each(|&p| print!(" {} |", policy_name(p)));
    print!("\n| :--- |");
    policies.iter().for_each(|_| print!(" ---: |"));
    println!();
    for (s, sc) in scenarios.iter().enumerate() {
        print!("| {} |", sc.name);
        for p in 0..policies.len() {
            let (c, n, kmh) = summary(cell(s, p));
            print!(" {c}/{n} · {kmh:.0} km/h |");
        }
        println!();
    }
    print!("| **all** |");
    for p in 0..policies.len() {
        let all: Vec<EpisodeResult> = (0..scenarios.len())
            .flat_map(|s| cell(s, p).iter().copied())
            .collect();
        let (c, n, kmh) = summary(&all);
        print!(" **{c}/{n}** · {kmh:.0} km/h |");
    }
    println!("\n");
    for (p, &policy) in policies.iter().enumerate() {
        let all: Vec<&EpisodeResult> = (0..scenarios.len())
            .flat_map(|s| cell(s, p).iter())
            .collect();
        let decisions: usize = all.iter().map(|r| r.decisions).sum();
        let overrides: usize = all.iter().map(|r| r.overrides).sum();
        let secs: f64 = all.iter().map(|r| r.decide_secs).sum();
        println!(
            "- `{}`: shield changed {:.1} % of decisions, {:.2} ms per decision",
            policy_name(policy),
            100.0 * overrides as f64 / decisions.max(1) as f64,
            1e3 * secs / decisions.max(1) as f64
        );
    }
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Train {
            scenarios,
            out,
            episodes,
            epochs,
        } => {
            let scenarios = Scenario::load_all(&scenarios)?;
            let cal = predict::train(
                &scenarios,
                &out,
                &TrainConfig {
                    episodes,
                    epochs,
                    seed: TRAIN_SEED,
                },
            )?;
            println!(
                "Held-out test set: {} trajectories, 4 s horizon, {:.0} % conformal box.\n",
                cal.n_test,
                100.0 * (1.0 - cal.alpha)
            );
            println!(
                "| Predictor | ADE (m) | FDE (m) | Box coverage | Final box half-width (long × lat, m) |"
            );
            println!("| :--- | ---: | ---: | ---: | ---: |");
            for (name, m) in [
                ("constant velocity", cal.test_cv),
                ("learned (MLP, MC dropout)", cal.test_learned),
            ] {
                println!(
                    "| {name} | {:.2} | {:.2} | {:.1} % | {:.2} × {:.2} |",
                    m.ade,
                    m.fde,
                    100.0 * m.coverage,
                    m.final_sx,
                    m.final_sy
                );
            }
            eprintln!("saved {}", out.display());
        }
        Cmd::Bench {
            scenarios,
            model,
            episodes,
            policies,
            no_shield,
        } => {
            let scenarios = Scenario::load_all(&scenarios)?;
            let preds = Predictors::load(&model, &policies)?;
            bench(&scenarios, &preds, &policies, episodes, !no_shield);
        }
        Cmd::Record {
            scenario,
            policy,
            seed,
            model,
            out,
            no_shield,
        } => {
            let sc = Scenario::load(&scenario)?;
            eprintln!("{}: {}", sc.name, sc.description);
            let preds = Predictors::load(&model, &[policy])?;
            let mut rec = render::Recorder::create(&out, sc.lanes)
                .with_context(|| format!("creating {}", out.display()))?;
            let mut err = Ok(());
            let r = run_episode(
                &sc,
                scenario_seed(&sc, seed, 0),
                &preds.agent(policy, !no_shield),
                |w, d| {
                    if err.is_ok() {
                        err = rec.frame(w, d);
                    }
                },
            );
            err?;
            let outcome = match r.crash {
                Some(c) => format!("{c:?} after {:.1} s", r.time),
                None => format!("no crash in {:.0} s", r.time),
            };
            println!(
                "{}: {outcome}, {:.0} m at {:.0} km/h mean -> {}",
                sc.name,
                r.distance,
                3.6 * r.distance / r.time,
                out.display()
            );
        }
    }
    Ok(())
}
