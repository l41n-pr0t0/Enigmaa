//! Scenario files (`scenarios/*.toml`): road layout, ego start, traffic per lane,
//! and an optional lead car that brakes at a set time.

use crate::sim::{EGO, Idm, LaneTraffic, Road, VEH_L, Vehicle, World};
use anyhow::{Context, Result, bail, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    pub description: String,
    pub lanes: usize,
    #[serde(default)]
    pub oncoming_lanes: usize,
    /// Episode length in seconds; surviving it counts as success.
    pub duration: f64,
    pub ego_lane: usize,
    pub ego_speed: f64,
    /// Speed the ego wants to drive at.
    pub ego_cruise: f64,
    /// One entry per lane, index 0 first.
    pub traffic: Vec<LaneTraffic>,
    pub lead: Option<Lead>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lead {
    /// Bumper gap to the ego at the start (m).
    pub gap: f64,
    pub speed: f64,
    pub brake_at: Option<f64>,
    #[serde(default = "default_decel")]
    pub brake_decel: f64,
}

fn default_decel() -> f64 {
    6.0
}

impl Scenario {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let s: Scenario =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        s.validate()
            .with_context(|| format!("invalid scenario {}", path.display()))?;
        Ok(s)
    }

    /// Loads a single `.toml` file, or every `.toml` in a directory (sorted by name).
    pub fn load_all(path: &Path) -> Result<Vec<Self>> {
        if path.is_file() {
            return Ok(vec![Self::load(path)?]);
        }
        let mut files: Vec<_> = std::fs::read_dir(path)
            .with_context(|| format!("reading {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "toml"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .toml scenarios in {}", path.display());
        }
        files.iter().map(|p| Self::load(p)).collect()
    }

    fn validate(&self) -> Result<()> {
        ensure!((1..=6).contains(&self.lanes), "lanes must be 1..=6");
        ensure!(
            self.oncoming_lanes < self.lanes,
            "need at least one ego-direction lane"
        );
        ensure!(
            self.traffic.len() == self.lanes,
            "need one [[traffic]] entry per lane"
        );
        ensure!(
            (self.oncoming_lanes..self.lanes).contains(&self.ego_lane),
            "ego_lane must be an ego-direction lane"
        );
        ensure!(
            self.duration > 0.0 && self.duration <= 600.0,
            "duration must be in (0, 600] s"
        );
        ensure!(
            (0.0..=45.0).contains(&self.ego_speed) && (0.0..=45.0).contains(&self.ego_cruise),
            "speeds in 0..=45 m/s"
        );
        for t in &self.traffic {
            ensure!(
                t.speed[0] <= t.speed[1] && t.speed[0] >= 0.0,
                "traffic speed range must be [lo, hi], lo >= 0"
            );
            ensure!(
                t.gap[0] <= t.gap[1] && t.gap[0] >= 5.0,
                "traffic gap range must be [lo, hi], lo >= 5"
            );
        }
        if let Some(l) = self.lead {
            ensure!(
                l.gap >= 5.0 && l.speed >= 0.0 && l.brake_decel > 0.0,
                "bad [lead] values"
            );
        }
        Ok(())
    }

    /// Builds a fresh world. Same scenario + seed always gives the same episode.
    pub fn build(&self, seed: u64) -> World {
        let mut rng = StdRng::seed_from_u64(seed);
        let road = Road {
            lanes: self.lanes,
            oncoming: self.oncoming_lanes,
        };
        let mut ego = Vehicle::new(
            &road,
            self.ego_lane,
            0.0,
            self.ego_speed,
            Idm::with_speed(self.ego_cruise),
        );
        ego.target_speed = self.ego_cruise;
        let mut vehicles = vec![ego];

        let mut brake_event = None;
        let mut keep_out = (-20.0, 20.0);
        if let Some(l) = self.lead {
            let x = l.gap + VEH_L;
            vehicles.push(Vehicle::new(
                &road,
                self.ego_lane,
                x,
                l.speed,
                Idm::with_speed(l.speed),
            ));
            keep_out.1 = x + 20.0;
            brake_event = l.brake_at.map(|t| (vehicles.len() - 1, t, l.brake_decel));
        }

        for (lane, t) in self.traffic.iter().enumerate() {
            let oncoming = road.dir(lane) < 0.0;
            let (start, end) = if oncoming {
                (-50.0, 700.0)
            } else {
                (-120.0, 350.0)
            };
            let mut x = start + rng.random_range(0.0..=t.gap[1]);
            while x < end {
                let blocked = lane == self.ego_lane && x > keep_out.0 && x < keep_out.1;
                if !blocked {
                    let v0 = rng.random_range(t.speed[0]..=t.speed[1]);
                    vehicles.push(Vehicle::new(&road, lane, x, v0, Idm::with_speed(v0)));
                }
                x += VEH_L + rng.random_range(t.gap[0]..=t.gap[1]);
            }
        }
        debug_assert_eq!(EGO, 0);
        World {
            road,
            vehicles,
            time: 0.0,
            crash: None,
            traffic: self.traffic.clone(),
            rng,
            brake_event,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_scenarios_load() {
        let all = Scenario::load_all(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/scenarios")))
            .unwrap();
        assert!(all.len() >= 5);
        for s in &all {
            let w = s.build(1);
            assert!(
                w.vehicles.len() > 5,
                "{} spawned too little traffic",
                s.name
            );
        }
    }

    #[test]
    fn rejects_bad_config() {
        let bad = r#"
            name = "x"
            description = "x"
            lanes = 2
            duration = 10
            ego_lane = 5
            ego_speed = 20
            ego_cruise = 25
            traffic = [{ speed = [20, 25], gap = [20, 40] }, { speed = [20, 25], gap = [20, 40] }]
        "#;
        let s: Scenario = toml::from_str(bad).unwrap();
        assert!(s.validate().is_err());
    }
}
