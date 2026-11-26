//! The driving agent: five meta-actions, an MPC planner that rolls the ego's own
//! (known) dynamics forward against predicted traffic, and a rule-based safety
//! shield built on time-to-collision and required braking.

use crate::predict::{K, PRED_DT, PredPoint, Predictor, Traj};
use crate::scenario::Scenario;
use crate::sim::{
    B_MAX, Crash, EGO, Idm, POLICY_EVERY, Road, SIM_DT, VEH_L, VEH_W, Vehicle, World,
};
use std::time::Instant;

pub const MAX_SPEED: f64 = 35.0;
const SPEED_STEP: f64 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    LaneLeft,
    Idle,
    LaneRight,
    Faster,
    Slower,
}

impl Action {
    pub fn is_lane_change(self) -> bool {
        matches!(self, Action::LaneLeft | Action::LaneRight)
    }

    /// Updates the vehicle's command. Returns false if the action would leave the road.
    pub fn apply(self, v: &mut Vehicle, road: &Road) -> bool {
        let snapped = (v.target_speed / SPEED_STEP).round() * SPEED_STEP;
        match self {
            Action::LaneLeft if v.target_lane == 0 => return false,
            Action::LaneLeft => v.target_lane -= 1,
            Action::LaneRight if v.target_lane + 1 >= road.lanes => return false,
            Action::LaneRight => v.target_lane += 1,
            Action::Faster => v.target_speed = (snapped + SPEED_STEP).min(MAX_SPEED),
            Action::Slower => v.target_speed = (snapped - SPEED_STEP).max(0.0),
            Action::Idle => {}
        }
        true
    }
}

// ---------------------------------------------------------------- shield

/// Another vehicle relative to the ego, in the ego's driving direction.
#[derive(Clone, Copy, Debug)]
struct Other {
    /// Bumper-to-bumper gap (m).
    gap: f64,
    /// Its speed along +x (negative for oncoming traffic).
    vx: f64,
}

/// Nearest vehicle ahead of the ego whose centre is in `lane`'s band (either direction).
fn ahead(world: &World, lane: usize) -> Option<Other> {
    let e = &world.vehicles[EGO];
    world.vehicles[1..]
        .iter()
        .filter(|o| world.road.in_band(o.y, lane) && o.x > e.x)
        .min_by(|a, b| a.x.total_cmp(&b.x))
        .map(|o| Other {
            gap: o.x - e.x - VEH_L,
            vx: o.vx(),
        })
}

/// Nearest same-direction vehicle behind the ego in `lane`.
fn behind(world: &World, lane: usize) -> Option<Other> {
    let e = &world.vehicles[EGO];
    world.vehicles[1..]
        .iter()
        .filter(|o| o.dir > 0.0 && world.road.in_band(o.y, lane) && o.x <= e.x)
        .max_by(|a, b| a.x.total_cmp(&b.x))
        .map(|o| Other {
            gap: e.x - o.x - VEH_L,
            vx: o.vx(),
        })
}

fn ttc(gap: f64, closing: f64) -> f64 {
    if closing > 0.0 {
        gap.max(0.0) / closing
    } else {
        f64::INFINITY
    }
}

/// Reaction time: one decision period plus a physics step.
const RHO: f64 = 0.3;
/// Braking the rear car is sure to manage, and the most the front car might use.
const B_REAR: f64 = 6.0;
const B_FRONT: f64 = B_MAX;

/// RSS minimum safe gap (Shalev-Shwartz et al. 2017) between a rear car at `v_rear`
/// and a front car moving at `v_front` along the same axis (negative = oncoming).
/// Holds even if the front car brakes as hard as possible at any moment.
fn rss_gap(v_rear: f64, v_front: f64) -> f64 {
    let rear = v_rear * RHO + v_rear.powi(2) / (2.0 * B_REAR);
    let front = if v_front >= 0.0 {
        -v_front.powi(2) / (2.0 * B_FRONT)
    } else {
        // Head-on: both cars need their full stopping distance.
        -v_front * RHO + v_front.powi(2) / (2.0 * B_FRONT)
    };
    (rear + front).max(0.0) + 2.0
}

/// Can the ego move into `lane` now without cutting anyone off?
pub fn lane_is_safe(world: &World, lane: usize) -> bool {
    let e = &world.vehicles[EGO];
    let v = e.vx();
    let oncoming = world.road.dir(lane) < 0.0;
    if let Some(o) = ahead(world, lane) {
        // Passing in the oncoming lane takes several seconds, so demand far more time there.
        let min_ttc = if oncoming { 9.0 } else { 3.0 };
        if o.gap < rss_gap(v, o.vx) || ttc(o.gap, v - o.vx) < min_ttc {
            return false;
        }
    }
    if !oncoming && let Some(o) = behind(world, lane) {
        // MOBIL-style courtesy: the new follower (modelled as a generic IDM driver)
        // must not need to brake harder than 3 m/s^2 (MOBIL's own limit is 4).
        let follower_accel = Idm::with_speed(o.vx.max(1.0)).accel(o.vx, Some((o.gap, v)));
        if o.gap < 2.0 + 0.5 * o.vx || follower_accel < -3.0 || ttc(o.gap, o.vx - v) < 3.0 {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
pub struct Shielded {
    pub action: Action,
    pub aeb: bool,
    pub overridden: bool,
}

pub fn shield(world: &World, proposed: Action) -> Shielded {
    let road = &world.road;
    let e = &world.vehicles[EGO];
    let v = e.vx();
    let mut action = proposed;
    let mut probe = e.clone();
    if action.is_lane_change()
        && (!action.apply(&mut probe, road) || !lane_is_safe(world, probe.target_lane))
    {
        action = Action::Idle;
        probe = e.clone();
    }

    // Smallest RSS margin and TTC over every lane the ego body is in or heading to.
    let cur = road.lane_of(e.y);
    let mut lanes = vec![cur, e.target_lane, probe.target_lane];
    lanes.sort_unstable();
    lanes.dedup();
    let (mut margin, mut min_ttc) = (f64::INFINITY, f64::INFINITY);
    for &l in &lanes {
        if let Some(o) = ahead(world, l) {
            margin = margin.min(o.gap - rss_gap(v, o.vx));
            min_ttc = min_ttc.min(ttc(o.gap, v - o.vx));
        }
    }

    // Head-on threat while in the oncoming lane: get back as soon as there is room.
    let in_oncoming = road.dir(cur) < 0.0 || road.dir(probe.target_lane) < 0.0;
    if in_oncoming
        && let Some(o) = ahead(world, probe.target_lane.min(cur))
        && ttc(o.gap, v - o.vx) < 6.0
        && probe.target_lane < road.lanes - 1
    {
        let home = probe.target_lane + 1;
        let room = behind(world, home).is_none_or(|b| b.gap > 1.0)
            && ahead(world, home).is_none_or(|a| a.gap > 1.0);
        if room {
            action = Action::LaneRight;
        }
    }

    let mut aeb = false;
    if margin < -0.5 * v || min_ttc < 2.0 {
        // Far inside the RSS distance, or contact is close: full braking.
        aeb = true;
        if action == Action::Faster {
            action = Action::Idle;
        }
    } else if (margin < 0.3 * v || min_ttc < 3.5) && matches!(action, Action::Idle | Action::Faster)
    {
        // RSS proper response: brake (about 4 m/s^2 through the speed controller) until safe again.
        action = Action::Slower;
    } else if margin < 1.0 * v && action == Action::Faster {
        action = Action::Idle;
    }
    Shielded {
        action,
        aeb,
        overridden: action != proposed || aeb,
    }
}

// ---------------------------------------------------------------- planner

/// Cost weights. Every term is dimensionless or in metres, so they can be tuned against each other.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub progress: f64,
    pub speed: f64,
    pub collision: f64,
    pub headway: f64,
    pub lane_change: f64,
    pub oncoming: f64,
    /// Per metre of predicted spread on vehicles near the ego's path.
    pub uncertainty: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            progress: 4.0,
            speed: 2.0,
            collision: 100.0,
            headway: 3.0,
            lane_change: 0.3,
            oncoming: 0.3,
            uncertainty: 0.2,
        }
    }
}

pub struct Plan {
    pub action: Action,
    /// Ego centre every `PRED_DT / 2` for the chosen action.
    pub ego_path: Vec<(f64, f64)>,
    /// Predictions for nearby traffic, displacements relative to the current position.
    pub predictions: Vec<(usize, Traj)>,
}

fn interp(traj: &Traj, t: f64) -> PredPoint {
    let k = t / PRED_DT;
    let i = k.floor() as usize;
    if i >= K {
        return traj[K - 1];
    }
    let a = if i == 0 {
        PredPoint::default()
    } else {
        traj[i - 1]
    };
    let b = traj[i];
    let f = k - i as f64;
    let l = |p: f64, q: f64| p + (q - p) * f;
    PredPoint {
        dx: l(a.dx, b.dx),
        dy: l(a.dy, b.dy),
        sx: l(a.sx, b.sx),
        sy: l(a.sy, b.sy),
    }
}

pub fn plan(world: &World, predictor: &dyn Predictor, w: &Weights) -> Plan {
    let road = &world.road;
    let e = &world.vehicles[EGO];
    let cruise = e.idm.v0.max(1.0);
    let ids: Vec<usize> = (1..world.vehicles.len())
        .filter(|&j| (world.vehicles[j].x - e.x).abs() < 120.0)
        .collect();
    let predictions = predictor.predict(world, &ids);
    let steps = (K as f64 * PRED_DT / SIM_DT).round() as usize;
    let horizon = steps as f64 * SIM_DT;

    // Candidate maneuvers: (target lane, target speed). The first meta-action of the
    // best maneuver is executed; later decisions continue it.
    let current = (e.target_speed / SPEED_STEP).round() * SPEED_STEP;
    let lanes = [
        e.target_lane.checked_sub(1),
        Some(e.target_lane),
        Some(e.target_lane + 1).filter(|&l| l < road.lanes),
    ];
    let (mut best_cost, mut best_action, mut best_path) = (f64::INFINITY, Action::Idle, Vec::new());
    for (lane, speed) in lanes.into_iter().flatten().flat_map(|l| {
        (0..=(MAX_SPEED / SPEED_STEP) as usize).map(move |i| (l, i as f64 * SPEED_STEP))
    }) {
        let action = match (lane.cmp(&e.target_lane), speed.total_cmp(&current)) {
            (std::cmp::Ordering::Less, _) => Action::LaneLeft,
            (std::cmp::Ordering::Greater, _) => Action::LaneRight,
            (_, std::cmp::Ordering::Greater) => Action::Faster,
            (_, std::cmp::Ordering::Less) => Action::Slower,
            _ => Action::Idle,
        };
        let mut ego = e.clone();
        ego.brake = None;
        (ego.target_lane, ego.target_speed) = (lane, speed);
        let mut cost = 0.0;
        let mut path = Vec::with_capacity(steps / 2);
        let mut hit = vec![false; ids.len()];
        let (mut spread, mut spread_n) = (0.0, 0usize);
        for s in 1..=steps {
            ego.integrate(ego.cruise_accel(), road, SIM_DT);
            let t = s as f64 * SIM_DT;
            if s % 2 == 0 {
                path.push((ego.x, ego.y));
            }
            if !road.on_road(ego.y) {
                cost += w.collision;
                break;
            }
            if road.dir(road.lane_of(ego.y)) < 0.0 {
                cost += w.oncoming * SIM_DT;
            }
            for (n, (&j, traj)) in ids.iter().zip(&predictions).enumerate() {
                if hit[n] {
                    continue;
                }
                let p = interp(traj, t);
                let o = &world.vehicles[j];
                let (dx, dy) = ((o.x + p.dx - ego.x).abs(), (o.y + p.dy - ego.y).abs());
                // Footprint inflated by the calibrated prediction spread (metres).
                if dx < VEH_L + 1.0 + p.sx && dy < VEH_W + 0.2 + p.sy.min(1.5) {
                    // Earlier predicted contact is worse: weight falls from 1.0 to 0.5 over the horizon.
                    cost += w.collision * (1.0 - 0.5 * t / horizon);
                    hit[n] = true;
                    continue;
                }
                if dy < VEH_W + 0.5 && o.x + p.dx > ego.x {
                    let gap = dx - VEH_L;
                    let want = 2.0 + 1.0 * ego.speed;
                    if gap < want {
                        cost += w.headway * (1.0 - gap / want) * SIM_DT;
                    }
                    if dx < 40.0 {
                        spread += p.sx + p.sy;
                        spread_n += 1;
                    }
                }
            }
        }
        cost -= w.progress * (ego.x - e.x) / (horizon * cruise);
        cost += w.speed * (ego.target_speed - cruise).abs() / cruise;
        if lane != e.target_lane {
            cost += w.lane_change;
        }
        cost += w.uncertainty * spread / spread_n.max(1) as f64;
        if cost < best_cost {
            (best_cost, best_action, best_path) = (cost, action, path);
        }
    }
    Plan {
        action: best_action,
        ego_path: best_path,
        predictions: ids.into_iter().zip(predictions).collect(),
    }
}

// ---------------------------------------------------------------- policies & episodes

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Policy {
    /// Keep lane and speed, no shield.
    Idle,
    /// Keep lane, cruise, shield only.
    Shield,
    /// MPC with the constant-velocity predictor.
    MpcCv,
    /// MPC with the learned predictor (MC dropout + conformal margin).
    MpcLearned,
}

pub struct Agent<'a> {
    pub policy: Policy,
    pub use_shield: bool,
    pub predictor: Option<&'a dyn Predictor>,
    pub weights: Weights,
}

pub struct Decision {
    pub action: Action,
    pub aeb: bool,
    pub overridden: bool,
    pub plan: Option<Plan>,
}

impl Agent<'_> {
    pub fn decide(&self, world: &World) -> Decision {
        let e = &world.vehicles[EGO];
        let (proposed, plan) = match (self.policy, self.predictor) {
            (Policy::Idle, _) => (Action::Idle, None),
            (Policy::Shield, _) => (
                if e.target_speed < e.idm.v0 {
                    Action::Faster
                } else {
                    Action::Idle
                },
                None,
            ),
            (_, Some(p)) => {
                let plan = plan(world, p, &self.weights);
                (plan.action, Some(plan))
            }
            (_, None) => panic!("MPC policy needs a predictor"),
        };
        if self.policy == Policy::Idle || !self.use_shield {
            return Decision {
                action: proposed,
                aeb: false,
                overridden: false,
                plan,
            };
        }
        let s = shield(world, proposed);
        Decision {
            action: s.action,
            aeb: s.aeb,
            overridden: s.overridden,
            plan,
        }
    }
}

pub fn apply(world: &mut World, d: &Decision) {
    let road = world.road;
    let e = &mut world.vehicles[EGO];
    d.action.apply(e, &road);
    e.brake = d.aeb.then_some(B_MAX);
    if d.aeb {
        e.target_speed = e
            .target_speed
            .min(((e.speed / SPEED_STEP).floor() - 1.0).max(0.0) * SPEED_STEP);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodeResult {
    pub crash: Option<Crash>,
    pub time: f64,
    pub distance: f64,
    pub overrides: usize,
    pub decisions: usize,
    pub decide_secs: f64,
}

/// Runs one episode. `observe` sees the world with each decision every policy tick,
/// and once more with `None` after the episode ends.
pub fn run_episode(
    sc: &Scenario,
    seed: u64,
    agent: &Agent,
    mut observe: impl FnMut(&World, Option<&Decision>),
) -> EpisodeResult {
    let mut world = sc.build(seed);
    let steps = (sc.duration / SIM_DT).round() as usize;
    let mut r = EpisodeResult::default();
    for s in 0..steps {
        if s % POLICY_EVERY == 0 {
            let t0 = Instant::now();
            let d = agent.decide(&world);
            r.decide_secs += t0.elapsed().as_secs_f64();
            r.decisions += 1;
            r.overrides += d.overridden as usize;
            observe(&world, Some(&d));
            apply(&mut world, &d);
        }
        world.step();
        if world.crash.is_some() {
            break;
        }
    }
    observe(&world, None);
    r.crash = world.crash;
    r.time = world.time;
    r.distance = world.vehicles[EGO].x;
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Road;

    fn world_with(others: &[(usize, f64, f64)]) -> World {
        let sc: Scenario = toml::from_str(
            r#"name="t"
            description="t"
            lanes=2
            duration=10
            ego_lane=1
            ego_speed=25
            ego_cruise=25
            traffic=[{speed=[20,20],gap=[5000,5000]},{speed=[20,20],gap=[5000,5000]}]"#,
        )
        .unwrap();
        let mut w = sc.build(0);
        w.vehicles.truncate(1);
        let road = Road {
            lanes: 2,
            oncoming: 0,
        };
        for &(lane, x, v) in others {
            w.vehicles
                .push(Vehicle::new(&road, lane, x, v, Idm::with_speed(v)));
        }
        w
    }

    #[test]
    fn shield_blocks_lane_change_into_a_car_alongside() {
        let w = world_with(&[(0, 2.0, 25.0)]);
        let s = shield(&w, Action::LaneLeft);
        assert_eq!(s.action, Action::Idle);
        assert!(s.overridden);
    }

    #[test]
    fn shield_brakes_for_a_stopped_car() {
        let w = world_with(&[(1, 30.0, 0.0)]);
        assert!(shield(&w, Action::Idle).aeb);
    }

    #[test]
    fn shield_allows_free_lane_change() {
        let w = world_with(&[(1, 200.0, 25.0)]);
        let s = shield(&w, Action::LaneLeft);
        assert_eq!(s.action, Action::LaneLeft);
        assert!(!s.aeb);
    }
}
