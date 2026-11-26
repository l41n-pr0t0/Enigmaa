//! Traffic simulator: straight multi-lane road, IDM car-following and MOBIL
//! lane changes for traffic, kinematic bicycle model for every vehicle.
//! All quantities are SI units (metres, seconds, m/s). One clock: `SIM_DT`.

use rand::{Rng, rngs::StdRng};
use std::f64::consts::PI;

pub const LANE_W: f64 = 4.0;
pub const VEH_L: f64 = 5.0;
pub const VEH_W: f64 = 2.0;
pub const SIM_DT: f64 = 0.1;
/// The agent decides every `POLICY_EVERY` physics steps (5 Hz).
pub const POLICY_EVERY: usize = 2;
pub const POLICY_DT: f64 = SIM_DT * POLICY_EVERY as f64;
pub const A_MAX: f64 = 3.0;
/// Full emergency braking, about 0.7 g.
pub const B_MAX: f64 = 7.0;
/// Largest deceleration MOBIL may impose on the new follower.
pub const B_SAFE: f64 = 4.0;
pub const EGO: usize = 0;

#[derive(Clone, Copy, Debug)]
pub struct Idm {
    pub v0: f64,
    pub headway: f64,
    pub a: f64,
    pub b: f64,
    pub s0: f64,
}

impl Idm {
    pub fn with_speed(v0: f64) -> Self {
        Self {
            v0,
            headway: 1.5,
            a: 1.5,
            b: 2.0,
            s0: 2.0,
        }
    }

    /// `lead` = (bumper gap, leader speed along our direction).
    pub fn accel(&self, v: f64, lead: Option<(f64, f64)>) -> f64 {
        let free = 1.0 - (v / self.v0.max(0.1)).powi(4);
        let interaction = lead.map_or(0.0, |(gap, vl)| {
            let s_star = self.s0
                + (v * self.headway + v * (v - vl) / (2.0 * (self.a * self.b).sqrt())).max(0.0);
            (s_star / gap.max(0.1)).powi(2)
        });
        (self.a * (free - interaction)).clamp(-B_MAX, self.a)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Road {
    pub lanes: usize,
    /// Lanes `0..oncoming` carry traffic in the -x direction.
    pub oncoming: usize,
}

impl Road {
    pub fn center(&self, lane: usize) -> f64 {
        lane as f64 * LANE_W
    }
    pub fn lane_of(&self, y: f64) -> usize {
        ((y / LANE_W).round().max(0.0) as usize).min(self.lanes - 1)
    }
    pub fn dir(&self, lane: usize) -> f64 {
        if lane < self.oncoming { -1.0 } else { 1.0 }
    }
    pub fn on_road(&self, y: f64) -> bool {
        y >= -LANE_W / 2.0 && y <= self.center(self.lanes - 1) + LANE_W / 2.0
    }
    /// Is `y` inside the band of `lane` (wide enough to catch half-changed vehicles)?
    pub fn in_band(&self, y: f64, lane: usize) -> bool {
        (y - self.center(lane)).abs() < 0.75 * LANE_W
    }
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub x: f64,
    pub y: f64,
    pub heading: f64,
    pub speed: f64,
    pub dir: f64,
    pub target_lane: usize,
    pub target_speed: f64,
    pub idm: Idm,
    /// Bumped whenever the vehicle is teleported (respawned), so trajectories never span a jump.
    pub generation: u32,
    /// Last applied acceleration (observable to other agents).
    pub accel: f64,
    /// Forced deceleration (scripted brake event or ego AEB).
    pub brake: Option<f64>,
    mobil_timer: f64,
}

impl Vehicle {
    pub fn new(road: &Road, lane: usize, x: f64, speed: f64, idm: Idm) -> Self {
        let dir = road.dir(lane);
        Self {
            x,
            y: road.center(lane),
            heading: if dir > 0.0 { 0.0 } else { PI },
            speed,
            dir,
            target_lane: lane,
            target_speed: speed,
            idm,
            generation: 0,
            accel: 0.0,
            brake: None,
            mobil_timer: 0.0,
        }
    }

    pub fn vx(&self) -> f64 {
        self.speed * self.heading.cos()
    }
    pub fn vy(&self) -> f64 {
        self.speed * self.heading.sin()
    }

    /// Speed-tracking controller used by the ego car (traffic uses IDM).
    pub fn cruise_accel(&self) -> f64 {
        match self.brake {
            Some(b) => -b,
            None => (0.8 * (self.target_speed - self.speed)).clamp(-5.0, A_MAX),
        }
    }

    /// Lateral controller: lateral-position P loop feeding a heading P loop,
    /// converted to a bicycle steering angle.
    fn steering(&self, road: &Road) -> f64 {
        let v = self.speed.max(1.0);
        let lat_vel_cmd = 0.6 * (road.center(self.target_lane) - self.y);
        let theta = (lat_vel_cmd / v).clamp(-0.35, 0.35).asin();
        let base = if self.dir > 0.0 { 0.0 } else { PI };
        let err = wrap(base + self.dir * theta - self.heading);
        let yaw_rate = 3.0 * err;
        let sin_beta = (yaw_rate * (VEH_L / 2.0) / v).clamp(-0.9, 0.9);
        (2.0 * sin_beta.asin().tan())
            .atan()
            .clamp(-PI / 4.0, PI / 4.0)
    }

    pub fn integrate(&mut self, accel: f64, road: &Road, dt: f64) {
        let beta = (0.5 * self.steering(road).tan()).atan();
        self.x += self.speed * (self.heading + beta).cos() * dt;
        self.y += self.speed * (self.heading + beta).sin() * dt;
        self.heading = wrap(self.heading + self.speed * beta.sin() / (VEH_L / 2.0) * dt);
        self.speed = (self.speed + accel * dt).max(0.0);
        self.accel = accel;
    }

    pub fn corners(&self) -> [(f64, f64); 4] {
        let (s, c) = self.heading.sin_cos();
        let (hl, hw) = (VEH_L / 2.0, VEH_W / 2.0);
        [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
            .map(|(u, v)| (self.x + u * c - v * s, self.y + u * s + v * c))
    }
}

pub fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// Separating-axis test for two oriented rectangles.
pub fn overlap(a: &Vehicle, b: &Vehicle) -> bool {
    if (a.x - b.x).abs() > VEH_L + VEH_W || (a.y - b.y).abs() > VEH_L + VEH_W {
        return false;
    }
    let (ca, cb) = (a.corners(), b.corners());
    [
        a.heading,
        a.heading + PI / 2.0,
        b.heading,
        b.heading + PI / 2.0,
    ]
    .iter()
    .all(|h| {
        let (s, c) = h.sin_cos();
        let proj = |pts: &[(f64, f64); 4]| {
            pts.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &(x, y)| {
                let p = x * c + y * s;
                (lo.min(p), hi.max(p))
            })
        };
        let ((a0, a1), (b0, b1)) = (proj(&ca), proj(&cb));
        a1 >= b0 && b1 >= a0
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crash {
    Collision,
    OffRoad,
}

/// Per-lane traffic generator settings (desired speed and bumper gap ranges).
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaneTraffic {
    pub speed: [f64; 2],
    pub gap: [f64; 2],
}

pub struct World {
    pub road: Road,
    /// Index `EGO` is the agent; indices are stable for the whole episode.
    pub vehicles: Vec<Vehicle>,
    pub time: f64,
    pub crash: Option<Crash>,
    pub(crate) traffic: Vec<LaneTraffic>,
    pub(crate) rng: StdRng,
    /// Scripted event: (vehicle index, start time, deceleration).
    pub(crate) brake_event: Option<(usize, f64, f64)>,
}

impl World {
    /// Nearest vehicle ahead of `i` whose centre is in `lane`'s band.
    /// Returns (index, bumper gap). `same_dir` limits it to vehicles travelling like `i`.
    pub fn leader(&self, i: usize, lane: usize, same_dir: bool) -> Option<(usize, f64)> {
        let me = &self.vehicles[i];
        self.vehicles
            .iter()
            .enumerate()
            .filter(|&(j, o)| {
                j != i && self.road.in_band(o.y, lane) && (!same_dir || o.dir == me.dir)
            })
            .map(|(j, o)| (j, (o.x - me.x) * me.dir))
            .filter(|&(_, s)| s > 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(j, s)| (j, s - VEH_L))
    }

    /// Nearest same-direction vehicle behind `i` in `lane`'s band: (index, bumper gap).
    pub fn follower(&self, i: usize, lane: usize) -> Option<(usize, f64)> {
        let me = &self.vehicles[i];
        self.vehicles
            .iter()
            .enumerate()
            .filter(|&(j, o)| j != i && o.dir == me.dir && self.road.in_band(o.y, lane))
            .map(|(j, o)| (j, (me.x - o.x) * me.dir))
            .filter(|&(_, s)| s >= 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(j, s)| (j, s - VEH_L))
    }

    fn lead_info(&self, i: usize, lane: usize) -> Option<(f64, f64)> {
        let me = &self.vehicles[i];
        self.leader(i, lane, true)
            .map(|(j, gap)| (gap, self.vehicles[j].vx() * me.dir))
    }

    fn idm_accel(&self, i: usize) -> f64 {
        let v = &self.vehicles[i];
        if let Some(b) = v.brake {
            return -b;
        }
        let cur = self.road.lane_of(v.y);
        let mut a = v.idm.accel(v.speed, self.lead_info(i, cur));
        if v.target_lane != cur {
            a = a.min(v.idm.accel(v.speed, self.lead_info(i, v.target_lane)));
        }
        a
    }

    /// MOBIL: change lane if it helps us more than it costs the new follower,
    /// and never force the new follower to brake harder than `B_SAFE`.
    fn mobil(&self, i: usize) -> Option<usize> {
        const POLITENESS: f64 = 0.3;
        const THRESHOLD: f64 = 0.2;
        let v = &self.vehicles[i];
        let cur = self.road.lane_of(v.y);
        if v.brake.is_some() || v.target_lane != cur || (v.y - self.road.center(cur)).abs() > 0.3 {
            return None;
        }
        let a_old = v.idm.accel(v.speed, self.lead_info(i, cur));
        let mut best = None;
        let mut best_gain = THRESHOLD;
        for cand in [cur.wrapping_sub(1), cur + 1] {
            if cand >= self.road.lanes || self.road.dir(cand) != v.dir {
                continue;
            }
            let lead = self.lead_info(i, cand);
            if lead.is_some_and(|(gap, _)| gap < 2.0) {
                continue;
            }
            let a_new = v.idm.accel(v.speed, lead);
            let mut follower_cost = 0.0;
            if let Some((f, gap)) = self.follower(i, cand) {
                let fv = &self.vehicles[f];
                if gap < 2.0 {
                    continue;
                }
                let a_f_new = fv.idm.accel(fv.speed, Some((gap, v.speed)));
                if a_f_new < -B_SAFE {
                    continue;
                }
                follower_cost = fv.idm.accel(fv.speed, self.lead_info(f, cand)) - a_f_new;
            }
            let gain = a_new - a_old - POLITENESS * follower_cost;
            if gain > best_gain {
                best_gain = gain;
                best = Some(cand);
            }
        }
        best
    }

    /// Advance physics by one `SIM_DT`. The ego's command must be set beforehand.
    pub fn step(&mut self) {
        if let Some((j, at, decel)) = self.brake_event
            && self.time >= at
        {
            self.vehicles[j].brake = Some(decel);
        }
        // Every vehicle decides from the same snapshot, then all move.
        let accels: Vec<f64> = (0..self.vehicles.len())
            .map(|i| {
                if i == EGO {
                    self.vehicles[EGO].cruise_accel()
                } else {
                    self.idm_accel(i)
                }
            })
            .collect();
        let mut lane_changes = Vec::new();
        for i in 1..self.vehicles.len() {
            let v = &mut self.vehicles[i];
            v.mobil_timer -= SIM_DT;
            if v.mobil_timer <= 0.0 {
                v.mobil_timer = 1.0;
                if let Some(l) = self.mobil(i) {
                    lane_changes.push((i, l));
                }
            }
        }
        for (i, l) in lane_changes {
            self.vehicles[i].target_lane = l;
        }
        let road = self.road;
        for (v, a) in self.vehicles.iter_mut().zip(accels) {
            v.integrate(a, &road, SIM_DT);
        }
        self.time += SIM_DT;
        self.respawn();
        let ego = &self.vehicles[EGO];
        if !self.road.on_road(ego.y) {
            self.crash = Some(Crash::OffRoad);
        } else if self.vehicles[1..].iter().any(|o| overlap(ego, o)) {
            self.crash = Some(Crash::Collision);
        }
    }

    /// Keeps traffic density constant around the ego: vehicles that drift out of
    /// range reappear on the far side, if there is room.
    fn respawn(&mut self) {
        let ex = self.vehicles[EGO].x;
        for i in 1..self.vehicles.len() {
            if Some(i) == self.brake_event.map(|e| e.0) {
                continue;
            }
            let v = &self.vehicles[i];
            let rel = v.x - ex;
            let new_x = if v.dir > 0.0 {
                if rel < -150.0 {
                    ex + self.rng.random_range(250.0..=350.0)
                } else if rel > 400.0 {
                    ex - self.rng.random_range(110.0..=150.0)
                } else {
                    continue;
                }
            } else if rel < -100.0 {
                ex + self.rng.random_range(500.0..=700.0)
            } else {
                continue;
            };
            let lanes: Vec<usize> = (0..self.road.lanes)
                .filter(|&l| self.road.dir(l) == v.dir)
                .collect();
            let lane = lanes[self.rng.random_range(0..lanes.len())];
            let clear = self.vehicles.iter().enumerate().all(|(j, o)| {
                j == i || !self.road.in_band(o.y, lane) || (o.x - new_x).abs() > 30.0
            });
            if !clear {
                continue;
            }
            let t = self.traffic[lane];
            let speed = self.rng.random_range(t.speed[0]..=t.speed[1]);
            let generation = v.generation + 1;
            let mut nv = Vehicle::new(&self.road, lane, new_x, speed, Idm::with_speed(speed));
            nv.generation = generation;
            nv.mobil_timer = self.rng.random_range(0.0..1.0);
            self.vehicles[i] = nv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sat_detects_overlap_and_separation() {
        let road = Road {
            lanes: 2,
            oncoming: 0,
        };
        let a = Vehicle::new(&road, 0, 0.0, 20.0, Idm::with_speed(20.0));
        let mut b = a.clone();
        b.x = 4.0;
        assert!(overlap(&a, &b));
        b.x = 5.5;
        assert!(!overlap(&a, &b));
        b.x = 0.0;
        b.y = LANE_W;
        assert!(!overlap(&a, &b));
    }

    #[test]
    fn idm_stops_behind_a_stopped_car() {
        let idm = Idm::with_speed(30.0);
        let (mut x, mut v) = (0.0, 30.0);
        for _ in 0..600 {
            let a = idm.accel(v, Some((200.0 - x - VEH_L, 0.0)));
            v = (v + a * SIM_DT).max(0.0);
            x += v * SIM_DT;
        }
        assert!(x < 200.0 - VEH_L, "IDM car hit the obstacle: x = {x}");
        assert!(v < 0.1);
    }
}
