//! Top-down GIF recorder following the ego car. Draws the chosen plan (yellow
//! dots), each nearby car's predicted path, and its calibrated 2 s uncertainty box.

use crate::agent::Decision;
use crate::sim::{EGO, LANE_W, POLICY_DT, Vehicle, World};
use anyhow::Result;
use std::{borrow::Cow, fs::File, io::BufWriter, path::Path};

const PX_PER_M: f64 = 6.0;
const BEHIND_M: f64 = 50.0;
const VIEW_M: f64 = 170.0;
const MARGIN_M: f64 = 2.0;

#[rustfmt::skip]
const PALETTE: [[u8; 3]; 10] = [
    [46, 52, 44],    // 0 verge
    [74, 76, 80],    // 1 asphalt
    [222, 222, 214], // 2 lane marking
    [226, 184, 60],  // 3 centre line / plan
    [86, 190, 110],  // 4 ego
    [92, 140, 214],  // 5 traffic
    [222, 128, 70],  // 6 oncoming
    [150, 186, 236], // 7 prediction
    [214, 64, 64],   // 8 crash
    [118, 122, 128], // 9 uncertainty box
];

pub struct Recorder {
    enc: gif::Encoder<BufWriter<File>>,
    w: usize,
    h: usize,
    buf: Vec<u8>,
}

impl Recorder {
    pub fn create(path: &Path, lanes: usize) -> Result<Self> {
        let (w, h) = (
            (VIEW_M * PX_PER_M) as usize,
            ((lanes as f64 * LANE_W + 2.0 * MARGIN_M) * PX_PER_M) as usize,
        );
        let mut enc = gif::Encoder::new(
            BufWriter::new(File::create(path)?),
            w as u16,
            h as u16,
            PALETTE.as_flattened(),
        )?;
        enc.set_repeat(gif::Repeat::Infinite)?;
        Ok(Self {
            enc,
            w,
            h,
            buf: vec![0; w * h],
        })
    }

    fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: u8) {
        let cl = |v: f64, max: usize| (v.max(0.0) as usize).min(max);
        for py in cl(y0, self.h)..cl(y1, self.h) {
            self.buf[py * self.w + cl(x0, self.w)..py * self.w + cl(x1, self.w)].fill(c);
        }
    }

    fn outline(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: u8) {
        self.rect(x0, y0, x1, y0 + 1.0, c);
        self.rect(x0, y1 - 1.0, x1, y1, c);
        self.rect(x0, y0, x0 + 1.0, y1, c);
        self.rect(x1 - 1.0, y0, x1, y1, c);
    }

    fn vehicle(&mut self, v: &Vehicle, to_px: impl Fn(f64, f64) -> (f64, f64), c: u8) {
        let corners = v.corners().map(|(x, y)| to_px(x, y));
        let (lo_x, hi_x) = corners
            .iter()
            .fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0)));
        let (lo_y, hi_y) = corners
            .iter()
            .fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
        let (cx, cy) = to_px(v.x, v.y);
        let (s, co) = v.heading.sin_cos();
        let (hl, hw) = (
            crate::sim::VEH_L / 2.0 * PX_PER_M,
            crate::sim::VEH_W / 2.0 * PX_PER_M,
        );
        for py in (lo_y.max(0.0) as usize)..(hi_y.max(0.0) as usize).min(self.h) {
            for px in (lo_x.max(0.0) as usize)..(hi_x.max(0.0) as usize).min(self.w) {
                let (dx, dy) = (px as f64 + 0.5 - cx, py as f64 + 0.5 - cy);
                if (dx * co + dy * s).abs() <= hl && (-dx * s + dy * co).abs() <= hw {
                    self.buf[py * self.w + px] = c;
                }
            }
        }
    }

    pub fn frame(&mut self, world: &World, decision: Option<&Decision>) -> Result<()> {
        let road = world.road;
        let ex = world.vehicles[EGO].x;
        let to_px = |x: f64, y: f64| {
            (
                (x - ex + BEHIND_M) * PX_PER_M,
                (y + LANE_W / 2.0 + MARGIN_M) * PX_PER_M,
            )
        };
        let (w, h) = (self.w as f64, self.h as f64);

        self.buf.fill(0);
        let (_, top) = to_px(0.0, -LANE_W / 2.0);
        let (_, bottom) = to_px(0.0, road.center(road.lanes - 1) + LANE_W / 2.0);
        self.rect(0.0, top, w, bottom, 1);
        self.rect(0.0, top, w, top + 2.0, 2);
        self.rect(0.0, bottom - 2.0, w, bottom, 2);
        for l in 1..road.lanes {
            let (_, y) = to_px(0.0, road.center(l) - LANE_W / 2.0);
            if l == road.oncoming {
                self.rect(0.0, y - 1.0, w, y + 1.0, 3);
            } else {
                // Dashes fixed to the road, so they scroll past.
                let mut x = -(ex.rem_euclid(12.0)) * PX_PER_M;
                while x < w {
                    self.rect(x, y - 1.0, x + 6.0 * PX_PER_M, y + 1.0, 2);
                    x += 12.0 * PX_PER_M;
                }
            }
        }

        if let Some(plan) = decision.and_then(|d| d.plan.as_ref()) {
            for (j, traj) in &plan.predictions {
                let o = &world.vehicles[*j];
                for p in traj {
                    let (px, py) = to_px(o.x + p.dx, o.y + p.dy);
                    self.rect(px - 1.0, py - 1.0, px + 1.0, py + 1.0, 7);
                }
                let p = traj[(2.0 / crate::predict::PRED_DT) as usize - 1];
                let (cx, cy) = to_px(o.x + p.dx, o.y + p.dy);
                let (hx, hy) = (
                    (crate::sim::VEH_L / 2.0 + p.sx) * PX_PER_M,
                    (crate::sim::VEH_W / 2.0 + p.sy) * PX_PER_M,
                );
                self.outline(cx - hx, cy - hy, cx + hx, cy + hy, 9);
            }
            for &(x, y) in &plan.ego_path {
                let (px, py) = to_px(x, y);
                self.rect(px - 1.5, py - 1.5, px + 1.5, py + 1.5, 3);
            }
        }

        for (i, v) in world.vehicles.iter().enumerate() {
            let c = match (i == EGO, world.crash.is_some(), v.dir < 0.0) {
                (true, true, _) => 8,
                (true, false, _) => 4,
                (false, _, true) => 6,
                _ => 5,
            };
            self.vehicle(v, to_px, c);
        }
        // Speed bar along the bottom edge: full width = 40 m/s.
        let speed = world.vehicles[EGO].speed;
        self.rect(
            0.0,
            h - 4.0,
            w * (speed / 40.0).min(1.0),
            h,
            if decision.is_some_and(|d| d.aeb) {
                8
            } else {
                4
            },
        );

        let mut f = gif::Frame::default();
        (f.width, f.height) = (self.w as u16, self.h as u16);
        f.delay = if world.crash.is_some() {
            150
        } else {
            (POLICY_DT * 100.0) as u16
        };
        f.buffer = Cow::Borrowed(&self.buf);
        self.enc.write_frame(&f)?;
        Ok(())
    }
}
