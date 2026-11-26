# Enigmaa

A highway driving agent and the traffic simulator it drives in, written in Rust. Every 0.2 s the agent predicts where each nearby car will be over the next 4 seconds, with a calibrated uncertainty box. It then tries 24 maneuvers against those predictions and picks the best one. A safety shield based on RSS safe distances can veto or override the choice.

Built for the INNOVITUS 1.0 hackathon. The first prototype was Python on top of highway-env and is still in [`HighwayEnv/`](#python-prototype). This Rust version replaces it and fixes the bugs that made it crash.

<p align="center">
  <img src="docs/images/rust-overtake.gif" alt="Top-down view of a two-lane highway. The green ego car moves into the faster left lane and passes slower blue cars; yellow dots show its planned path, light-blue dots and grey boxes show predicted paths of other cars." width="100%">
  <br><sub><code>overtake</code>, learned predictor, seed 0. Green: ego. Yellow dots: chosen plan. Light-blue dots: predicted paths. Grey boxes: 90 % uncertainty box 2 s ahead. Bottom bar: ego speed (red while emergency braking).</sub>
</p>

## How it works

The agent runs this loop at 5 Hz on top of a 10 Hz simulation:

1. **Simulate.** Traffic follows the Intelligent Driver Model (IDM) for speed and MOBIL for lane changes. Every car, ego included, moves with a kinematic bicycle model, and collisions are exact rotated-rectangle checks. Cars that drift out of range reappear on the far side, so traffic density stays constant. Everything is in metres and seconds on one clock.
2. **Predict.** For every car within 120 m, a small neural network (an MLP, built with [candle](https://github.com/huggingface/candle)) predicts its movement for the next 4 s, in 10 steps. It predicts the correction to a constant-velocity guess, plus a variance for each step. It runs 8 times with dropout on (MC dropout), and the spread between runs adds model uncertainty. The resulting spread is then scaled by split-conformal calibration, so that 90 % of held-out trajectories stay inside the box at every step.
3. **Plan.** The planner tries 24 maneuvers (3 target lanes × 8 target speeds). For each, it rolls the ego's own dynamics forward 4 s with the same controller the simulator uses. It scores progress, speed, predicted contact (the other car's footprint grown by its uncertainty box), headway, lane changes, time in the oncoming lane and prediction spread, all in metres or as ratios. The first meta-action of the cheapest maneuver runs: left, idle, right, faster or slower.
4. **Shield.** Before an action runs, the shield checks the RSS minimum safe distance (Shalev-Shwartz et al., 2017) and the time to collision in every lane the ego occupies or is moving into. It cancels lane changes that would cut someone off, and demands 9 s of clearance before entering the oncoming lane. It slows down or brakes fully when the ego is inside the safe distance, and steers back from the oncoming lane when a car is approaching head-on.

Training is a separate step (`enigmaa train`). Driving never changes the model, and the benchmark uses seeds the training never saw.

## Demo

| Choosing a faster lane (`lane_selection`) | Passing in the oncoming lane (`oncoming`) |
| :---: | :---: |
| <img src="docs/images/rust-lane_selection.gif" alt="Four-lane highway; the ego moves from the slowest right lane toward faster lanes on the left" width="100%"> | <img src="docs/images/rust-oncoming.gif" alt="Two-way road with orange oncoming cars in the top lane; the ego follows a slow blue car" width="100%"> |

<p align="center">
  <img src="docs/images/rust-braking.gif" alt="Three-lane highway; the car ahead of the ego brakes to a stop and the ego stops behind it" width="100%">
  <br><sub><code>braking</code>: the car ahead stops at 7 m/s² at t = 4 s. The ego stops behind it, then waits, because the neighbouring lanes never open a gap that passes the shield.</sub>
</p>

All clips use the learned predictor with the shield on, seed 0. Recreate them with `enigmaa record`.

## Results

All numbers come from the commands under [Run it](#run-it), with the model in `models/`. Results are deterministic: the same seeds give the same table.

### Prediction

Held-out test set: 49,641 four-second trajectories from episodes that were not used for training or calibration.

| Predictor | Avg. error (ADE) | Error at 4 s (FDE) | Inside the 90 % box | Box half-size at 4 s (along × across) |
| :--- | ---: | ---: | ---: | ---: |
| Constant velocity | 1.73 m | 4.26 m | 90.3 % | 10.2 × 4.9 m |
| Learned (MLP + MC dropout) | 0.56 m | 1.46 m | 90.8 % | 3.7 × 2.0 m |

The learned model is about three times as accurate as the constant-velocity guess, and its 90 % box is about a third as long.

### Driving

Crashes out of 50 seeded episodes of 40 s each, and the ego's mean speed. `idle` keeps its lane and speed and never brakes. `shield` keeps its lane and uses the shield only. The two `mpc` policies use the planner plus the shield, with the constant-velocity or the learned predictor.

| Scenario | idle | shield | mpc-cv | mpc-learned |
| :--- | ---: | ---: | ---: | ---: |
| braking | 50/50 · 98 km/h | 0/50 · 14 km/h | 0/50 · 14 km/h | 0/50 · 15 km/h |
| cluster | 50/50 · 98 km/h | 0/50 · 41 km/h | 0/50 · 42 km/h | 0/50 · 41 km/h |
| gap_change | 50/50 · 95 km/h | 0/50 · 57 km/h | 0/50 · 57 km/h | 0/50 · 57 km/h |
| lane_selection | 50/50 · 92 km/h | 0/50 · 60 km/h | 0/50 · 65 km/h | 0/50 · 66 km/h |
| marginal_gap | 50/50 · 91 km/h | 0/50 · 51 km/h | 0/50 · 51 km/h | 0/50 · 51 km/h |
| oncoming | 50/50 · 83 km/h | 0/50 · 50 km/h | 1/50 · 50 km/h | 1/50 · 50 km/h |
| overtake | 50/50 · 103 km/h | 0/50 · 67 km/h | 0/50 · 77 km/h | 0/50 · 78 km/h |
| **all** | **350/350** | **0/350** | **1/350** | **1/350** |

The same planners with the shield turned off (`--no-shield`):

| Scenario | mpc-cv | mpc-learned |
| :--- | ---: | ---: |
| braking | 50/50 | 45/50 |
| cluster | 10/50 | 14/50 |
| gap_change | 0/50 | 1/50 |
| lane_selection | 0/50 | 0/50 |
| marginal_gap | 0/50 | 0/50 |
| oncoming | 47/50 | 42/50 |
| overtake | 0/50 | 0/50 |
| **all** | **107/350** | **102/350** |

What these show:

- **The shield does the safety work.** With it, every policy crashes in at most 1 of 350 episodes. Without it, the planner crashes in about 30 %.
- **The planner adds speed where lanes differ.** It is 10 km/h faster than shield-only in `overtake` and 6 km/h faster in `lane_selection`. In the other scenarios the traffic sets the pace. `cluster` spawns cars far tighter than IDM's preferred gap, so it collapses into a stop-and-go jam. In `braking`, the ego stops behind the stopped car and never finds a gap safe enough to merge into 25 m/s traffic.
- **Better prediction has not yet meant fewer crashes.** The learned predictor is 3× more accurate, but without the shield it crashes about as often as constant velocity. The planner looks only 4 s ahead and holds one maneuver for that whole time. That is too short to judge a pass in the oncoming lane or a car braking to a stop. A longer horizon, or plans that change maneuver partway, is the main open task.

One decision takes about 1 ms with the learned predictor and 0.2 ms with constant velocity.

## Run it

Needs Rust 1.88 or newer.

```bash
git clone https://github.com/l41n-pr0t0/Enigmaa.git
cd Enigmaa
cargo build --release

./target/release/enigmaa bench                     # the driving tables above (a few seconds on a multi-core CPU)
./target/release/enigmaa bench --no-shield --policies mpc-cv,mpc-learned
./target/release/enigmaa record --scenario scenarios/overtake.toml --out overtake.gif
./target/release/enigmaa train                     # rebuilds models/ and prints the prediction table (about 35 s)
cargo test --release
```

`bench` and `record` use the trained model in `models/`. `train` overwrites it, so commit or copy it first if you want to keep it. Every command takes `--help`.

### Scenarios

Each scenario is a short TOML file in `scenarios/`. To add one, copy a file and change the values. Bad values are rejected with a message when the file loads.

| File | What it tests |
| :--- | :--- |
| `overtake` | Two lanes. The ego lane is full of slow cars; the left lane is faster with usable gaps. |
| `braking` | Three lanes. The car 30 m ahead brakes hard to a stop at t = 4 s; neighbouring lanes are busy. |
| `lane_selection` | Four lanes with different speeds. The ego starts in the slowest lane. |
| `gap_change` | Three lanes. The ego lane is slow; the other lanes are dense, so lane changes need a real gap. |
| `marginal_gap` | Two lanes. A slow car ahead and a left lane whose gaps are only just big enough. |
| `cluster` | Three lanes spawned far denser than IDM's preferred spacing, so the traffic jams. |
| `oncoming` | Two-way road. The slow car ahead can only be passed in the oncoming lane. |

## Repository layout

```
src/
  sim.rs          road, vehicles, IDM, MOBIL, bicycle model, collisions
  scenario.rs     TOML scenario loading and validation
  predict.rs      features, constant-velocity and learned predictors, data collection, training, conformal calibration
  agent.rs        meta-actions, RSS/TTC shield, MPC planner, episode runner
  render.rs       GIF recorder
  main.rs         command line (train, bench, record)
scenarios/        one TOML file per scenario
models/           trained predictor weights and calibration
docs/images/      README media
HighwayEnv/       the original Python prototype (see below)
```

## Python prototype

The first version of Enigmaa is in `HighwayEnv/`. It is a modified copy of highway-env with the agent copied into each script in `test_cases/`. Measured on 27 November 2026 with the shipped `bayesian_model.pt`:

| Scenario | Environment | Episodes | Crashed | Median steps survived | Longest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Intersection | `intersection-v0` | 10 | 7 | 13 | 28 (no crash) |
| Overtake | `highway-v0` | 13 | 13 | 8 | 37 |
| Lane selection | `highway-v0` | 4 | 4 | 19 | 35 |
| Gap change | `highway-v0` | 5 | 5 | 20 | 29 |
| Braking | `highway-v0` | 23 | 23 | 4 | 16 |
| Oncoming | `two-way-v0` | 25 | 25 | 4 | 14 |

These numbers come from a different simulator, so they don't compare directly with the Rust tables. The Rust version fixes these problems in the prototype:

| Prototype problem | Rust version |
| :--- | :--- |
| Predicted path in metres, other cars in normalised [-1, 1] units, safety margin of 0.15 | Everything in metres |
| One agent step was 1 s, but other cars were moved forward as if it were 0.1 s, over a 30 s horizon | One clock: 0.1 s physics, 0.2 s decisions, 4 s horizon in 0.4 s steps |
| Uncertainty multiplied by 100, so it decided every action | Spread in metres with its own weight, calibrated by conformal prediction |
| Emergency brake at a fixed 25 m, checked once a second | RSS safe distance and time to collision, checked 5 times a second |
| Network predicted the ego's own path, though the ego's dynamics are known | Ego is rolled out with its real controller; the network predicts other cars |
| Model fine-tuned while driving and saved over the weights every episode | Separate `train` step; driving and benchmarks never change the model |
| Agent code copied into 9 scripts, plus `patch_*.py` scripts to keep them in sync | One crate; scenarios are TOML files |

To run the prototype, use Python 3.12:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install captum filelock "gymnasium>=1.0" pygame
pip install -e ./HighwayEnv
cd HighwayEnv && python test_cases/test_case_intersection.py
```

Running a prototype scenario overwrites `HighwayEnv/bayesian_model.pt`.

### Not ported to Rust yet

- The intersection scenario (`intersection-v0`).
- Integrated Gradients explanations of each decision.
- The TCP simulator server and the ROS2 node.
- A live window. The Rust version records GIFs instead.

## Credits

The simulator models are IDM (Treiber, Hennecke and Helbing, 2000) and MOBIL (Kesting, Treiber and Helbing, 2007). The shield follows Responsibility-Sensitive Safety (Shalev-Shwartz, Shammah and Shashua, 2017). The prototype in `HighwayEnv/` is a modified copy of [highway-env](https://github.com/Farama-Foundation/HighwayEnv) by Edouard Leurent, maintained by the Farama Foundation under the MIT License (see `HighwayEnv/LICENSE`).

Team: [@l41n-pr0t0](https://github.com/l41n-pr0t0), [@AaditEmmi](https://github.com/AaditEmmi), [@dev-the-dev-while-deving](https://github.com/dev-the-dev-while-deving).
