# Enigmaa

A driving agent for the [highway-env](https://github.com/Farama-Foundation/HighwayEnv) simulator. At every step it predicts where the car would go under each of its five possible actions, scores those predicted paths, and picks the safest one that still makes progress. A rule-based emergency brake can override that choice.

Built for the INNOVITUS 1.0 hackathon. This is a prototype. See [Results](#results) for how it performs right now.

<p align="center">
  <img src="docs/images/intersection.gif" alt="The green ego car crossing a four-way intersection while blue traffic vehicles approach from each side" width="420">
  <br><sub>The agent (green) crossing <code>intersection-v0</code>. Recorded from <code>test_case_intersection.py</code>.</sub>
</p>

## How it works

Each step runs the same loop:

1. **Observe.** Read the positions and speeds of the ego car and nearby vehicles, and keep the last 3 frames.
2. **Predict.** For each action (left, idle, right, faster, slower), a small Transformer predicts the car's path over the next 30 steps. It outputs 3 possible paths with weights (a mixture model). The model is run 10 times with dropout on (MC dropout), and the spread between runs is used as the uncertainty estimate.
3. **Score.** Each predicted path is rewarded for forward progress and penalised for leaving the road or passing close to other cars.
4. **Shield.** Before the chosen action runs, a hard-coded check looks at the gap to nearby cars. If a crash looks imminent, it swerves or brakes instead.
5. **Learn.** After each episode, the model is fine-tuned in a background thread on what actually happened.

Each decision is also explained with Integrated Gradients ([Captum](https://captum.ai/)), which prints the input the model relied on most, for example "Leading Vehicle".

## Demo

| Overtaking (`highway-v0`) | Oncoming traffic (`two-way-v0`) |
| :---: | :---: |
| <img src="docs/images/overtake.gif" alt="Ego car changing lanes on a two-lane highway" width="100%"> | <img src="docs/images/oncoming.gif" alt="Ego car on a two-way road with oncoming traffic" width="100%"> |

Every clip is the longest episode out of a recorded batch, captured with the model weights shipped in this repo. The overtaking and oncoming clips both end in a collision.

## Results

Measured on 27 November 2026 by running each test-case script headless with the shipped `bayesian_model.pt`. Online learning stayed on, as in normal runs.

| Scenario | Environment | Episodes | Crashed | Median steps survived | Longest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Intersection | `intersection-v0` | 10 | 7 | 13 | 28 (no crash) |
| Overtake | `highway-v0` | 13 | 13 | 8 | 37 |
| Lane selection | `highway-v0` | 4 | 4 | 19 | 35 |
| Gap change | `highway-v0` | 5 | 5 | 20 | 29 |
| Braking | `highway-v0` | 23 | 23 | 4 | 16 |
| Oncoming | `two-way-v0` | 25 | 25 | 4 | 14 |

In short, the agent cannot drive reliably yet. It survives some intersection crossings, but on the highway scenarios it crashes in every episode, often within a few seconds. The printed uncertainty values are in the hundreds, which suggests the predictor is not well trained for these environments. Improving that is the main open task.

## Run it

Tested with Python 3.12 on Linux.

```bash
git clone https://github.com/l41n-pr0t0/Enigmaa.git
cd Enigmaa
python -m venv .venv && source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install captum filelock "gymnasium>=1.0" pygame
pip install -e ./HighwayEnv          # the modified highway-env in this repo

cd HighwayEnv
python test_cases/test_case_intersection.py
```

A pygame window opens and the agent runs for up to 1000 episodes. Close it with `Ctrl+C`.

Other scenarios live in `HighwayEnv/test_cases/`: `overtake`, `braking`, `lane_selection`, `gap_change`, `marginal_gap`, `cluster`, `oncoming`, `mpc`.

**Heads-up:** running a scenario overwrites `HighwayEnv/bayesian_model.pt` and the `data_test_case_*.npz` files, because the agent keeps learning as it drives. Commit or back them up first if you want to keep the current weights.

### Other entry points

| Command (from `HighwayEnv/`) | What it does |
| :--- | :--- |
| `python eval.py` | 3 quick headless episodes, prints steps survived |
| `python eval_report.py` | Runs the highway, two-way and intersection benchmarks |
| `python server_env.py` then `python client_script.py` | Runs the simulator as a TCP server on port 5005, so a separate process can send actions `0` to `4` |
| `python test_cases/test_case_ros2.py` | Same agent as a ROS2 node (needs a sourced ROS2 workspace). Publishes `/vehicle/cmd_vel`. |

## Repository layout

```
HighwayEnv/
  test_cases/          one script per scenario (agent + environment config)
  eval.py              quick evaluation
  eval_report.py       multi-environment benchmark
  server_env.py        TCP simulator server
  client_script.py     example TCP client
  patch_*.py           one-off scripts that patched the test cases (already applied)
  bayesian_model.pt    trained predictor weights
  highway_env/         modified copy of highway-env
docs/images/           README media
```

## Known issues

- The model and agent code is duplicated in every file under `test_cases/`. A fix to one scenario does not reach the others.
- `build/` and `dist/` hold PyInstaller output that is not needed to run the project.
- The live demo that used to be linked here (`enigmaa.space.z.ai`) is offline.

## Credits

The simulation is [highway-env](https://github.com/Farama-Foundation/HighwayEnv) by Edouard Leurent, maintained by the Farama Foundation under the MIT License. `HighwayEnv/` is a modified copy of it.

Team: [@l41n-pr0t0](https://github.com/l41n-pr0t0), [@AaditEmmi](https://github.com/AaditEmmi), [@dev-the-dev-while-deving](https://github.com/dev-the-dev-while-deving).
