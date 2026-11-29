# ev-sim2real

**Check, tune and verify an electric-vehicle simulator against real vehicle logs.**

[![tests](https://github.com/Azouz2K21/ev-sim2real/actions/workflows/ci.yml/badge.svg)](https://github.com/Azouz2K21/ev-sim2real/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/Azouz2K21/ev-sim2real)](https://github.com/Azouz2K21/ev-sim2real/releases/latest)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## In plain terms

A **simulator** is a computer copy of a car: give it the speed and the road, and it predicts what the
battery does. It is only useful if it matches the real car, and it never matches exactly. This
project takes a simulator, a **controller** (the software that works the pedal) and **recordings from
real cars**, and then:

1. **checks** that they describe the same thing, before changing anything;
2. **tunes** the simulator so its predictions are closer to the recordings;
3. **measures** how wrong it still is, on drives it was not tuned on;
4. **stresses** it with hard or rare drives, to find where the controller misbehaves without risking a car;
5. **re-tunes** the physics each time you give it newer recordings.

Machine learning does not replace the physics here. A learned correction is used to predict and to
verify; the update loop and the closed-loop tests run on physics alone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
  <img alt="Three paths. A full run checks the logs, aligns them, fits the physics, adds an ML correction and verifies on later trips. The update loop learns physics parameters from new logs and stores versions. The stress loop drives the simulator with the controller, finds a failure, fixes it and searches again." src="docs/pipeline-light.svg" width="920">
</picture>

- [Results on real logs](#results-on-real-logs)
- [Quick start](#quick-start)
- [Plug in your own model, controller and logs](#plug-in-your-own-model-controller-and-logs)
- [The pipeline, stage by stage](#the-pipeline-stage-by-stage)
- [The physics](#the-physics)
- [Calibration](#calibration)
- [How noise is handled](#how-noise-is-handled)
- [Where machine learning is used](#where-machine-learning-is-used)
- [Verification](#verification)
- [Limitations](#limitations)
- [Data and credits](#data-and-credits)

## Results on real logs

Three 2013 Nissan Leafs, 306 trips, 52 hours, 1,690 km. Each car's trips are split **by time**:
215 for fitting, 45 for validation, 46 later ones for testing.

| Model, on the 46 test trips | Trip energy error (median) | Power RMSE | Power R² |
|---|---|---|---|
| Physics with published values | 10.9 % | 3.82 kW | 0.853 |
| Physics, calibrated | 10.1 % | 3.82 kW | 0.853 |
| **Calibrated + ML residual** | **9.2 %** | **3.70 kW** | **0.862** |
| Calibrated, road gravity ignored | 9.4 % | 4.97 kW | 0.752 |
| Calibrated, logger time offset ignored | 10.1 % | 4.36 kW | 0.809 |
| FASTSim's own Leaf, untuned (reference) | 21.7 % | 4.85 kW | 0.763 |

![Sim-to-real gap](docs/figures/sim_to_real_gap.png)

**Read this honestly:**

- **Tuning gained nothing measurable in trip energy.** A physics model with sensible published values
  was already close. The median went from 10.9 % to 10.1 % (calibrated) and 9.2 % (with ML), but
  resampling the 46 trips puts the gain of the last one anywhere from −2.6 to +4.4 points (95 %
  interval). On the training trips, calibration did remove an overall energy shortfall
  (−7.9 % → −0.5 %).
- **The ML correction gives a small, consistent gain in second-by-second power:** 3.82 → 3.70 kW
  RMSE (95 % interval of the gain: 0.09 to 0.14 kW). Calibration alone did not change it.
- **Gravity and time alignment matter far more than tuning:** leaving out gravity costs 1.15 kW of
  RMSE (1.00 to 1.30) and ignoring the time offset 0.54 kW (0.46 to 0.62). Neither moves the median
  *trip* energy measurably.
- **The 10 % energy gate is passed with the ML correction (9.2 %) and missed without it (10.09 %)**,
  a difference within the noise above. The registry stores parameters, so it judges them without ML
  and does **not** promote them.
- **Tuning on one car did not transfer to another.** Fitted on car 455 and tested on car 10, the
  median energy error stayed at 16.3 %. The predicted energy for car 10 is about 18 % short of
  what it used. Nothing from car 10 is used: the battery model and time offset are also learned
  from car 455 alone.
- **Trip-by-trip adaptation made no measurable difference here** (10.4 % against 10.5 %): nothing
  about these cars changed enough. It does on synthetic data where something does change.
- **Two parameters end on a physical limit**, so something is missing from the physics.
- **The test trips are not blind.** Their results were looked at several times while the pipeline
  was being built (the first look exposed the time offset and heater problems). Treat the
  numbers as development results.

| Acceptance gate (on the final model) | Value | Limit | |
|---|---|---|---|
| Median trip energy error | 9.2 % | ≤ 10 % | pass |
| Battery power RMSE | 3.70 kW | ≤ 5 kW | pass |
| Battery power R² | 0.862 | ≥ 0.80 | pass |
| State-of-charge error at trip end (mean) | 1.46 points | ≤ 2 points | pass |
| Battery voltage RMSE | 3.56 V | ≤ 6 V | pass |

![Telemetry on a held-out trip](docs/figures/telemetry.png)

## Quick start

Python 3.9 or newer, and pip 21.3 or newer (`python -m pip install --upgrade pip`).

```bash
pip install -e ".[test]"

# 1. Synthetic drives with known true parameters. No download, about a minute.
python -m evsim2real run -c configs/demo.yaml

# 2. Newer logs arrive: adjust the parameters the last run promoted.
python -m evsim2real update -c configs/demo_update.yaml

# 3. Real vehicles. Downloads about 800 MB of public data once.
python -m evsim2real fetch
python -m evsim2real run -c configs/leaf.yaml      # about 3 minutes

pytest
```

Run these from the repository root. The version registry sits next to the run folders.

Optional reference simulator for the cross-check: `pip install -e ".[fastsim]"`.

Each run writes to `runs/<name>/`:

| File | Contents |
|---|---|
| `report.html` | everything below in one self-contained page |
| `summary.json` | all numbers, machine readable |
| `preflight.json` | every check with PASS, WARN or FAIL and the reason |
| `per_trip.csv`, `tracking.csv` | per-trip errors and the parameter history |
| `rare_scenarios.csv` | generated scenarios |
| `figures/` | telemetry, error, parameter, noise, scenario and thermal plots |

Exit code: `0` all gates passed, `1` a gate failed, `2` the pre-flight check stopped the run.

## Plug in your own model, controller and logs

### Simulator

Subclass [`Simulator`](src/evsim2real/simulator.py). A complete example with its own parameters
is in [`examples/my_simulator.py`](examples/my_simulator.py).

```python
class MyModel(Simulator):
    required_inputs = ("speed_mps", "accel_mps2", "grade")  # checked against the logs
    outputs = ("batt_power_w",)                             # what gets compared

    def tunable(self):            # Parameter(name, start, low, high, prior_std, tunable=True)
        return list(self.PARAMETERS)

    def params(self, overrides=None): ...   # all values, with fitted ones applied
    def predict(self, frame, p): ...        # battery power for the logged motion
```

```bash
python -m evsim2real run -c configs/demo.yaml --simulator examples/my_simulator.py:ConstantEfficiency
```

Add `step()` and `force_limits()` to also run it closed loop with a controller. Without them the
closed-loop and stress stages are skipped and the rest still runs.

### Controller

Return a pedal command in [−1, 1]. `requires` lists the observations you read. See
[`examples/my_controller.py`](examples/my_controller.py).

```bash
python -m evsim2real run -c configs/demo.yaml --controller examples/my_controller.py:SpeedPI
```

Plug-in files are executed as Python, so only load files you trust.

### Logs (no code needed)

A CSV file plus a [mapping file](examples/log_mapping.yaml) naming each column and its unit:

```yaml
trip_column: TripNo
start_column: StartedAt          # optional: when each trip began
time: {column: t_ms, unit: ms}
signals:
  speed_mps:      {column: VehSpd_kph, unit: km/h}
  batt_current_a: {column: PackI, scale: -1}     # this logger counts discharge as negative
  batt_voltage_v: {column: PackV}
  soc:            {column: SOC_pct, unit: "%"}
```

```bash
python examples/make_example_log.py
python -m evsim2real check -c configs/csv_example.yaml   # checks only
python -m evsim2real run   -c configs/csv_example.yaml
```

Required: speed, battery current, battery voltage, state of charge. Road elevation or grade,
outside temperature, wind, heater and A/C power are used when present. Anything filled in with a
default is reported by the pre-flight check.

Later trips are the test, so trips are put in time order: by `start_column` if given, otherwise
by the first time stamp. If every trip's clock starts at zero, the order of the file is used.

### Vehicle

A [YAML profile](configs/leaf_2013.yaml): identity (which cars, voltage range, capacity),
constants, and parameters. Every parameter has a value, bounds, a prior width and a written
**source**.

## The pipeline, stage by stage

| Stage | What it does |
|---|---|
| `load` | Converts logs to canonical names and SI units at 1 Hz; splits by time |
| `check` | Pre-flight gate (below). A FAIL stops the run |
| `align` | Finds the delay between the motion and electrical signals |
| `calibrate` | Fits the battery model, then the simulator's tunable parameters |
| `track` | Predicts each later trip, then learns from it |
| `hybrid` | Trains the ML residual on fit trips, selects it on half the validation trips |
| `verify` | Test trips: metrics, gates, ablations, intervals, other-car test, FASTSim |
| `noise` | Learns sensor noise from standstill data and checks the synthetic version |
| `stress` | Closed loop, rare scenarios, falsification, fix and re-verify, surrogate |
| `thermal` | Fits and tests stator, rotor and battery temperatures |
| `publish` | Registry entry, figures, report |

Any prefix can be run from Python with `Pipeline(config).run(until="verify")`.

### Pre-flight checks

Tuning against mismatched data gives confident nonsense, so these run before any parameter moves.

| Check | On failure |
|---|---|
| Logs contain every signal the simulator reads, and the battery signals | FAIL |
| Simulator produces battery power and runs on a real trip | FAIL |
| Every observation the controller asks for can be supplied | FAIL |
| Units: physical ranges, acceleration plausibility (catches km/h passed as m/s), 1 Hz | FAIL |
| Vehicle IDs and pack voltage match the profile | FAIL |
| Current sign convention; untuned energy within 0.6–1.6 of logged | FAIL |
| Inputs that were assumed rather than measured | WARN |
| Battery capacity implied by the logs against the profile | WARN |
| Time offset between signals (FAIL at 3 s) | WARN |
| Later data outside the conditions used for tuning | WARN |
| Parameters the logs cannot tell apart | WARN |

On the Leaf logs this reports, among other things, that the cars hold only 43–46 Ah per 100 %
state of charge against 66 Ah nameplate. That may be wear or a narrower usable window; the logs
cannot say which, so the value measured from the logs is used.

### Adjusting parameters over time

`update` takes newer logs and the last **promoted** registry entry:

1. run the pre-flight checks on the new logs (FAIL: nothing changes);
2. skip trips that were already learned from (matched by content, not by name), since counting
   them twice would overstate certainty;
3. predict each new trip **before** learning from it, then update;
4. promote the new version only if those predictions pass the energy gate. A failed version is
   recorded but never built upon.

A full run promotes its calibrated physics parameters only if they pass the gates **without** the
ML residual, because the parameters are what the registry stores. On the Leaf logs they miss by
0.09 points, so `update` has nothing to build on there; the walk-through uses the synthetic demo.

In the demo the new logs come from the same car on softer tyres. Rolling resistance moves from
0.0106 to 0.0129 (true value 0.0130), and the median energy error is 0.2 % against 4.5 % without
updating.

## The physics

Notation: speed $v$ (m/s), acceleration $a$, road grade $g_r$ (rise/run), mass $m$, gravity $g$.

### Road load

```math
F_{\text{aero}} = \tfrac12\,\rho\,C_dA\,(v+v_w)\,\lvert v+v_w\rvert
\qquad
\rho = \frac{101325\,(1-2.25577\times10^{-5}h)^{5.25588}}{287.05\,(T_a+273.15)}
```

```math
F_{\text{roll}} = m\,g\,C_{rr}\,\max\!\big(1+\alpha\,(20-T_a),\,0.7\big)\cos\theta\cdot\min(v/0.5,\,1)
```

```math
F_{\text{grade}} = m\,g\sin\theta,\quad \theta=\arctan g_r
\qquad
F_{\text{inertia}} = \delta\,m\,a
```

```math
P_w = (F_{\text{aero}}+F_{\text{roll}}+F_{\text{grade}}+F_{\text{inertia}})\,v
```

$v_w$ is headwind, $h$ elevation, $T_a$ outside temperature (°C), $\alpha$ the temperature
coefficient of rolling resistance, and $\delta = 1.05$ accounts for rotating parts.

### Electric drive and regeneration

```math
P_{\text{shaft}} =
\begin{cases}
P_w/\eta & P_w \ge 0\\
\max\!\big(P_w\,\eta\,\beta\,\phi(v),\,-P_{\text{regen,max}}\big) & P_w<0
\end{cases}
\qquad
\phi(v)=\mathrm{clip}\!\left(\frac{v-v_{lo}}{v_{hi}-v_{lo}},0,1\right)
```

```math
\omega = \frac{v\,G}{r_w}\qquad \tau = \mathrm{clip}\!\left(\frac{P_{\text{shaft}}}{\max(\omega,10)},\,\pm\tau_{max}\right)
```

```math
P_{\text{loss}} = \big(P_0 + k_{cu}\,\tau^2 + k_{fe}\,\omega\big)\cdot\min(\omega/5,\,1)
```

```math
P_{\text{batt}} = P_{\text{shaft}} + P_{\text{loss}} + P_{\text{aux}} + \kappa\,(P_{\text{heat}}+P_{\text{AC}})
```

$\eta$ driveline efficiency, $\beta$ the share of braking the motor takes, $\phi$ the fade to
friction brakes at low speed, $G$ gear ratio, $r_w$ wheel radius, $\kappa$ the battery power drawn
per watt of logged heater or A/C.

### Battery

An open-circuit voltage curve with one series resistance, and coulomb counting:

```math
V = U(z) - I R \qquad P = V I
\;\Rightarrow\;
I = \frac{U(z)-\sqrt{U(z)^2-4RP}}{2R}
```

```math
z_{k+1} = z_k - \frac{I_k\,\Delta t}{3600\,Q}
```

$z$ is state of charge, $U(z)$ a non-decreasing piecewise-linear curve fitted together with $R$ by
bounded least squares, and $Q$ (Ah) the median of $`\int I\,dt / (3600\,\Delta z)`$ over trips that
use at least 10 % charge.

### Thermal

Each part (stator, rotor, battery) is one lumped node, heated by its losses and cooled towards
the **measured** coolant temperature $T_c$:

```math
\frac{dT}{dt} = \gamma\,\dot Q - \frac{T-T_c}{\tau_{th}}
\quad\Longrightarrow\quad
T_{k+1} = T_{ss} + (T_k - T_{ss})\,e^{-\Delta t/\tau_{th}},\quad T_{ss}=T_c+\gamma\,\dot Q\,\tau_{th}
```

Motor heat $\dot Q$ is $P_{\text{loss}}$; battery heat is $I^2R$. $\gamma$ (K/J) and $\tau_{th}$ (s) are
fitted. Each test trip is simulated from its first temperature reading only.

On 131 held-out CUPRA Born trips:

| Node | Model RMSE | Hold first value | Equal to coolant | Time constant |
|---|---|---|---|---|
| Stator | 1.4 °C | 9.3 °C | 10.3 °C | 556 s |
| Rotor | 2.3 °C | 17.9 °C | 27.1 °C | 1661 s |
| Battery | 0.47 °C | 1.17 °C | 5.74 °C | **at the 20,000 s limit** |

The battery's time constant is **not identified**: its temperature moves only 0.3 °C in a typical
trip, so these logs say almost nothing about its cooling.

![Thermal model on a held-out trip](docs/figures/thermal.png)

## Calibration

The parameters $\theta$ are fitted to logged battery power with bounds, a Gaussian prior and a
loss that limits the pull of outliers:

```math
\hat\theta = \arg\min_{\theta_{lo}\le\theta\le\theta_{hi}}
\;\frac{1}{\tau_c}\sum_k 2\,\rho_H\!\left(\frac{e_k(\theta)}{\sigma}\right)
+ \sum_j \left(\frac{\theta_j-\theta^0_j}{s_j}\right)^2
```

```math
\rho_H(z) = \begin{cases} z^2/2 & \lvert z\rvert\le c\\ c\lvert z\rvert - c^2/2 & \lvert z\rvert>c\end{cases}
\qquad c = 1.345
```

$e_k$ is model minus log, $\sigma = 1.4826\cdot$ MAD of the residuals, $\tau_c$ their
autocorrelation time, and $\theta^0_j, s_j$ the prior.

**Uncertainty** treats each trip, not each sample, as an independent piece of evidence:

```math
\Sigma = H^{-1}\Big(\Lambda + \sum_{\text{trips } g} q_g q_g^{\top}\Big)H^{-1},
\qquad H = J^{\top}J + \Lambda,\quad \Lambda = \mathrm{diag}(1/s_j^2)
```

where $q_g = J_g^{\top} r_g$ is one trip's gradient. The result is never allowed below the naive
$H^{-1}$.

**Tracking** is a Kalman (information) filter on the parameters. Here $r$ and $J$ are one trip's
Huber-weighted residuals and their Jacobian, divided by $\sqrt{\tau_c D}$. $D \ge 1$ is the median
ratio of the trip-clustered variance to the naive one in the batch fit, so that tracking does not
become more certain than the batch fit would. For each trip:

```math
\Sigma^- = \Sigma + \mathrm{diag}\big((d\,s_j)^2\big)
\qquad
\Sigma^+ = \big((\Sigma^-)^{-1} + J^{\top}J\big)^{-1}
\qquad
\theta^+ = \theta - \Sigma^+ J^{\top} r
```

$d$ is the assumed drift per trip. A **drift alarm** compares the trip's mean error $\bar e$ with how
much trip means normally scatter ($s_{\text{trip}}$): $z = \bar e \big/ \sqrt{s_{\text{trip}}^2 + \sigma^2\tau_c/N}$, alarm when $\lvert z\rvert>3$.

### Fitted values on the Leaf logs

| Parameter | Start | Fitted | ± | Note |
|---|---|---|---|---|
| Drag area $C_dA$ (m²) | 0.66 | 0.557 | 0.014 | |
| Rolling resistance $C_{rr}$ | 0.0095 | 0.01236 | 0.0003 | |
| Temperature coefficient $\alpha$ (1/K) | 0.006 | 0.015 | 0.0016 | **at limit** |
| Constant loss $P_0$ (W) | 300 | 0 | 56 | **at limit** |
| Copper loss $k_{cu}$ (W/Nm²) | 0.12 | 0.204 | 0.007 | |
| Regeneration share $\beta$ | 0.80 | 0.796 | 0.006 | |
| Auxiliary load (W) | 350 | 92 | 41 | |
| Heater/AC scale $\kappa$ | 1.00 | 1.31 | 0.035 | |

These are **effective** values that make this model match these logs, not measurements of the
car. Two sit on a physical limit, which the pipeline flags as a sign that the model is missing
something (cold-weather behaviour is the obvious suspect). Drag and rolling resistance are
partly correlated, and so are auxiliary load and heater scale.

The iron-loss term $k_{fe}$ is held fixed: like rolling resistance it grows in proportion to speed,
and the logs cannot separate the two.

![Parameters over time](docs/figures/parameter_tracking.png)

## How noise is handled

| Source of error | Treatment |
|---|---|
| Sensor noise and glitches | Huber loss; noise scale from the median absolute deviation |
| Errors correlated from second to second | Samples down-weighted by the autocorrelation time |
| Whole trips being off (wind, load, tyre pressure) | Trip-clustered uncertainty, carried into tracking; drift alarm scaled by trip-to-trip scatter |
| Delay between motion and electrical signals | Estimated, then applied to the **model** (below) |
| Dropouts and impossible values (e.g. 1023.8 °C) | Removed on load; long gaps split the trip |
| Noisy elevation | Smoothed; grade taken over a 15-sample window and only when the car has moved |
| Logged heater and A/C power reading low | Fitted scale factor $\kappa$ |
| Parameters the data cannot determine | Priors; flagged as not identified or at limit |
| Slow change (tyres, season, wear) | Process noise in the tracking filter |
| Everything left over (unmeasured wind, driver, 1 Hz sampling) | Conformal prediction intervals |

### Time offset: delay the model, not the log

Electrical signals in these logs lag the motion signals by about 0.7 s. The obvious fix is to
shift the measurement back. That interpolates it, which flattens peaks. A synthetic test with
known answers showed the cost: the regeneration share came out as 0.672 instead of 0.700, and
copper loss as 0.122 instead of 0.150 W/Nm².

So the log is never modified. The model's output is delayed instead, so both sides pass through
the same operation, and the same test then returns 0.701 and 0.149:

```math
\tilde P_k = (1-f)\,P_{k-n} + f\,P_{k-n-1},\qquad \text{delay} = n+f
```

![Time alignment](docs/figures/time_alignment.png)

### Sensor noise model

To make simulated telemetry look like logged telemetry:

```math
y_k = q\cdot\mathrm{round}\!\left(\frac{x_k+n_k}{q}\right),\qquad
n_k = \varphi\,n_{k-1} + w_k,\quad w_k\sim\mathcal N\big(0,\,\sigma_n^2(1-\varphi^2)\big)
```

with a share of samples dropped. $q$ is the logger's step, and $\sigma_n,\varphi$ are chosen so that the
**quantised** synthetic signal has the spread and autocorrelation seen while the car stands still.

| Channel | Real: spread, autocorrelation | Synthetic |
|---|---|---|
| Battery current | 0.84 A, 0.29 | 0.84 A, 0.29 |
| Battery voltage | 0.34 V, 0.80 | 0.33 V, 0.74 |

The model is available as `SensorNoise.apply`. It is fitted and checked by the pipeline but is
not yet injected into the closed-loop runs.

![Sensor noise](docs/figures/sensor_noise.png)

## Where machine learning is used

**Residual correction.** A gradient-boosted model learns `logged − physics`. Its correction is
capped, sized on validation trips, and **switched off** wherever speed, acceleration, grade or
temperature leave the range seen in training, so physics answers alone there. If it does not
improve the validation trips it is not applied at all. It is not given the logged state of charge
during a trip, only the starting value. It is not used in the closed loop, the stress tests or
`update`.

**Rare scenarios.** A Gaussian mixture learns the joint distribution of seven trip descriptors.
It asks for unlikely combinations, and each is turned into a drivable trace by bending the most
similar real trip. The trace rarely matches the request exactly, so it is measured again and kept
only if **the finished drive** is rarer than the 1st percentile of real trips and physically
possible (226 of 500 attempts). Of 12 diverse ones, 6 exceeded the battery current limit and 1
was not tracked.

![Rare scenarios](docs/figures/rare_scenarios.png)

**Falsification: find a failure, fix it, check the fix.** Differential evolution searches speed,
grade, headwind, temperature, cabin load, extra mass and starting charge for the worst case of
each requirement. The cabin load is a heater below 18 °C and air conditioning (at most 3.5 kW)
above, and speed and current are judged only while the battery still holds charge.

| Requirement | Limit | Worst found | |
|---|---|---|---|
| Speed tracking error (95th percentile) | 1.0 m/s | 1.32 m/s | violated |
| Battery current | 260 A | 333 A | violated |
| Charge at arrival | ≥ 5 % | below empty | violated |

The charge violation is simply not enough energy for the drive. The speed violation is mostly
the motor at full output (20 of the 30 seconds that miss), and a stiffer driver that knows the
true mass still misses at 1.25 m/s. The current violation is something a controller can prevent:
with a current limiter added, the same scenario peaks at **252 A**, and a fresh search finds nothing above 252 A. The 260 A limit is an
assumed value, and the limiter was checked against the same model it predicts with (apart from
the added mass), not against model error.

![Fix and re-verify](docs/figures/falsification_fix.png)

**Surrogate for slow runs.** A small neural network imitates the closed-loop results (R² 0.98 to
1.00 on 80 runs used neither to train it nor to choose it) and screens 100,000 scenarios. Per scenario it is about 30,000× faster,
which compares a batched network with an unoptimised Python loop. It only proposes: its worst
candidates are re-run with the full simulation before anything is reported.

## Verification

- **Tests with known answers** ([`tests/`](tests/)): synthetic drives with chosen parameters and a
  delay, which the pipeline must recover; the gate must stop km/h data, a flipped current sign,
  the wrong car, a missing signal and an impossible controller.
- **Split by time**: each car's test trips come after its fitting and validation trips.
- **Gates** fixed in the config and reported whether or not they pass.
- **Ablations** to show what each ingredient is worth.
- **Is a gain real?** The same test trips are resampled for both models, giving a 95 % interval for
  each improvement. An interval that includes zero is reported as no measurable gain.
- **Another vehicle** and an **independent simulator** (FASTSim) for comparison.
- **Prediction intervals** by split conformal prediction. Widths come per load band from the
  validation trips that played no part in choosing the residual; on later test trips the 90 %
  intervals covered 91 % of samples and 96 % of trip energies.

```math
q_b = \text{the } \tfrac{\lceil (n_b+1)\,0.9\rceil}{n_b}\text{ quantile of } \lvert y-\hat y\rvert \text{ in load band } b,
\qquad y \in \hat y \pm q_b
```

- **Version registry**: parameters, a fingerprint of every trip learned from, metrics, parent
  version, and whether it was promoted. Append-only.

A [CI workflow](.github/workflows/ci.yml) runs the tests and the synthetic pipeline on each push.

## Limitations

- **Wind is not measured.** Headwind is set to zero for real logs.
- **Road grade comes from elevation data** and is noisy. The dataset's own gradient column did not
  agree with its elevation, so grade is recomputed here.
- **1 Hz data** cannot show fast drivetrain or control behaviour. This is not a motor-control or
  vehicle-dynamics model; there is no lateral motion, tyre slip or inverter switching.
- **One vehicle model for the energy study** (three cars). The thermal study uses a different
  car (CUPRA Born), with flat road assumed and no battery current logged, so its heat input is
  estimated. The two studies are never mixed.
- **Thermal model needs measured coolant temperature.** It does not model the cooling loop.
- **Vehicle values marked "assumed" in the profiles** (current limit, regeneration limit) are not
  manufacturer specifications.
- **The controller is a driver model** for running scenarios, not production control software.

## Project layout

```
configs/                vehicle profiles and pipeline settings
src/evsim2real/
  signals.py            canonical names, units, ranges
  vehicle.py            parameters with bounds, priors and sources
  data/                 download, adapters, 1 Hz trips, time alignment, synthetic drives
  checks/preflight.py   the gate
  physics/              road load, drivetrain, battery, thermal
  simulator.py          the simulator contract and the physics simulator
  controller.py         the controller contract, driver model, closed loop
  calibrate/            batch fit, tracking filter, registry
  ml/                   residual, sensor noise, rare scenarios, surrogate
  verify/               metrics, intervals, figures, report, FASTSim check
  pipeline.py           the stages
  continuous.py         adjust parameters with new logs
examples/               plug-in simulator, controller and log mapping
docs/                   figures and the diagram script
tests/                  33 tests
```

## Data and credits

No data is committed. `fetch` downloads it from the original sources.

- **Vehicle Energy Dataset (VED)**: G. S. Oh, D. J. LeBlanc, H. Peng, "Vehicle Energy Dataset (VED),
  a Large-scale Dataset for Vehicle Energy Consumption Research", IEEE T-ITS, 2020.
  [Repository](https://github.com/gsoh/VED) (Apache-2.0).
- **Extended VED (eVED)**, which adds elevation: S. Zhang et al., "Extended Vehicle Energy Dataset
  (eVED)", arXiv:2203.08630. [Repository](https://bitbucket.org/datarepo/eved-dataset)
  (no license file; check before reusing).
- **Temperature telemetry**: TUM Institute of Automotive Technology, G. Balke, M. Schreiber,
  "TUMFTM/electric-vehicle-uds-dataset: V1.0", Zenodo,
  [doi:10.5281/zenodo.17532823](https://doi.org/10.5281/zenodo.17532823). The record lists CC BY 4.0
  and the README inside the archive says CC BY-NC 4.0, so treat it as non-commercial. The thermal
  figure here is derived from it.
- **[FASTSim](https://github.com/NatLabRockies/fastsim)** (Apache-2.0), used as an installed,
  independent reference: A. Brooker et al., "FASTSim: A Model to Estimate Vehicle Efficiency, Cost
  and Performance", SAE 2015-01-0973.
- Built on NumPy, SciPy, pandas, scikit-learn and Matplotlib.

## License

The code is [MIT](LICENSE). The datasets keep their own terms (above).
