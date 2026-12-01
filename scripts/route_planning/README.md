# Route planning comparison

From the checkout root, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.route_planning.run --output results/pyatka-route-planning-v1
```

Optional `--graph small|full`, `--drift fit|validation` and `--model` filters
may each be repeated. The two drift labels refer to separate halves of the
nominal Bell412-1 recording. The experiment requires the frozen correction
model files and the original Pyatka sources identified by the scene manifest.
The output directory is exclusive to that run.

For the complete Pyatka graph, exact target centre, 5 m physical arrival
tolerance and unlimited search, use the separate configuration.

```powershell
.\.venv\Scripts\python.exe -m scripts.route_planning.run --config scripts/route_planning/pyatka_full_5m.json --output results/pyatka-full-5m
```

The configuration includes the time-only A* reference. Its route is selected
by travel time and then evaluated with the same simulator as the other
methods. The trajectory continues to the nominal target centre, and success
is measured against the actual simulated position at the route end. The
`--method` option can run a subset of methods in a separate output directory.

The summary compares A* with complete-route evaluation, A* with prefix
simulation, and EMOA* with complete-route evaluation. The search uses 512
shared draws and the exact one-sided 95% binomial lower bound against the
90% success threshold. Selected routes are independently evaluated with
4096 fresh draws. These draws use the per-attempt uncertainty recorded on
the planning draws, so the correction queries stay fixed across validation
trials. The lower bound on the search draws serves as a selection score.
The independent lower bound determines whether the selected route is
confirmed. The original configuration gives each method five minutes per case, including the
evaluations during search. Raster preparation and independent evaluation are
outside that timer. Process RSS is sampled during search.

EMOA* scores navigation quality from RGB corner strength and grayscale texture.
The DEM supplies terrain clearance and VML geometry.

The reported probabilities describe a simulation. In particular, the wind
is the archived nominal field, the controller is horizontal and kinematic,
and the frozen VML model is experimentally transferred to Pyatka after
checking its marginal feature ranges. Unsupported correction attempts retain
the incoming estimate. The report also shows correction support on the
unconstrained fastest path, including cases without an admissible route.
Collision and corridor events do not change the agreed arrival score.
