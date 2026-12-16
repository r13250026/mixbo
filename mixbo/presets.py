"""Presets = the *algorithmic components* of a published method.  Shared experiment settings
(n_init, budget, acq_evals, TR hyper-parameters) always come from ExperimentConfig, never from a preset."""

PRESETS = {
    "Casmo":  dict(algorithm="ModularBO", surrogate="GP(TO)",   acq="EI", optimizer="HC", tr_native=True),
    "BODi":   dict(algorithm="ModularBO", surrogate="GP(Dict)", acq="EI", optimizer="HC", tr_native=False),
    "CoCaBO": dict(algorithm="CoCaBO",    surrogate="GP(O)",    acq="EI", optimizer=None, tr_native=False),
}
