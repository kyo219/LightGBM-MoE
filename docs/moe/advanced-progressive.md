# Gate temperature annealing

EvoMoE has been retired. See the [migration guide](migration.md).

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `mixture_gate_temperature_init` | float | 1.0 | >0.0 | Initial softmax temperature. High (2.0-3.0) = near-uniform routing for exploration. |
| `mixture_gate_temperature_final` | float | 1.0 | >0.0 | Final temperature. Low (0.3-1.0) = sharp routing for exploitation. |

Decays exponentially: `T(t) = T_init * (T_final/T_init)^(t/max(1,T_total-1))`. When `init == final == 1.0` (default), no annealing occurs.
