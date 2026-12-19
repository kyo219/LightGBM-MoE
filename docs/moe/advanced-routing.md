# Expert Choice routing

The default `mixture_routing_mode="token_choice"` computes responsibilities independently for each training row. With `"expert_choice"`, each expert ranks training rows after warmup. Prediction still uses the fitted gate.

```python
params = {
    "boosting": "mixture",
    "objective": "regression",
    "mixture_routing_mode": "expert_choice",
    "mixture_expert_capacity_factor": 1.0,
    "mixture_expert_choice_score": "combined",
    "mixture_expert_choice_hard": False,
}
```

- `combined` adds the bias-free log gate prior to the expert's log likelihood or scaled negative loss. `gate` and `loss` use just the corresponding term.
- Each expert selects up to approximately `N × capacity_factor / K` rows. Zero-weight rows are excluded from ranking. Ties are broken by row index. Selections can overlap and some rows can have no selections.
- In soft mode a selected expert receives a `log(K)` score bonus before softmax. In hard mode only selected experts share the responsibility for a covered row. Uncovered rows keep the unconstrained softmax in both modes.
- `mixture_hard_m_step` separately controls which rows enter expert split search. Equal selection capacity does not imply equal final load.

Check the validation error and per-expert usage against Token Choice before adopting this experimental option.
