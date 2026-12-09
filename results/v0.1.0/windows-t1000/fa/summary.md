| arch | runs (device) | monitored steps | alarms | per 1k steps (95% CI) | windows with incident (95% CI) | would-halt | integrity violations / checked steps | checkpoints verified |
|---|---|---|---|---|---|---|---|---|
| convnet | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (25.6M elements recomputed) | 57/57 |
| gpt_adam999 | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_postln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_preln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| lstm | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| mlp | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (19.3M elements recomputed) | 57/57 |
| ALL | 18 (cpu, cuda) | 342,000 | 2 | 0.006 (0.001-0.021) | 2/342 (0.001-0.021) | 0 | 0 / 360,000 (167.7M elements recomputed) | 342/342 |
