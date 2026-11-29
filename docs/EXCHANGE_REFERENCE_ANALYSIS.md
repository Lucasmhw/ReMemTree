# What caused the Exchange Rate improvement?

The frozen phase-ten result beats both historical and fresh DLinear on mean MSE
and MAE. A subsequent fixed-checkpoint diagnostic separates the input-bound
effect from reference fitting and memory correction. It does not change the
selected checkpoint or remove observations from the test.

| Variant | MSE | MAE |
|---|---:|---:|
| Repeat the last raw observation | 0.009243677 | 0.058801354 |
| Repeat the bounded current local coordinate | 0.008917007 | 0.058733721 |
| Fitted reference only | 0.008916876 | 0.058733120 |
| Complete model, three-seed mean | 0.008920543 | 0.058752588 |

The bounded rule uses the already-selected causal 64-step local coordinate
system, feature bound and radius projection. It uses no future information and
fits no additional parameters. It changes two of the 12,112 test input-target
cells, at two origins. All 12,112 target cells remain in every aggregate metric.
The difference between raw and bounded persistence explains almost all of the
reference-path MSE gain. Strong ridge shrinkage then makes only a small further
change; the largest fitted-reference versus bounded-rule prediction difference
is 0.00005664 in standardized units.

This supports a narrow robustness interpretation. It does not demonstrate that
new cross-currency dependencies or the memory mechanism caused the improvement.
The complete phase-ten model remains slightly worse than its reference-only
intervention. Later readout refinements must therefore keep this reference fixed
and demonstrate an additional reduction instead of redefining the comparator.

Reproduce the diagnostic after restoring the complete phase-ten archive:

```bash
python scripts/diagnose_exchange_bounded_reference.py --project . --data-root exchange_snapshot/data --output reports/exchange_reference_addendum_local.json
```

The original [machine-readable diagnostic](../reports/exchange_reference_addendum.json)
records input-defined strata, all counts, checkpoint/data hashes and the exact
source digest. This addendum is separate from the sealed original result archive.
