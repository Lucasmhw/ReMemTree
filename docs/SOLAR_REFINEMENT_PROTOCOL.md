# Solar refinement against the frozen TSMixer comparator

Keep the complete 137-channel, 10-minute Solar data, original 70/10/20 split,
lookback 64 and single-vector t+4 target. Start each fine-tuning run from its
corresponding phase-nine validation-selected Spectrum checkpoint. Reference
weights, context transforms, EMA update rules and tree are fixed; the existing
encoder and readout remain trainable. Reset AdamW state for every run. The
reference is reused exactly, without fitting it again on sampled origins.

The earlier checkpoint selector was normalized by persistence, making the MAE
ratio the larger term on Solar. The new selector balances errors against the
three frozen TSMixer validation checkpoints after a known physical constraint:
solar power cannot be negative. In standardized coordinates the lower bound
is -training_mean/training_std, not zero. The projection replaces any lower
forecast by that bound. For any genuinely nonnegative target, this projection
cannot increase either absolute or squared error, point by point. It does
not prove superiority to another model. The same projection is reported for
TSMixer and the other frozen baseline forecasts, so its benefit is not credited
exclusively to our architecture.

The grid contains eight settings: learning rates 0.0001/0.0003; MSE/balanced
training loss; physical nonnegative projection enabled/disabled. Loss scaling
comes only from the training split, as in the parent trainer. The projection,
when enabled, is used both during training and inference. Targets are untouched.
Every candidate can retain its initial parent weights at step zero.

Screen on 25% of training label origins, using eight stratified continuous
blocks, 256 new optimizer steps, batch 64, and validation every 64 steps.
Historical input and memory timelines remain complete; this is cheaper
fine-tuning of an already trained model, not training from only 25% of the data.
Promote the best two distinct (loss, projection) families by validation minimax
score. Fine-tune both from the original first-seed parent on all origins for
1,200 steps, batch 256, validation every 100 steps. Choose one configuration,
then run it from the two other independently trained parent seeds with the
same budget. This gives 12 new runs. All choices, losses and checkpoints remain
available; the test is never used for promotion or stopping.

Save format-five checkpoints with parent hashes, full optimizer state, exact
source hashes, current validation scores, the output-bound flag and the data
scaler. Test all three selected seeds after fresh reload. Retain full,
reference and instant-memory interventions; additionally report an unprojected
full output. Compare every frozen baseline both as originally run and with the
same nonnegative projection. The pretrained parent and every baseline receive
the same test observations and labels. Different total tuning budgets remain
explicit, and the observed historical test is not independent confirmation.
