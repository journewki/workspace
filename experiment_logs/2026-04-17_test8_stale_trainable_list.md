# Experiment Log: Test 8 `training_step` — Stale `trainable` List

**Date:** 2026-04-17 (session 7)
**Branch:** dit_training_real
**Test:** `python tests/SANA_Falqon/test_sana_falqon.py --device npu --tests training_step`
**Result:** FIXED — assertion `B matrices have non-zero gradients` now passes;
loss decreases 2.316 → 2.310 across two steps.

---

## The Problem

`run_falqon_training_step_test` asserted:
```python
has_grad = all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
assert has_grad, "B matrices should have gradients after backward"
```
This assertion failed even though `loss.backward()` ran without error. Prior
sessions' notes guessed this was about `pytorchsim_functional_mode` not writing
back Spike outputs — turned out to be a plain Python identity issue.

---

## Root Cause

The test captured `trainable` BEFORE the `.to(device)` move:

```python
model, converted = convert_to_falqon(model, target_modules, rank)
trainable = [p for p in model.parameters() if p.requires_grad]   # <-- CPU params
model = model.to(device)                                           # <-- new NPU params
optimizer = torch.optim.AdamW(trainable, lr=1e-3)                  # <-- optimizing stale CPU tensors
```

`nn.Module.to(device)` walks `_apply()` and — when moving across device types —
creates a NEW `torch.nn.Parameter` object for each parameter. The module
attribute (`module.B`) is reassigned to this new Parameter. The old CPU
Parameter object is still referenced by the `trainable` list, but it is no
longer part of the model graph.

Consequences:
1. `loss.backward()` populates grads on the NEW NPU `module.B` parameters, not
   on the stale CPU ones in `trainable`.
2. `optimizer.step()` updates the stale CPU parameters — harmless but useless.
3. The assertion checks `p.grad` on the stale params → all `None` → fails.

---

## Confirmation

`debug_test8_identity.py`:
```
Pre-.to device: cpu  id=139822830547120
Pre module.B  : cpu  id=139822830547120    # same object pre-move
Post-.to device: npu:0  id=139822831289744
Post module.B  : npu:0  id=139822831289744 # different id
Same trainable object pre vs post? False
Stale 'trainable[0]' is same as current module.B? False
```

`debug_test8_probe.py` (walks `model.modules()` after the move) showed all 16
B params DO get correct non-zero gradients on NPU — ruling out any backend
issue.

---

## Fix

`tests/SANA_Falqon/test_sana_falqon.py::run_falqon_training_step_test`,
re-order so `.to(device)` happens before capturing `trainable`:

```python
model = model.to(device)

trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-3)
```

`run_falqon_flow_matching_test` (Test 9) already did this in the correct
order, so it was unaffected.

---

## Result After Fix

```
All B matrices have non-zero gradients: True
All B matrices zeroed after fusion: True
Loss change: 2.316327 -> 2.309925
FALQON Training Step test done.
ALL SELECTED TESTS PASSED
```

---

## Takeaway

When moving a model between devices, any reference captured from
`model.parameters()` or `module.param` beforehand becomes stale. Capture
trainable params after `.to(device)` — or after any `_apply`-based transform
(`.half()`, `.float()`, `.bfloat16()`, custom dtype casts). Same applies to
optimizer construction.
