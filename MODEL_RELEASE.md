# Verified model releases

Use `joseph_alpha.model_release` with a trusted publication receipt pinned to the
requested repository, tag, release ID and commit. Supply an authenticated transport
whose `inspect(repository, release_id)` returns the live release index and whose
`download(repository, release_id, name)` returns the asset bytes. Use a private
cache with sufficient space for the unpacked model.

```python
import json
from joseph_alpha.model_release import retrieve, load

root, lock = retrieve(receipt, transport, cache_path, variant="A")
with trusted_lock_path.open("x") as stream:
    json.dump({"lock": lock, "receipt": receipt}, stream)
# Later, with no transport, using the independently persisted pair
saved = json.loads(trusted_lock_path.read_text())
predict = load(root, saved["lock"], saved["receipt"])
scores = predict([1.0, 2.0])
```

The linear reference backend uses JSON weights. For Kronos pass
`kronos=Kronos(paths, factory)` to verification, retrieval and loading.
Map source, tokenizer, base, head and preprocessor to local files. The installed
offline factory receives their verified paths, the variant contract and manifest
component records (revision, config and SHA-256). It returns a callable for the
declared input dimensions. Bind the NPZ head and preprocessor to the same bytes
as model.npz and preprocessor_config.json. Package code is never imported from
a release. The factory and its installed dependencies are trusted by the caller.

For each prediction key, call
`select([(root, lock, receipt, event), ...], model_version=..., variant=..., decision_at=...)`.
Use independently verified event records with fit_id, variant, clock ("actual"),
input_available_at, generated_at and prediction_available_at. Use timezone-aware
timestamps. Keep the returned lock with that key. For rollback supply only the
prior pinned candidate and enforce the same time checks. Simulations are excluded.

## Method versions and walk-forward checkpoints

Schema v2 separates the reusable method from the optional weights of a particular
fit. Retrieve the method with its own verified receipt. A method alone supports
inspection and explicit reproduction. Attempting inference without the recorded
checkpoint fails. None of the following calls starts a refit.

```python
from joseph_alpha.model_release import retrieve_method, retrieve, load, select

folder, method_lock = retrieve_method(method_receipt, transport, cache_path)
method = (folder, method_lock, method_receipt)
root, lock = retrieve(checkpoint_receipt, transport, cache_path,
                      variant="A", method=method)
predict = load(root, lock, checkpoint_receipt, method=method)
chosen = select([(root, lock, checkpoint_receipt, event)], method=method,
                model_version="1.0.0", variant="A", arm="U", task="return",
                decision_at=decision_time)
```

Keep both locks and receipts outside the cache. Reuse the checkpoint identified
by the study key. Supply an actual event with matching fit_id, arm, task and
variant. Both releases must have been published by generation. The prediction
and decision must fall within the fit interval, including its start and excluding
its end. Include observation_at when available. Older inputs are permitted.
Select a prior correction by providing only its pinned candidate. Missing or
inconsistent lineage fails closed. Schema v1 loads still use the original API
and have no inferred method or schedule.

To reuse a monthly fit on another eligible observation, pass the caller-verified
study mapping as `event["assignment"]` alongside `event["product"]` and
`event["observation_at"]`. The mapping must identify that product, time, arm,
task, variant, study_id, run_id, method_sha256, fit_id and fit_sha256.
Verify the mapping against the trusted study before calling `select`. Selection
checks those identities and the prediction interval without rerunning training.
Without a mapping, a supplied observation must match the fit's recorded time.
