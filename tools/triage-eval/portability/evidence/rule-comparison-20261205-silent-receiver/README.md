# Rule comparison on the silent fault, delivery measured

Online Boutique v0.10.2 in kind, deployment `frontend`, 2026-12-05. Manifests applied for the run are
in `manifests/` and were removed afterwards.

- current: `kube_deployment_status_replicas_unavailable{namespace="boutique"} > 0`, for 2m
- candidate: a blackbox HTTP probe on the frontend home page, `probe_success == 0`, for 1m. Nothing
  already in the cluster's Prometheus saw the silent fault, so the exporter was installed for the run.
  The alert carries `namespace: boutique` as a static rule label.

`comparison.json`: `bad_dependency_address` (critical) and `bad_image`. Verdict ship. The current rule
did not fire on the silent fault; the verdict only judges the candidate.

`comparison-roles-swapped.json`: the same two rules with the roles swapped, silent fault only. Verdict
block. Run to get a live verdict other than ship, not a configuration anyone asked for.

Reading the numbers: `seconds_to_alert` is the time of the 15 s poll that first saw the alert, an upper
bound. `seconds_to_delivery` is the receiver's receipt time. Their difference is not notification
latency, which is why delivery reads earlier than the alert in three of four readings. `on_time` is
judged on the alert.

Not measured here: a rule that fired and was not delivered, the revise and inconclusive verdicts, a
late alert, more than one injection per family.
