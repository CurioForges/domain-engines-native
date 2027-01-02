# Issue #13 — HTDemucs model asset

Construction baseline: e4f0794eddbf5c19f326b102ce6e67c3e9bc0f11.
Work order: https://github.com/CurioForges/domain-engines-native/issues/13

Status: draft; implementation and local verification pending.

Use the existing native audio.cpp backend, model-asset and resource lifecycle, public generic inference processor and official kernel binding. Confirm the exact weight version, native ABI and licenses; report actual supported modes and unsupported features. Acceptance is an actual Windows x64 independent Kernel 0.1.1 run with real audio/weights and formal C4 separation outputs, metadata, cancellation and resource lifetime, without duplicating upstream algorithm tests. No production change.

Final delivery must replace this status with actual implementation commit, environment, commands, results, unsupported/unexecuted items and evidence.
