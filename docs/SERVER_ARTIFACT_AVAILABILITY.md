# Server artifact availability

The owner requested server storage cleanup on 2026-11-29. The cleanup removed
3,625 ILI runtime files (data copies, checkpoints, prediction arrays and detailed
run logs), totaling 130,612,522 logical bytes, and 490 empty directories.
It produced 16 separately named `*.storage-pruned.tar.gz` copies of mixed
archives. Every retained archive entry was checked against the original name,
type, link metadata and file bytes before the original server archive was removed.
Other dataset entries were preserved. Source files and compact experiment
summary/provenance remain.

The net decrease in file sizes, including archive replacements and their
sidecars, is 257,872,762 bytes (approximately 246 MiB). The simultaneous filesystem
free-space change was 69,844,992 bytes because other work was writing data during
the operation; it is not an isolated measurement of the cleanup's allocation
saving. See the [operation receipt](../reports/server_storage_cleanup.json).

The six principal original archives were verified against complete local copies
before cleanup; [the identities are retained](../reports/server_storage_offsite_verification.json).
The complete phase-five and phase-eight original archives also remain in private
GitHub draft-release storage. Cleanup did not rewrite those original identities.

Reduced server archives are not substitutes for the original complete study
archives. Their names, SHA-256 digests and `SERVER_STORAGE_PRUNING.json` manifests
are distinct. Original manifests embedded inside them provide provenance only;
their old full-file counts do not describe the reduced archive. Use an original
complete off-server archive when reproducing an entire historical study.
The standard full-study verifiers correctly reject incomplete server runs.
