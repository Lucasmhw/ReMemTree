# Read-only path mapping after downloading server results

Server artifacts may contain absolute Linux paths, such as `/root/autodl-tmp/ReMemTree/results/.../checkpoint.pt`. After downloading complete results to Windows, retain those provenance paths. Directly rewriting `metrics.json`, checkpoint descriptors, or reload records would change their hashes and source evidence.

`verify_artifacts.py` supports explicit, optional path-prefix mappings. Mapping changes where the auditor reads checkpoints and source CSVs; it does not rewrite those input artifacts. Checkpoint SHA256, source CSV SHA256, original test labels, dates, prediction metrics, and independent reload evidence are still verified under the original rules. Audit reports record the original path, the actual read location, and the mapping prefix used. **The CLI writes `artifact_verification.json` in the results root and can overwrite an existing report. Do not run that CLI directly on a sealed phase 2 or phase 3 archive whose completion record binds the report hash.**

## Recommended Windows workflow

For the CLI commands below, first make a working copy of the downloaded archive and point mappings to that copy. Preserve the sealed original unchanged. Create `artifact-path-map.json` locally and replace the destination directories below with the actual working-copy locations. Using `/` in JSON avoids backslash escaping.

```json
{
  "/root/autodl-tmp/ReMemTree": "C:/Users/homa0245/Documents/Research/ReMemTree",
  "data": "C:/Users/homa0245/Documents/Research/ReMemTree/data"
}
```

The first mapping handles absolute server paths; the second handles a data directory recorded as the relative path `data`. The second can be omitted when running from a complete local repository root where relative data paths already resolve correctly.

```powershell
python scripts/verify_artifacts.py --results results --path-map-file artifact-path-map.json
```

To let existing summary scripts inherit the same mapping, set the environment variable in the current terminal:

```powershell
$env:REMEMTREE_ARTIFACT_PATH_MAP = Get-Content -LiteralPath artifact-path-map.json -Raw
python scripts/verify_artifacts.py --results results
python scripts/summarize_results.py --results results --output reports/copied_audit
Remove-Item Env:REMEMTREE_ARTIFACT_PATH_MAP
```

These commands write the usual audit/summary reports in the working copy; an existing `artifact_verification.json` can be replaced. They do not rewrite source metrics JSON, models, CSVs, or prediction arrays, but replacing a report can invalidate a sealed completion record's hash binding. Do not omit `data/`: once any nonempty mapping is enabled, the source CSV must exist and pass both hash and label checks. Missing data causes an error rather than a fallback to verifying prediction files alone.

Linux can use the same environment variable, for example `export REMEMTREE_ARTIFACT_PATH_MAP='{"/old/repo":"/new/repo"}'`. The CLI also accepts JSON directly through `--path-map`; `--path-map-file` is less sensitive to terminal quoting rules. These two CLI options are mutually exclusive, and an explicit CLI mapping takes precedence over the environment variable.

## Exact matching rules

- Matching uses complete path components: `/server/repo` does not match `/server/repository`.
- The longest matching prefix wins. For example, `/server/repo/data` can be mapped separately to another data disk.
- Absolute Linux paths are parsed as POSIX paths, including when auditing on Windows; they are not first mistaken for paths rooted on the current Windows drive.
- Absolute Windows drive/UNC source paths use Windows syntax with case-insensitive prefix comparison; absolute POSIX paths are case-sensitive. Relative source prefixes are case-sensitive and support both `/` and `\` separators.
- Destinations must be absolute paths on the auditing machine. The tool does not search basenames, scan other model directories automatically, or infer the old working directory.
- Duplicate or ambiguous prefixes, parent-directory traversal, and symbolic-link escapes from an explicit destination prefix are rejected. Add a more specific explicit mapping for externally stored data or weights.
- Configuration and provenance strings in original JSON are still checked as recorded. Mapping does not disguise different tasks or checkpoints as the same task.

Without a mapping, behavior is unchanged: unavailable checkpoints still cause errors, and older audits lacking source CSVs explicitly record `source_targets_verified=false`. Enabling mapping strengthens the source-CSV existence requirement. An empty environment variable or an explicit empty JSON object `{}` disables mapping.

Python callers can also pass `verify_evaluation(..., path_map={"/old/root": "/new/root"})`. Omitting `path_map` automatically uses the environment variable, so `summarize_results.py` needs no changes. Reports store relocated read locations in `path_resolution`; `metrics_sha256` always refers to the original metrics file.

For a sealed original archive, call the read-only `verify_evaluation` API on each evaluation record and retain its returned audit findings in a new, separate report outside the sealed artifact tree. Preserve and check the original completion records and their report hashes as well. This is the appropriate way to verify relocated original evidence without replacing hash-bound reports. Path mapping does not itself make every command read-only: check each command's output behavior before applying it to sealed evidence.

This is migration support for auditing, not a path-rewriting mechanism for continuing training or rerunning the original server jobs. Executors, training configurations, protocol selection, and original records are not changed by mappings.
