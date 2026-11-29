# Recent verified artifact deliveries

All releases below are drafts in the same private repository. Each receipt binds exact source, data, checkpoint, prediction and report bytes; local checks are separate post-delivery evidence.

| Study | Files | Archive bytes | SHA256 | Private release |
|---|---:|---:|---|---|
| CPU staged search | 2252 | 205753418 | `ed1e8689240d20bfbe72b59142cd3699bef2073d23b9395cb8b4db71bddc49ce` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-d4d50c908afbeec20710) |
| Original Solar | 847 | 1025902981 | `b6ad9740ab687fc8f827759e15199c4a005655863be4322409e3691533ff2bee` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-fdbe6f07816cddd2ced5) |
| Exchange reference refinement | 677 | 32160562 | `106311bb636fd82a0ce52281f60ff241cb7e3f56537c02cdcb7d26dc84a4c474` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-8bb71e48a772d3f37039) |
| Exchange readout objectives | 1048 | 81868979 | `4aa0a58ab5ab27ddcf7279444d9a4717efbf859dec208303bff290eeb30b4921` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-dc444aab65b834f1b6b5) |
| Exchange feedback variants | 931 | 111808080 | `36829fc25d6ec4a196ced57ec490193110a208798a3a14424696d6c264a2d3ef` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-d88022d5a3731b48fe4c) |
| Solar physical-output refinement | 351 | 990657711 | `0f6bae1cd2657e12e55d416744ebf0cdf4bbea0c390d193c47e710e372547445` | [Draft](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-060c683ba7c2e9aebe2b) |

Use [the restoration guide](ARTIFACT_RESTORE_GUIDE.md) for commands and [the current results](CURRENT_RESULTS.md) for actual outcomes. Original source paths in historical plans are provenance; portable predictors/verifiers take an explicit local data directory.

- Original Solar: all 46 trainings and 24 test evaluations independently checked locally; first-seed fresh Windows predictions differ from the server by at most 5.33e-15.
- Exchange squared and robust readouts: all 831 seed/candidate artifacts and 18 tests checked locally; fresh prediction differences are at most 1.34e-15.
- Exchange innovation and signed feedback: all 672 seed/candidate artifacts and 21 tests checked locally; fresh prediction differences are at most 1.16e-14. Real-data future perturbations leave earlier forecasts unchanged.
- Solar refinement: all 351 archive files restored; twelve trainings, twelve new checkpoint tests and 36 derived comparator records checked locally. All twelve fresh Windows test predictions match the server within 1.03e-14; future perturbation checks pass.

The archives retain unsuccessful settings and interventions. Validation artifact counts are not fresh neural training counts. These are continued-development experiments on previously observed tests; exact artifact reproduction does not establish out-of-sample superiority or statistical significance.
