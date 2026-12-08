# Third-Party Upstream Baseline Sources

This directory contains unmodified upstream source snapshots of open-source baseline systems vendored for faithful comparison against Crossfade (OSDI '27).

| Directory | Upstream Repository | Pinned Commit SHA | License | Usage |
| --- | --- | --- | --- | --- |
| `kvcached/` | `https://github.com/ovg-project/kvcached` | `2181476c16127c5e465c65a9cdcea04fccf73008` | Apache-2.0 (`kvcached/LICENSE`) | Compiled inside the existing Kairos container (`kvcached._C` / `kvcached.vmm_ops`) to provide Prism's native uniform 2 MiB `cuMemMap` GPU memory ballooning driver in `baselines/prism/`. |
| `tetriserve/` | `https://github.com/DiT-Serving/TetriServe` | `414ec2956c09466ccd7842fda9851511462bd42a` | MIT (`tetriserve/LICENSE`) | Pure-Python upstream `DynStepScheduler` (`dyn_slo_schedule_global_dp`) and `E2ECostEstimator` invoked directly in `baselines/tetriserve/`. |

> Note: Non-runtime assets (`.git`, demo videos/images, benchmark plots, and upstream test fixtures) were trimmed to keep repository and Kairos staging footprints small; all runtime source files, build scripts, and license notices are preserved verbatim.
