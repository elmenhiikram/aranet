# ARANet reproduction planning

This is a local planning package. No GitHub resources have been created. The workspace contained only `paper_INS_P.pdf`, with no Git metadata, Python project, or GitHub configuration. Existing issues, permissions, labels, milestones and usernames could not be checked.

## Contents

- `issues.json` contains 30 proposed issues, five milestones, labels, priorities, owners and dependency IDs.
- `issues/` contains one English Markdown issue per ID.
- Owners are role names. No GitHub usernames have been assumed.

## Milestones

| Milestone | Issue IDs |
| --- | --- |
| Project Setup and Architecture | A01–A08, B01 |
| Training Pipeline | B02–B06, C01 |
| Gaussian Denoising Reproduction | B07, C02–C05 |
| HQS and Advanced Restoration | D01–D07 |
| Final Evaluation and Documentation | C06–C07, D08 |

Member 1 owns A01–A08. Member 2 owns B01–B07. Member 3 owns C01–C07. Member 4 owns D01–D08. Suggested file paths are proposals and must be reconciled with the actual repository before import.

## Scientific basis

Source is the supplied article by Hafsi, Ignammas and Ghazdali, *Hybrid channel-frequency attention and grouped residual learning for efficient image restoration*, Information Sciences 754, 123741, DOI 10.1016/j.ins.2026.123741. Sections 4 and 5 describe the architecture and experiments.

Section 5.1 specifies 400 BSD, 4744 Waterloo, 900 DIV2K and 2750 Flickr2K images, non-overlapping 480×480 tiles, random 30×30 patches, horizontal and vertical flips and 90° rotations. Training uses only zero-mean iid AWGN with sigma uniform in [0,75], a concatenated noise map, L1, Adam, initial learning rate 1e-4 and batch size 64. A single checkpoint is reused for real denoising, deblurring and SISR without task-specific fine-tuning.

Section 4 places CSA and FSA at the bottleneck, uses a 7×7 spatial gate in CSA, Fourier magnitude processing in FSA, grouped residual blocks and depthwise separable convolutions. Section 3 gives the HQS updates. Widths, group counts, exact attention operations, noise normalization and clipping, optimizer defaults beyond those stated, training duration, schedules, padding and HQS schedules require team decisions. Record these as implementation choices. The article describes SISR using both classical degradation and an IBP expression in section 5.4. Record the chosen consistent solver and any deviations.

Table 1 reports denoising results at sigma 25 and 50. Section 5.2 also mentions 15 and 30 for grayscale. Table 2 covers OPPO_R11 and SIDD, Table 3 known-kernel deblurring, Table 4 SISR examples, Table 5 ablations and Table 6 efficiency. Published values are reference targets, not measured results. Access to paired datasets, exact test images, kernels, hardware and an original checkpoint may limit exact reproduction. Section 5.1 does not provide an original checkpoint.

## GitHub import procedure

1. Work in the actual cloned repository. Inspect `git status --short --branch`, `git remote -v`, `gh auth status` and `gh repo view --json nameWithOwner,defaultBranchRef,viewerPermission`. Confirm the intended repository and branch. Check write permissions for issues and milestones.
2. Inspect `gh label list --limit 200`, `gh api --paginate 'repos/{owner}/{repo}/milestones?state=all&per_page=100'` and `gh issue list --state all --limit 1000`. For large repositories paginate the REST API as well. Reconcile matching open and closed issues by scope, not only title. Reuse existing items where appropriate.
3. Create only missing labels from the manifest and missing milestones using `gh api` on `repos/{owner}/{repo}/milestones`. Verify names before creating. The requested `bug` and `enhancement` labels are not applied without a corresponding issue.
4. Create each missing issue with `gh issue create --title <title> --body-file <file> --label <label> --milestone <name>`. Supply an assignee only after verifying the member's GitHub username and eligibility. Record the returned issue number and URL against the planning ID. Store priority in the body as supplied, or map it to an existing project priority field.
5. Once all numbers are known, replace planning IDs in dependency sections with `#<number>` using `gh issue edit`. Where supported, add native dependencies using the GitHub issue dependencies API and the blocking issue's database ID. Keep textual references as a fallback. Check existing relationships first.
6. If a GitHub Project is available, add the issues to the intended project and set its existing status and priority fields. A repository milestone alone does not create a Project board. Verify issue counts, links and ownership after import.

The dependency graph was checked locally for unknown IDs and cycles. No source code was changed.
