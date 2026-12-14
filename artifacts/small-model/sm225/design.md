# Six-bit Tiny states (SM225)

## Decision before scoring

The earlier state-format study (SM152, 8f4604c7) passed six-bit factors alone. It was four-bit shifts that broke Tiny's budget. Its long-card Curve uncertainty and the user's choice of eight-bit factors for Tiny (D-1124-05) still matter. Test a new pair with session inputs before considering any storage change. Historical mean bytes per state are 460.9 to 394.9 for cards and 469.2 to 401.4 for notes. These are estimates for the same architecture and historical mix. No model weight, layer or inference head is removed.

Use the preselected mixed-weight confirmation (SM223, rk2x, seed 2026) and recall-weighted two-head Tiny (SM217, thk2b) in both formats. Keep the Instant-Only logit weight at 0.68. Compare T24 (int8 factors) with F6 (int6 factors), rank 2 then 4 at 16 answers, shifts and weights int8 throughout. Use only 723 existing eligible users of the 732 pool. No training, confirmation tuning, new users, decisive set, donor or final-test access. No activation or export.

## Checks

Use the unmodified scorer (7b7a86c7ca6be9bbbdbb14e07ac55453dda4e090), already used for six-bit Small scoring (SM195 and SM205) and both frozen Tiny controls. Verify the clean tree, original public inputs, user file and master hashes in sm225_report.py. Reuse committed T24 metrics and locally preserved predictions, with no replay of the controls. The preflight identity comparison of T24 to itself on 723 users and 30,479,310 benchmark decisions reproduces both Instant rows within 0.0000005, fixed pair LogLoss 0.2769202252, no card flags. Require identical review IDs and labels across all four dumps, matched counts, finite values and dump error ≤0.000002. Stop on any gap. Maintain e2s-query, neighbour deletion and session features. Use query-time benchmark heads, not an app Curve simulation.

1. Per the state budget (D-1123-02), require every paired 95% upper limit ≤ +1% for each relevant head against the corresponding int8 Big. Use session Big two-head (SM187) and Instant-Only (SM188), 716 matched users. Retain the original references Big two-head (SM91s2 via SM213, 716) and Instant-Only (SM99 via SM188, 718) as separate checks. Test both heads of Tiny two-head and only Instant for Tiny Instant-Only. Use 100 × (sum of candidate losses / sum of reference losses − 1), paired whole-user percentile bootstrap, 2,000 draws, NumPy default_rng(0), four decimals. No pooling.
2. On all 723 users report changes from the same T24 checkpoints on each head and on paired Instant (logit clip 1e-7). Hold any measured regression for human review even if within the format budget. Check member four-grade and conditional query losses separately against their T24 equivalents, point guards +0.5% and +1%. These diagnostics do not replace the original stock guards. The pair is a binary benchmark comparison only. Member rows cover all query labels but saved pair predictions cover benchmark decisions only. No combined all-query grade claim.
3. Report all-scope losses on 128+ prior-answer cards against T24 from the scorer's buckets. Flag points above +0.5% or upper limits above +1%. Separately flag a share above 1% of benchmark cards with any absolute probability change above 0.10, per head or pair, using original public card IDs by review index in memory. This subset is distinct from the old long-card study. Warnings require review. No fresh cohort or raw records in public outputs.
4. Any budget or member guard miss is NO GO. Otherwise retain warnings or measured matched regressions as HOLD and a clean screen as REVIEW only. No automatic trade-off, exploration credit or change to Tiny defaults. All-query pair grade and full long-card safety remain open before any adoption.

## Cost

Estimate 40 GPU minutes for two 20-minute tickets from prior T24 timings, cap 60 including retries. No third variant. Stop at incomplete coverage or budget. Report model timing separately from queue occupancy. Preserve all prior evidence.

## Frozen preflight details

Before dispatch the three original codec check users passed CPU scoring on both checkpoints with F6. Each ticket first scores those same users, checks equal review, label and benchmark counts and strict absolute per-user benchmark LogLoss differences ≤0.00001 on both outputs, then reuses those rows in the full score. No discrete-codec exception. Stop for inspection on any mismatch or incomplete coverage. Reserve at most 2 minutes for the initial subset and 24 minutes for the rest per ticket plus overhead. Require operator review before any retry.

Also check the 0.68 pair against Instant-Only Big with session inputs (SM188) on the same 716 benchmark users, upper limit +1%. Preserve member grade guards against the original stock checkpoints at T24, labels-only Tiny (SM204) and curve-weighted Tiny (SM209). The historical REF grade checks remain distinct. All comparisons are screen evidence only.
