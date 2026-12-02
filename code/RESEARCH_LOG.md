# Research Log

## 2026-12-02 — HCLT pilot: structural collapse in SPFlow 1.1.0

**Experiment.** `code/pc/14_spflow_hclt_pilot.ipynb` learned a categorical HCLT structure from 30,000 complete training rows and fitted its parameters on 100,000 training rows, including incomplete records. The model used eight hidden states, one tree, `init='random'`, the established chronological split, and the saved 30% characteristic-level masks. Results are in `outputs/pc_hclt_pilot/metrics.json` and the associated training and query-score files.

**Observed result.** Test conditional NLL was 1.609554 nats per artificially hidden characteristic for this PC, versus 1.609573 for the factorized categorical model fitted on the same pilot rows. The saved full-data MADE reference scored 1.132445 on the same test queries, but used a larger training set. On complete test rows, full-vector NLL was 1.608823 for the PC and 1.608684 for the pilot factorized model. Validation results showed the same near-factorized behavior. The PC had 2,160 trainable parameters. Its all-missing log probability was approximately zero, so normalization passed; that check did not establish that the circuit represented cross-characteristic dependence.

**Root cause.** In the installed SPFlow 1.1.0 HCLT builder, `init='random'` makes each child transition call `Sum(inputs=child_sub)` without weights or an explicit output-channel count. `Sum` defaults to one output channel. `ElementwiseProduct` broadcasts that one-channel child message across the parent's eight hidden-state channels. Consequently, the child message does not depend on the parent state; the learned tree edges do not transmit dependence. Recursively, the resulting distribution is effectively a product of univariate mixtures, despite having a Chow–Liu edge list. The observed parameter count is consistent with 45 categorical emissions of shape 8-by-5 and 45 eight-weight sums: 45(8·5)+45·8=2,160. This is an implementation diagnosis, not evidence that a correctly constructed HCLT fails on these data.

The relevant library sources are the [SPFlow HCLT builder](https://spflow.github.io/_modules/spflow/zoo/hclt/learn.html), the [`Sum` default of one output channel](https://spflow.github.io/api/sums.html), and the [`ElementwiseProduct` channel-broadcasting rule](https://spflow.github.io/api/products.html).

**Implications for the final report.** Report this run as a failed architecture check, not as a valid HCLT-versus-MADE comparison. State that the pilot exposed a mismatch between the intended hidden-state transition and the circuit actually built under `init='random'`. Avoid attributing its near-uniform NLL to the financial data or to a general weakness of probabilistic circuits.

**Next validation before a full refit.** Build child-to-parent transitions with eight output channels and randomized normalized weights in project code, without editing the installed package. Verify output-channel shapes, normalization, and nonzero modeled dependence on a small correlated categorical example. Then refit and compare factorized, corrected HCLT, and MADE using aligned rows and artificial masks. The existing value-dependence inspection (`outputs/eda/08_value_dependencies/`) provides prespecified strong pairs for a further check, but empirical pairwise MI must be computed on a population comparable to the model's evaluation population.

## 2026-12-02 — Ordinary Chow–Liu tree: pairwise-available training protocol

**Decision.** Use all training-period rows where each characteristic pair is jointly observed to estimate that pair's 5-by-5 contingency table and mutual information. Select a maximum-weight spanning tree from those training-only MI estimates. Root the tree at `ME`, which is always observed. Estimate the root marginal on every training row where `ME` is observed and each edge conditional table on rows where its parent and child are both observed. Use an additive pseudocount of 0.5 for joint cells so unseen combinations do not give infinite held-out NLL. This is a normalized pairwise plug-in tree; the varying pairwise observation populations mean it is not an observed-data MLE for a single joint model.

**Implementation.** `code/pc/15_chow_liu_tree.ipynb` and `code/src/chow_liu.py` implement the 45-variable, five-category tree without hidden states or new packages. Upward message passing exactly marginalizes natural gaps and artificially hidden values. The notebook reuses the existing chronological split and saved 30% masks, checks normalization and full-vector factorization, compares the tree with an independent categorical fit on the same training rows, and aligns conditional scores with the saved MADE query rows. It saves edges, probability tables, per-query and quarterly scores, and overall metrics under `outputs/chow_liu_tree/` when run. The notebook was run on the project data; the test conditional NLL was 1.229366 nats per artificially hidden characteristic, compared with 1.609542 for the matched factorized baseline and 1.132445 for MADE. All 44 tree edges were learned, and the tree improved on the factorized baseline in every test quarter. Results are in `outputs/chow_liu_tree/`.

**Final-report interpretation.** This ordinary tree is a transparent structure-learning baseline between the factorized categorical model and a correctly constructed latent-state PC. Pairwise-available training uses more observed information than complete-case fitting, while exact conditional inference permits a matched query evaluation. Because missingness may be selective and temporal dependence may change, its performance on artificial masking does not validate recovery of naturally missing firm characteristics.


## 2026-12-02 — Corrected HCLT construction and capacity tuning

**Architecture repair.** `code/src/pc_hclt_corrected.py` explicitly builds
child-to-parent hidden-state transitions with a K-by-K weight matrix, avoiding
the one-channel collapse in the SPFlow 1.1.0 random-initialization builder.
The corrected `code/pc/16_hclt_corrected_pilot.ipynb` used one training-only
Chow–Liu structure learned from 30,000 complete rows, K=8 latent states, and
100,000 training rows for observed-data likelihood fitting. Checks covered
44 transitions, 4,624 trainable parameter entries, normalization, and a
nonzero synthetic pair dependence. Natural missing categories were exactly
marginalized. The model-implied Q–A2ME mutual information after fitting was
0.469269 nats. Validation and test 30%-mask conditional NLLs were 1.203139
and 1.197348; the best checkpoint reached the 15-epoch cap. This repaired
pilot demonstrated that the earlier near-factorized score was an architecture
failure, not a lack of learnable feature dependence.

**First capacity sweep.** `code/pc/17_hclt_tuning.ipynb` fixed the tree, the
100,000 fit rows, and saved validation masks while comparing K=1,4,8,16 for
up to 35 epochs. Full-validation conditional NLLs were 1.609593, 1.224387,
1.143705, and 1.115054 respectively. K=1 behaved as a factorized control;
K=16 was best among the tested capacities, but all K>1 runs had their best
checkpoint at the epoch cap. Only validation data selected K.

**Extended capacity sweep.** `code/pc/17_1_hclt_tuning_extended.ipynb`
compared K=8,16,32 for up to 80 epochs on the same pilot sample and tree.
Full-validation conditional NLLs were 1.131263, 1.097585, and 1.064769.
K=32 was selected, with a validation observed-data NLL of 1.201173 and
52,288 trainable parameter entries. Its best checkpoint was again at the
epoch cap, although late-epoch improvements had become small. The model
selection did not use test rows. Detailed histories and the selected pilot
checkpoint are in `outputs/pc_hclt_tuning_extended/`.

**Full-data fit and aligned comparison.** `code/pc/18_hclt_full.ipynb`
read K=32 from the extended sweep and fitted the single-tree HCLT on all
621,148 training records, including incomplete ones. It selected the
checkpoint on fixed validation artificial-mask queries. On the same 95,346
test queries with 30% of originally known characteristics hidden, conditional
NLL per hidden characteristic was 1.082081 for HCLT, 1.132445 for MADE,
1.229366 for the ordinary Chow–Liu Tree, and 1.609542 for the factorized
categorical model. HCLT beat MADE on 54,266 test queries (56.9%) and in
all 23 test-quarter means. On complete test records, its full-vector NLL
was 1.233088, versus 1.310095 for identity-order MADE. Its all-row
observed-data NLL was 1.202048, versus 1.280209 for MADE. The model-implied
Q–A2ME mutual information was 1.426336 nats. Results, the fixed tree,
query scores, and a reloadable checkpoint are in `outputs/pc_hclt_full/`.

**Limits.** The full HCLT checkpoint was best at the 40-epoch cap; validation
conditional NLL was still improving slightly. Its conditional NLL rose from
1.056369 on validation to 1.082081 on test. The earlier project pilots had
already exposed the test period, so this is an exploratory out-of-time
comparison rather than a pristine untouched final holdout. The ordinary
tree used pairwise-available rows for structure and parameter estimates,
whereas HCLT learned its structure on complete cases; differences are not
solely attributable to latent states. All reported conditional scores target
artificially hidden, originally observed values; they do not validate
recovery of naturally missing financial characteristics. PC query timing
was recorded for batched likelihood passes, without a matched MADE timing
benchmark.

## 2026-12-02 — RCV1-v2 topic-label benchmark added

The RCV1-v2 `target` matrix from scikit-learn contains 804,414 articles by
103 binary topic labels, with 2,606,875 positive entries (3.1463%). Article
IDs and ordered topic names were preserved; no text features were retained.
The project uses a seeded random 75/10/15 article split with 603,310 train,
80,441 validation, and 120,663 test rows. This differs from the source's
original chronological train/test split and is an i.i.d. benchmark protocol,
not a temporal generalization test. There are no missing or globally constant
topic columns. The GMIL topic has five positives, all in training under this
fixed split, so it is constant zero in validation and test. Marginals and
training-only pairwise phi correlations and mutual information are saved in
`data1/`. The new `code/src/benchmark_data.py` loader exposes RCV1 and the
existing Retail benchmark; model implementations were not changed. RCV1
is stored in `data1/`.
