# Independent review of the language test data: protocol

**Purpose.** The examiner asked for independent review of the language data (evaluation report, correction 7). The student wrote all 137 order messages (61 English, 55 Nigerian Pidgin, 21 mixed), the misspelt copy, the 38 assistant questions, and the rule parser. That means the test set may share the author's phrasing and may not read like real Lagos messages. This review checks three things:

1. Are the Pidgin and mixed messages natural?
2. Are the gold labels correct?
3. Are the assistants' Pidgin answers understandable and correct?

**Reviewers.** Use one reviewer, or two if possible. Each reviewer must:

- be a native or fluent speaker of Nigerian Pidgin who lives, or has lived, in Lagos;
- not have written any of the messages;
- have no stake in the results.

Each reviewer states how independent they are on the *Reviewer* sheet. With two reviewers, they work separately and do not discuss their answers until both have finished.

**Materials.** `Pidgin_review_pack.xlsx` (built by `make_review_pack.py` from `data/nl_orders/` and `results/assistant/`) has these sheets:

- *Instructions*
- *Reviewer*
- *Orders - clean* (137 rows)
- *Orders - misspelt* (137 rows)
- *Assistant* (38 rows)

Reviewers edit only the yellow cells.

**Procedure.**

1. Send the workbook with a short cover note. Do not tell the reviewer the system's scores.
2. The reviewer fills in every yellow cell. This takes about 2–3 hours.
3. Collect the workbook. If there are two reviewers, collect both before comparing.

**Analysis** (to be added to `analysis_v2.py` as a separate, clearly labelled table):

- *Naturalness:* report the distribution of ratings, and the share of Pidgin and mixed messages rated 1–2.
- *Label agreement:* report the share of labels the reviewer judges correct. With two reviewers, also report Cohen's kappa between them.
- *Corrections:* correct any wrong labels. Then re-score the frontier model, the rules and the hybrid on (a) the corrected full set and (b) the messages rated 3 or more. Report these scores beside the original scores, without replacing them.
- *Assistant:* report the reviewer's correctness against the automatic and the student's reading, and the mean understandability of the Pidgin answers.

**Reporting.** The thesis (Section 5.4, limitation 5) and the paper's limitations section say that the review has not yet been done. When it is complete:

- replace that sentence with the result;
- acknowledge the reviewer, with their consent;
- archive the completed workbook in `results/language_review/`.

The review must not be described as done before it is.
