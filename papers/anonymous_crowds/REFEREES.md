# Referee rounds on the manuscript

Three simulated referees per round (Claude Opus 5.6, fresh for each round): A theory and statistics, B experiments and code, C literature
and clarity. Each grades the whole manuscript from 1 to 5; 5 means acceptance without required changes. This is not peer review.

**Round 1: A 4, B 3, C 4.** Required changes and what was done:
- The text said that the likelihood of the contrast is maximized over the steady density; the code did not do that, and the maximum gives a
  poor density (A). The estimator now takes the pace from the difference and the density from the sum of the two forecast errors. All
  experiments were repeated. The density is recovered at all lags for three million people, also at the short lag at which the old version failed (B).
- The failure of three counts with a wrong density depends on where the extra people are, and only the worst zone had been shown (B). New section,
  figure, and experiment with all zones; claims restricted.
- Wave pattern described wrongly (A, B, C); warning by the goodness of fit misreported (B, C); search limit quoted as an estimate (B); spread for one
  balanced crowd too low (B, now 200 repeats); share of recounted people listed as a result (B, C).
- Missing credit: Action Matching (A, C). Two citations said too much (C). Condition for the expected likelihood (A). Claims on hidden states limited to
  one crowd out of balance (A). Taxi experiments and estimator described completely (A, C).
- Proposition 3 now has a shorter proof without the assumption of a regular value.

**Round 2: A 4, B 4, C 4.** Referee A rewrote the joint fit from the text and obtained the same results to four digits. Required changes and what was done:
- The noise of the contrast assumed balance and made the pace up to 18% too low for short lags and strong imbalance, while the text said that no error
  was apparent (B). The noise is now computed from the counts for any crowd (Proposition 4 and equation for the variance extended), and all experiments
  with three counts were repeated.
- The recommendation to count after a door has been opened had not been tested (B). New experiment: works if half of the crowd is displaced, fails for the
  density, and at long lags for the pace, if the entire crowd is. Stated in the text and the conclusions.
- Two cited papers already estimate potential and diffusivity together, and one contains the case of two against three densities for a Gaussian (C, checked in
  the source). Credited, and the difference is stated. Claim on the dependence on the size of the crowd restricted (C).
- Zone of the extra people is weighted by the steady density; the free-density likelihood for three counts is not that of the library (A). Both stated.
- Small mismatches (B, C); the experiment on maximizing the contrast over the density was removed.
- Added: standard errors by simulation, which were realistic in five settings.

**Round 3: A 4, B 4, C 4.** No error in the theory, the code, or the main results. Required changes and what was done:
- An assumed density also matters if a broad part of the crowd is displaced, not only a small zone next to the center (B, C). Statements restricted, the
  recorded results reported, prediction and fits for 10% of the crowd left of the wall added.
- The free share covers people who are overlooked at random, not people who leave and are replaced (A, B). Claim restricted; new experiment on turnover.
- Standard errors had been tested with perfect counters only (A). The simulation now includes the fitted share, with two more
  settings: realistic, except that one of 40 fits ended at the search limit if 30% were overlooked, which is reported.
- "Close to balance" replaced by "in balance" for the statement on the information (A); one sentence after the variance formula restricted (A).
- The density is not recovered if counters overlook people unevenly (B); both numbers of modes given for the alternative (B); three rounding or selection
  mismatches (B).
- Credit: Li, Cheng, and Wong observe the same unlabeled particles; Hashimoto et al. already have results for three densities with known diffusivity (C, both
  checked in the sources). Three further papers cited.
- The dependence on lag and imbalance was rerun with 64 instead of 16 crowds per setting (B, optional): medians of the joint fit 0.98-1.02 for three
  million people (before: 0.97-1.04), 0.93-1.02 for 100,000 (before: 0.87-1.08).
- Added: comparison with a single Gaussian likelihood, which explains why the two errors of prediction are separated.

**Round 4: A 5, B 4, C 5.** One required change (B): the comparison with a single Gaussian likelihood used 60 modes only, and the conclusion drawn from it was
too general. Rerun with 60 and 120 modes, 24 crowds, and with a flat density that both describe exactly (Table 3). Out of balance and with 120 modes, the
single likelihood is as accurate as the joint fit; in balance it is biased low. Text rewritten accordingly. Optional suggestions that were followed:
- The statement on two counts is restricted to short lags in the abstract and in the caption of Figure 3 (A, C); "correct" steady density after the
  mode-wise variance (A); starting points described completely (A); search range for recorded data, parametric bootstrap, visibility of the hidden parts (A).
- Densities with structure finer than 60 modes tested (B); range for a flat density with 100,000 people added (B); bias "as large as" the noise at the
  critical size (B); the limit of the share is not a specific warning (B).
- Two further papers cited, "of the same order" for Li, Cheng, and Wong, pseudo-true value named, contribution (1) reworded, two DOIs printed (C).

**Round 5 (the referees of round 4 reviewed the revision): A 5, B 4, C 4.** Required changes, all in passages that were new:
- The explanation of the bias of the single Gaussian likelihood in balance named the bias in short panels, which has the opposite sign (C). Replaced by a
  short derivation: a free amplitude leads to two opposing parts. Checked by simulation (0.81 and 0.94 for independent modes with 60 and 120 free amplitudes).
- "Smaller bias in balance" had been tested at a lag of 1 only (B). Rows at a lag of 6 and for the 16-fold center at a lag of 1 added. On this occasion, it
  was found that the single likelihood can have two maxima; the search now has two starting points and converges fully. All 576 fits were repeated.
- The amplitude of the fine patterns was not stated, and stronger ones lead to larger errors with 60 modes (B). Both stated and tested.

**Round 6 (the same three referees, second revision, main.tex with md5 a258aac04494e1be803b46c16f347b5b): A 5, B 5, C 5.** No required changes. The text was
left as graded. Optional suggestions that remain open:
- Section 4.6, Resolution: the lowest value (0.74) is partly due to the free share, the median of which was at its limit of 0.5; with alpha = 1, the four
  medians were 0.91-0.99 according to A and C (not in the records). A share at the limit is thus a sign of too few modes (A, B, C).
- Section 4.5: numbers for the expected bias (0.81 and 0.96 at a lag of 1, 1.03 at a lag of 6; A), a fine pattern for the single likelihood (B), and a
  citation of Neyman and Scott 1948 (C). Appendix A: the dependence of the operator on the density is neglected (A).

# Figures

On 2026-12-24, after round 6, the author asked for better figures ("bland and uninformative"). All figures were redrawn (`drawings.py`) and reviewed by one
further instance of Claude Opus 5.6 as figure editor, who judged message, information, visual quality at printed size, agreement with the records, and access
(color vision deficiency, gray print). Grades from 1 to 5; a 5 means no required change.

- **Round 1 (old figures): set 2, single figures 2-3.** Mechanism, recovered density, and limits were not shown; colors changed their meaning; limits of the
  search looked like results; a colored table as Figure 5.
- **Round 2 (all redrawn, 12 instead of 7 figures): set 4, two figures 5, ten figures 4.** Two errors in the new drawings: one fit outside the axis in Figure 10, and a
  setting in Figure 11c that was never run (the same data drawn twice). Also units in Figure 3c, a label in Figure 2c, and captions that claimed too much.
- **Round 3: eleven figures 5, Figure 8 a 4.** Dashes for "too slow" were missing in the center cells, against the caption.
- **Round 4: all 12 figures and the set 5, no required changes.** Afterward, only the greens of Figure 10 were changed to the values that the reviewer had tested and
  recommended, and its caption names the sizes of the crowds.

The text that the three referees graded in round 6 was changed in the following places only: captions and references to figures; new sentences on the coverage of the
error bars, the scatter of single crowds in balance, the medians below half and above five times the critical size, the likelihood in Figure 2, the lower pace of larger crowds
in the introduction, and equation (4) in the corridor (0.2499); 17 instead of five paces in the corridor; Tables 4-6 in the appendix (Table 4 is new, the numbers were
in the old Figure 5). The three referees have not seen these changes.
