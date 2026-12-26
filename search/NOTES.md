# CrestSearch: alignment and profile layer

This file covers `align_sw.cpp` and `profile.cpp`. Constants are named as in the code.

## Scoring a candidate (`score_chunk_candidates`)

Every bit score is charged `log2(tlen / avg_tlen)`, where `avg_tlen` is the mean length of the
database. The E-value is then `n_seqs * K * m * tlen * exp(-lambda * S)`: a long target pays for
its extra chance alignments and a short domain gains. The raw filter, the corrected score, the
Forward score and the profile-profile score all use this charge, so scores compare across stages.

1. A 16-lane striped Smith-Waterman pass scores every candidate. Hits whose raw E-value passes
   the report limit go on, at most the best 4500 per query and chunk (`kMaxAdjusted`).
2. A second pass finds the start cell. The composition correction then uses only the aligned
   region. It takes the lower of two scores:
   - lambda scaling: lambda is solved again for the aligned target composition, with 100
     background pseudocounts (`kCompPseudo`);
   - null-2: the log-odds of the target residues under the mean composition of the query columns.
     The first 9.5 nats are free (`kNull2Threshold`), so a normal globular domain pays nothing.
3. In the last iteration, the best 1200 hits per query and chunk get a local Forward score
   (`kMaxForward`). With 1000 candidates or fewer, only the best third gets one, and at least 220
   hits. The final bit score is 60% Forward and 40% corrected Smith-Waterman.

The 100 pseudocounts favor sensitivity over trap rejection. On synthetic proteins (40 seeds), 32
of 24000 biased traps passed E = 1e-2, against 1 with 12 pseudocounts.

The Forward score is the lowest of these values:

- Forward times the lambda ratio (local lambda over profile lambda, at most 1);
- Forward minus the larger of the full Smith-Waterman bias and the null-2 bias;
- the corrected Smith-Waterman score, when the lambda ratio is below 0.75 (`kFwdMultiRatio`).

The last rule is for biased repeats. Forward adds up all copies of a repeat, but the bias
estimate describes one copy. Without the rule, five biased copies outscore a true homolog.
A true multi-domain homolog with a ratio below 0.75 loses its multi-domain gain and keeps its
corrected Smith-Waterman score.

## Building a profile (`build_next_profile`)

Selection takes hits in order of E-value and keeps at most 600 rows. A hit is dropped if:

- its E-value is above 0.05 (the caller sets a lower limit), or its bias is more than 25% of its bit score;
- it repeats the query (98% identity) or an accepted row (90%);
- all its columns already have enough rows: 15 for E > 5e-3, 40 for E > 1e-3, 120 for
  E > 1e-4, otherwise 250. This leaves room in the row budget for a sparse domain next to a crowded one.

Two rows are neighbors if they share at least 15 residue columns at 62% identity or more. Each
row counts as one over the size of its neighborhood. The effective number `M_eff` of a column is
the sum over rows with a residue there, averaged over 10 columns on each side. It stays between 1
and 200 and never exceeds the number of rows that cover the column.

Residue frequencies use position-based weights times a confidence weight, `1 / (1 + E / 5e-4)`.
They are mixed with BLOSUM62 pseudocounts of weight 12. The data weight is `M_eff - 1` up to 8 and
grows as a logarithm with slope 3 after that (`data_weight`): 18.4 at `M_eff` 40 and 21.6 at 100,
which is 64% observed signal. This limits drift but does not remove it: 150 rows at 75% identity
to the query still cost a remote target about 40% of its bits.

Flanks of an alignment must gain more than a fixed cost per column to enter the profile. The cost
is 0.7 units up to 300,000 database sequences (`kTrimTaxSmall`), which keeps the weak flanks of
remote domains, and 1.1 above that (`kTrimTaxLarge`), where over-extension is the larger risk.

## Profile against profile (`rescore_profile_profile`)

The best 250 hits per query (all-vs-all) or 300 (separate database) are rescored if at least one
side has a profile.

- The cell score is the log-odds that both columns emit the same residue (Soding 2005):
  `log(sum f_q * f_t / background)`. It is in nats by construction. No scale is estimated from the
  score matrix, where the homologous diagonal would distort it.
- Half of the bias of each column is subtracted. The bias is the same log-odds against the mean
  composition of the other protein.
- A box correction removes shared composition of the aligned region that the column biases missed.
- `fast_logf` uses a degree-4 polynomial. Its error is below 1e-4; degree 2 reaches only 3e-3.
- The weight of the result goes from 0.35 to 0.90 with the `M_eff` of both aligned regions.
  Rescoring only raises a score.

## Hit graph (all-vs-all searches only)

These steps run when queries and targets are the same set.

1. `symmetrize_hits`: a pair gets its stronger score plus 12% of the weaker one. A hit of 20 bits
   or more that exists in one direction only is copied to the other with 95% of its bits. The two
   directions are charged for different target lengths, so the reverse score is converted first.
2. `diffuse_hits`: ranking by diffusion (Weston et al. 2004) in three hops with decay 0.70. Edges
   need E <= 2e-2, at most 60 per protein, and the 160 most active proteins pass score on in each
   hop. An inflow `x` becomes `20 + 20 * log(1 + 25 * x)` bits. A path passes a protein only if the incoming and outgoing alignments
   share 35% of the shorter one, and only the shared part moves on. A two-domain protein thus does
   not connect its two families.

After these steps, scores rank hits but E-values are no longer calibrated: a propagated score of 50
bits is not the evidence of a 50-bit alignment. A new hit needs a target name, which comes from the
hit lists, so a protein that no query found is not added.

## Tests

```bash
g++ -Wall -Wextra -std=c++23 -fopenmp -O3 -march=native -Isearch/src \
    tests/test_part2.cpp search/src/align_sw.cpp search/src/profile.cpp -o /tmp/test_cs_p2
/tmp/test_cs_p2
```

The tests use synthetic proteins with fixed seeds. They do not measure benchmark quality.
