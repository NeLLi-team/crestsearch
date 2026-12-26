# CrestSearch: alignment and profile layer

This file covers `align_sw.cpp` and `profile.cpp`. Constants are named as in the code.

## Scoring a candidate (`score_chunk_candidates`)

1. A 16-lane striped Smith-Waterman pass scores every candidate. Hits whose raw E-value passes
   the report limit go on, at most the best 4500 per query and chunk (`kMaxAdjusted`).
2. A second pass finds the start cell. The composition correction then uses only the aligned
   region. It takes the lower of two scores:
   - lambda scaling: lambda is solved again for the aligned target composition, with 12
     background pseudocounts (`kCompPseudo`);
   - null-2: the log-odds of the target residues under the mean composition of the query columns.
3. In the last iteration, the best 1200 hits per query and chunk get a local Forward score
   (`kMaxForward`). The final bit score is 60% Forward and 40% corrected Smith-Waterman.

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

- its E-value is above 1e-2, or its bias is more than 25% of its bit score;
- it repeats the query (98% identity) or an accepted row (90%);
- all its columns already have enough rows: 25 for E > 2e-3, 120 for E > 1e-4, otherwise 250.
  This leaves room in the row budget for a sparse domain next to a crowded one.

Two rows are neighbors if they share at least 15 residue columns at 62% identity or more. Each
row counts as one over the size of its neighborhood. The effective number `M_eff` of a column is
the sum over rows with a residue there, averaged over 10 columns on each side. It stays between 1
and 200 and never exceeds the number of rows that cover the column.

Residue frequencies use position-based weights times a confidence weight, `1 / (1 + E / 5e-4)`.
They are mixed with BLOSUM62 pseudocounts: weight `M_eff - 1` for the data and 6 for the
pseudocounts.

## Profile against profile (`rescore_profile_profile`)

The best 250 hits per query are rescored when both sides have a profile.

- The cell score is the mean of the two expected scores of one column under the other column.
- Lambda comes from a histogram of the cell scores with 512 bins of 0.25 units.
- Averaged columns score on a narrower scale than the PSSM. Gap costs are multiplied by
  `kLambda / lambda`, so that they stay constant in nats.
- The score is scaled by the lambda ratio of the aligned box. If the box has no lambda, its
  excess mean score is subtracted instead.
- The result is blended with the sequence score. The profile-profile weight goes from 0.25 to
  0.75 with the `M_eff` of both aligned regions. If neither side has homologs, the sequence
  score stays.

## Tests

```bash
g++ -Wall -Wextra -std=c++23 -fopenmp -O3 -march=native -Isearch/src \
    tests/test_part2.cpp search/src/align_sw.cpp search/src/profile.cpp -o /tmp/test_cs_p2
/tmp/test_cs_p2
```

The tests use synthetic proteins with fixed seeds. They do not measure benchmark quality.
