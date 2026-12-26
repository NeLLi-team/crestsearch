# CrestSearch

CrestSearch is a deterministic, multithreaded C++23/AVX2/OpenMP iterative profile and profile-profile protein homology search engine.

## Algorithm

CrestSearch combines five stages to balance twilight-zone sensitivity, repeat/bias suppression, and throughput across databases from thousands to tens of millions of proteins:

1. **Streaming I/O and composite soft-masking (`io_mask.cpp`)**: Targets stream in 256 MiB FASTA chunks (kept resident in RAM when the database fits in one chunk). Each sequence is soft-masked using low-entropy window masking (W = 12), long-window compositional bias masking (W = 30), and an AVX2-accelerated tandem repeat Markov model (W = 16). Soft-masked residues remain visible for alignment and trace recovery while preventing biased seeds and repeat-driven score inflation.
2. **Adaptive prefiltering (`prefilter.cpp`)**:
   - **Small-to-medium workloads** (`n_seqs <= 300,000` and `Q_aa * T_aa <= 1.2e13`): An exact 32-lane `uint8_t` AVX2 striped ungapped multi-segment Viterbi (MSV) scan evaluates all query-target pairs, eliminating seed-index loss on remote homologs.
   - **Large workloads**: Query-side neighborhood indexes over 3-mers (sensitive regime) or 14-alphabet spaced 5-mers (`pattern {0,1,2,4,6}` with `compact_index` software prefetching for `> 2M` target databases) generate diagonal hits, scored with bidirectional X-drop ungapped extension.
3. **Local-CBS striped Smith-Waterman and Forward rescoring (`align_sw.cpp`)**:
   - A 16-lane `int16_t` AVX2 striped Smith-Waterman pass filters candidates using per-target length normalization (`log2(tlen / avg_tlen)`), so raw, composition-corrected, Forward, and profile-profile scores share one consistent E-value scale.
   - A start-cell pass bounds the aligned segment, followed by local composition bias correction taking the stricter of aligned-region lambda re-estimation (`kCompPseudo = 100`) and mean-query null-2 log-odds (`kNull2Threshold = 9.5` nats free).
   - In the final iteration, top candidates receive an AVX2 local Forward score blended 60/40 with corrected Smith-Waterman, with a ratio guard (`kFwdMultiRatio = 0.75`) that prevents multi-copy biased repeats from outscoring true homologs. For multi-chunk databases, Forward runs once after streaming over the global top 1,000 hits per query.
4. **Anti-drift iterative PSSMs and profile-profile scoring (`profile.cpp`)**:
   - Selected alignments (up to 600 rows, redundancy-filtered at 98% query and 90% inter-row identity, per-column depth caps by E-value tier, adaptive flank trim tax `0.7` small / `1.1` large) are weighted by 62%-identity neighborhood clustering (`M_eff`), Henikoff position weights, and E-value confidence weights (`1 / (1 + E / 5e-4)`).
   - Smooth-capped effective data weight (`M_eff - 1` up to 8, then `8 + 3 * log1p(M_eff - 9)`) mixed with BLOSUM62 pseudocounts (`beta = 12`) limits profile drift on multi-million-sequence databases.
   - Top hits between enriched profiles are rescored with Soding co-emission log-odds (`log(sum f_q * f_t / BG)`, computed with an AVX2 degree-4 minimax `fast_logf`), subtracting half of each column's cross-composition bias plus an aligned-box bias correction.
5. **All-vs-all graph propagation and small-DB target-profile enrichment (`main.cpp`, `profile.cpp`)**:
   - When queries and targets match (all-vs-all), hits undergo length-consistent reciprocal symmetrization and 3-hop domain-safe diffusion (Weston RankProp, requiring 35% interval overlap through intermediate nodes so multi-domain proteins do not bridge unrelated families).
   - For resident non-all-vs-all databases (`<= 200,000` sequences), CrestSearch builds 2-iteration neighborhood profiles for top hit targets, runs reverse target-vs-query scoring with length normalization, performs strict domain-overlap propagation (`E <= 5e-3`), applies profile-profile rescoring, and runs a query-awakening feedback pass for queries whose confident neighborhood grew.

## Workflow

1. Build offline with `search/build.sh` (`g++ -O3 -std=c++23 -fopenmp -march=native`), producing `search/bin/crestsearch` with no external libraries beyond the C++ standard library and OpenMP.
2. Run `search/run.sh <queries.faa> <db.faa> <out.tsv> <threads>` (auto-building if needed).
3. `main.cpp` parses queries, streams target statistics, selects the MSV, standard seed, or compact spaced-5-mer regime, runs 3 iterations (compact) or 4 iterations (standard/MSV), applies post-iteration global Forward, profile-profile rescoring, or target enrichment, and writes deterministically sorted 4-column TSV output (`query_id`, `target_id`, `evalue`, `bitscore`), up to 4,000 unique nonself hits per query.

## References

- Altschul SF, Madden TL, Schaffer AA, Zhang J, Zhang Z, Miller W, Lipman DJ (1997). Gapped protein database searches and position-specific scoring matrices. *Nucleic Acids Research* 25:3389-3402.
- Eddy SR (2011). Accelerated profile HMM searches. *PLoS Computational Biology* 7:e1002195.
- Farrar M (2007). Striped Smith-Waterman speeds database searches six times over other SIMD implementations. *Bioinformatics* 23:156-161.
- Frith MC (2011). A new repeat-masking method enables specific detection of homologous sequences. *Nucleic Acids Research* 39:e23.
- Henikoff S, Henikoff JG (1994). Position-based sequence weights. *Journal of Molecular Biology* 243:574-578.
- Soding J (2005). Protein homology detection by HMM-HMM comparison. *Bioinformatics* 21:951-960.
- Weston J, Elisseeff A, Zhou D, Leslie CS, Noble WS (2004). Protein ranking: from local to global structure in the protein similarity network. *PNAS* 101:6559-6563.
- Wootton JC, Federhen S (1993). Statistics of local complexity in amino acid sequences and sequence databases. *Computers & Chemistry* 17:149-163.
- Yu YK, Altschul SF (2005). The construction of amino acid substitution matrices for the comparison of proteins with non-standard compositions. *Bioinformatics* 21:902-911.

## Development results

- Unit and integration tests (`tests/test_part1.cpp` and `tests/test_part2.cpp`) pass under `-Wall -Wextra -Werror -fsanitize=address,undefined` and verify 1-thread vs 4-thread bit-identical output determinism, 100% biased-sequence masking at 1.68% background rate, 400/400 spaced 5-mer recall (399/400 gapped) on synthetic 22-35% identity families, 9.69x X-drop extension speedup, composition-bias trap rejection, anti-drift profile calibration, co-emission profile-profile accuracy, and multi-domain-safe graph diffusion.
- Iterative improvements from v1 to v5 raised synthetic and development remote-homology family AUC1 from 0.5479 to 0.6392 in 6.4 s (0.3 GB peak RAM) while scaling to multi-million-sequence databases within 6 GB peak RAM.

## Limits

- Pure CPU implementation without GPU acceleration or pretrained sequence embeddings; twilight-zone families lacking intermediate homologs in the search database remain bounded by sequence and profile-profile signal.
- Exact all-pairs MSV prefiltering and resident target-profile enrichment apply only when database size fits the memory and compute budgets (`n_seqs <= 300,000` / `<= 200,000`); larger multi-chunk databases use spaced 5-mer prefiltering and query-side iterative PSSMs.
- After all-vs-all graph diffusion, propagated bit scores improve hit ranking but are no longer calibrated single-alignment E-values.
