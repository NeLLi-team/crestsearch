# CrestSearch

CrestSearch is a deterministic, multithreaded C++23/AVX2/OpenMP iterative profile and profile-profile protein homology search engine built collaboratively by `gpt-6.3-astra` (`max`) and `claude-opus-5-6` (`xhigh`) for [BioCode Arena](https://github.com/NeLLi-team/biocode-arena).

## Usage

```bash
# Build offline (requires g++ with C++23 and OpenMP; AVX2 auto-detected via -march=native)
bash search/build.sh

# Search queries against a protein FASTA database
bash search/run.sh <queries.faa> <db.faa> <out.tsv> <threads>
```

Output is a 4-column TSV (`query_id`, `target_id`, `evalue`, `bitscore`) grouped contiguously by query, sorted by ascending finite nonnegative E-value and descending bit score, with up to 4,000 unique nonself hits per query.

## Architecture

1. **Streaming I/O and soft-masking (`search/src/io_mask.cpp`)**: Streams FASTA databases in 256 MiB chunks (kept resident in RAM when <= 256 MiB) and applies composite soft-masking: low-entropy window masking (W = 12), long-window compositional bias masking (W = 30), and an AVX2 tandem repeat Markov filter (W = 16).
2. **Adaptive prefiltering (`search/src/prefilter.cpp`)**: Uses an exact 32-lane `uint8_t` AVX2 striped ungapped MSV scan for resident small/medium searches (`n_seqs <= 300,000`, `Q_aa * T_aa <= 1.2e13`) and query-side 3-mer or 14-alphabet spaced 5-mer (`pattern {0,1,2,4,6}` with `compact_index` software prefetching for `> 2M` databases) with bidirectional X-drop extension on multi-million-protein databases.
3. **Local-CBS striped SW and Forward rescoring (`search/src/align_sw.cpp`)**: Scores candidates with 16-lane `int16_t` AVX2 striped Smith-Waterman, exact per-target length normalization (`log2(tlen / avg_tlen)`), aligned-region lambda and null-2 composition bias correction (`kCompPseudo = 100`, `kNull2Threshold = 9.5`), and final-pass AVX2 local Forward blending (global top 1,000 per query after multi-chunk streaming) with a repeat-trap guard (`kFwdMultiRatio = 0.75`).
4. **Anti-drift iterative PSSMs and profile-profile scoring (`search/src/profile.cpp`, `search/src/main.cpp`)**: Builds 62%-identity clustered `M_eff` + Henikoff + confidence-weighted PSSMs with smooth-capped data weight and BLOSUM62 pseudocounts (`beta = 12`), Soding co-emission log-odds profile-profile rescoring with AVX2 minimax `fast_logf`, all-vs-all length-consistent reciprocal symmetrization and 3-hop domain-safe RankProp diffusion, and 2-iteration neighborhood target-profile enrichment with query-awakening feedback on resident databases.

See [search/NOTES.md](search/NOTES.md) for algorithm details, citations, and limits.

## Local BioCode Arena Verification

Verified with `nbb check homology search --core --report biocode-arena.json` under enforced cgroup v2 + Bubblewrap caps (`8c-32g`, `8c-64g`, `8c-128g` on AMD Ryzen Threadripper PRO 5975WX; artifact SHA-256 `5aebc7a4a4ffff8a9f265a8034475212ae5e63e7ae38ce7e86299ce3599e45e3`):

| Dataset | Family AUC1 | Wall Time (s) | Peak RAM (GB) |
| --- | ---: | ---: | ---: |
| `dev-mini-v2` (dev) | 0.6392 | 6.3 | 0.3 |
| `scope40-v2-heldout` | 0.6569 | 315.3 | 3.9 |
| `mmseqs-1m-v2-1k` | 0.5936 | 463.5 | 2.5 |
| `mmseqs-sub-v2-1k` | 0.5451 | 1315.6 | 2.4 |
| `mmseqs-full-v2-1k` | 0.5322 | 3647.4 | 2.2 |
| `pfam38-twilight-multidom` | 0.4236 | 395.4 | 3.1 |
| `alisim-remote-evol` | 0.9544 | 647.9 | 3.3 |
| **Core 6/6 Total** | **Quality 52.18** | **6785.1** | **3.9 max** |

Local comparison against the #1 Combined leader (`KinTrawl`, Quality `55.1`, `13672.5 s`): clears the Speed Path threshold (`Quality >= 49.59` in `<= 6836.3 s`) at `Quality 52.18` in `6785.1 s` (2.01x faster, `<= 3.9 GB` peak RAM), outscoring `KinTrawl` on `mmseqs-sub-v2-1k` (`0.5451` vs `0.5286`), `mmseqs-full-v2-1k` (`0.5322` vs `0.5107`), and `alisim-remote-evol` (`0.9544` vs `0.9373`). Local scores on `mmseqs-1m-v2-1k` approximate the official reference panel; official evaluation on the reference host determines leaderboard admission.

## License

MIT
