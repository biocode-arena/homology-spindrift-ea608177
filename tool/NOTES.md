# Spindrift 0.4.2

Spindrift is a protein-vs-protein homology search tool written from scratch in
C++17, using only the standard library. For each query it runs:

1. a striped SIMD Smith-Waterman scan of the whole database;
2. iterative position-specific score matrices (PSSMs, as in PSI-BLAST);
3. in every round, rescoring of the top candidates with a local Forward
   algorithm (summed odds over all local alignments), calibrated against
   doublet-preserving shuffles of each candidate. This gives empirical,
   target-specific E-values;
4. profile-profile Forward rescoring of the final top 100 candidates. The
   query PSSM is compared with a one-round profile of each database sequence,
   built in a database-side phase before the query searches;
5. one more query round whose profile inclusion uses the profile-profile
   E-values (E <= 0.1), followed by final Forward and profile-profile
   rescoring with the updated query profile. A sequence admitted to the
   profile in this round cannot improve its own E-value by being in it.

## Algorithm

### Round 1: sequence scan
* Every query is aligned to every database sequence by Smith-Waterman local
  alignment (Gotoh affine gaps). Scoring is BLOSUM62 with gap open 11 and
  extend 1, so a gap of length L costs 11 + L.
* The kernel is Farrar's striped 16-bit SIMD algorithm (AVX2, 16 lanes, lazy-F
  loop), selected at run time with `__builtin_cpu_supports("avx2")`. Without
  AVX2 a scalar Gotoh kernel runs and gives identical scores. A score that
  saturates int16 (>= 32000) is recomputed with the scalar kernel.
* Analytic E-value: `E = K m n N exp(-lambda S)`. Here `m` is the query
  length, `n` the target length, `N` the number of database sequences, and
  `lambda = 0.267`, `K = 0.041` are the published gapped Karlin-Altschul
  values for BLOSUM62 11/1. This E-value ranks every target not rescored
  below, and selects candidates for rescoring.

### Forward rescoring with shuffle calibration (every round)
* The top `fwd_k = 60` candidates by current E-value (self excluded) are
  rescored with a local Forward algorithm: the log of the summed odds of all
  local alignments of the current profile against the target. Emission odds
  are `exp(l * s_i(a))`, gap odds are `delta = exp(-l (open + extend))` and
  `eps = exp(-l * extend)`, and `l = 0.9 * lambda_u / scale`. The inverse
  temperature 0.9 was chosen on dev data; it was 0.8 before the
  profile-profile stages existed.
* Each candidate is also rescored on doublet-preserving shuffles of itself:
  20 in the final round, 10 in inclusion rounds. The shuffle is the
  Altschul-Erickson random Eulerian walk on the residue-transition multigraph;
  the last exit edge of each residue comes from a random arborescence rooted
  at the final residue (Wilson's algorithm). It keeps the length, composition
  and dipeptide counts.
* A Gumbel distribution is fitted per query. Lambda comes from the pooled
  within-candidate variance of the shuffled scores (`pi / sqrt(6 var)`), and
  the location of each candidate from its own shuffle mean
  (`mu = mean - 0.5772/lambda`). The candidate's E-value is
  `N (1 - exp(-exp(-lambda (S - mu))))`. This is the shuffle-based
  significance test (Lipman-Pearson z-scores, PRSS-style empirical statistics)
  applied to Forward scores. It demotes hits whose score comes from
  composition, low complexity or local dipeptide structure rather than
  homology.
* The AVX2 Forward runs 8 equal-length sequences (the target and its
  shuffles) in the 8 float lanes, with gathered emission odds and per-lane
  rescaling. A scalar double-precision version is the fallback.
* Shuffles are seeded from (query index, target index), so results never
  depend on thread scheduling.

### PSSM iterations (up to 7 rounds)
* Hits with calibrated E <= 0.1 (at most 400, self excluded) are realigned to
  the current profile with full-traceback Smith-Waterman. Pairs whose
  traceback would exceed 64 M cells are skipped to bound memory. The aligned
  residues form a query-anchored multiple alignment; insertions relative to
  the query are dropped.
* Sequence weights are Henikoff position-based weights, averaged over each
  sequence's covered columns.
* Column frequencies `f` use those weights. Pseudocounts are
  `g_a = sum_b f_b q(a,b)/p_b`, with `q(a,b) = p_a p_b exp(lambda_u s(a,b))`
  the target frequencies implied by BLOSUM62. Background `p` is the
  amino-acid composition of the database, computed at run time, and
  `lambda_u` is BLOSUM62's ungapped lambda under `p` (solved by bisection).
  Mixing is `Q = (alpha f + beta g)/(alpha + beta)`, where `alpha = exp(H) - 1`
  (H is the column entropy in nats) and `beta = 20`.
* Scores are `round(2 ln(Q_a/p_a) / lambda_u)`: BLOSUM62 half-bit units at 2x
  resolution, with gaps scaled to 22/2. A column holding only the query
  residue reproduces the BLOSUM62 row.
* Each round runs the scan with the PSSM, then Forward rescoring.
  Iteration stops after 7 rounds, or earlier when the inclusion set is empty
  or unchanged.

### Database-side profiles and profile-profile rescoring
* Phase 1, before any query is processed, runs only when
  `(database residues)^2 <= 2e12`. Every database sequence gets a one-round
  profile: BLOSUM62 Smith-Waterman scan of the database, Forward/shuffle
  calibration of its top 30 candidates (8 shuffles each), inclusion at
  E <= 0.1, then the same PSSM construction as for queries. Only the column
  distributions `t_j(a)` are kept. BLOSUM62 local scores are symmetric, so
  for databases of up to 12,000 sequences each pair is scored once into a
  triangular table that all rows read.
* After the final query round, the top 100 candidates are rescored with a
  local Forward algorithm whose emission odds are the profile-profile
  co-emission odds `(sum_a q_i(a) t_j(a) / p_a)^T`, where `q_i` is the
  query-profile column and `T = 1.0`. Gaps are as in the query PSSM.
* Calibration: the target profile's columns are permuted along 20 doublet
  shuffles of the target sequence; a position-tracking version of the same
  Eulerian-walk shuffle is used. Lambda is fitted by pooled variance and the
  location from each candidate's shuffle mean, as above. The resulting
  E-value replaces the candidate's E-value.
* A database sequence with no included homologs gets the BLOSUM62-implied
  columns `q(a | residue)`. A decoy-like sequence therefore keeps a near
  sequence-level profile.
* Profile-profile-informed round (`pp_iter = 1`): after the first
  profile-profile rescoring, candidates with E <= 0.1 become the new
  inclusion set. If it differs from the previous set, the query PSSM is
  rebuilt (traceback against the current profile), the database is rescanned,
  and the final Forward and profile-profile rescoring are repeated with the
  new profile.
* E-value floor for members of that round (`loo = 2`): each sequence in its
  inclusion set keeps at least the E-value it had before the round. This
  approximates leave-one-out scoring: a member's E-value should not improve
  through its own presence in the profile. Without the floor, a decoy admitted
  at a borderline pp E-value of about 0.01 came back at E = 4e-39 against a
  profile that contained it. Other sequences still get the full benefit of
  the updated profile.

### Output
* Self hits (same ID) are never written. Hits are ranked by the final E-value
  (profile-profile for the top 100, Forward for the next candidates of the last
  round, analytic Smith-Waterman for the rest; members of the
  profile-profile-informed round floored as above), then bit score, then
  database order (exact ties).
* At most 4,000 hits per query are written. Every database sequence is
  scored, so lists are as long as the cap allows. A duplicated database ID is
  reported once (best entry), and a duplicated query ID is searched once.
* E-values (`%.3e`) and bit scores (`%.2f`) are formatted and parsed back
  before sorting, so the printed values are in exactly the order the scorer
  checks. E-values are floored at 1e-300.
* The bit score column is the Smith-Waterman bit score of the final profile,
  `(lambda S - ln K)/ln 2`. The ranking follows the E-value, which for the top
  candidates comes from the profile-profile or Forward calibration, so bit
  scores are not monotone within a query.
* Blocks are written in query input order as soon as all earlier queries
  finish. Memory stays bounded and the file is byte-identical for any thread
  count.
* Workload guards: the number of query rounds is capped at
  `floor(1.2e13 / (query residues x database residues))`, minimum 1, and
  phase 1 / profile-profile is skipped when `(database residues)^2 > 2e12`.
  Neither guard triggers on the development set.

## Workflow

* Inputs: `queries.faa` and `db.faa` (protein FASTA; ID = first whitespace
  token after `>`), output path, thread count.
* `build.sh`: compiles `src/spindrift.cpp` (`-O3 -std=c++17 -pthread`)
  into `bin/spindrift`. It tries `$CXX`, then `/opt/nbb-agent-env/bin/g++`,
  `g++`, `c++` and `clang++`, each first with a statically linked C++ runtime
  (`-static-libstdc++ -static-libgcc`) and then dynamically, until one
  succeeds. In the development sandbox the system `c++` (GCC 8.5) cannot
  compile anything because system headers are absent, so the toolchain
  GCC 15.3 is used. The static runtime means the binary depends only on the
  system libc, libm and libpthread. This was verified by building and running
  with `env -i PATH=/usr/bin:/bin`, which gave byte-identical output. AVX2/FMA
  code is enabled per function through target attributes, so no `-march` flag
  is needed and the binary runs on any x86-64.
* `run.sh <queries.faa> <db.faa> <out.tsv> <threads>`: builds if the binary
  is missing, adds `/opt/nbb-agent-env/lib` to `LD_LIBRARY_PATH` when that
  directory exists (only matters for a dynamic build), then runs
  `bin/spindrift`. Extra `key=value` arguments override
  parameters; this is for development only, the harness uses the defaults.
* Stages in `src/spindrift.cpp`:
  1. `read_fasta`: parse both files and map residues to the 24-letter NCBI
     alphabet (U to C, O to K, unknown to X; gaps and digits ignored).
  2. `make_background`: database composition, ungapped lambda, and the implied
     BLOSUM62 target frequencies.
  3. `Engine::run`, phase 1 (profile-profile enabled): rows of the
     database-vs-database BLOSUM62 score triangle (`tri`, via `align_one`),
     then `build_target_profile` for every database sequence, using
     `forward_calibrate` and `sw_traceback` + `build_pssm`. Output:
     `tfreq`.
  4. `Engine::run`, phase 2: queries are processed by `std::thread` workers
     from a shared counter. Per query, `Engine::process` runs:
     * `score_all`: striped SW scan with the BLOSUM62 profile.
     * `forward_calibrate`: Forward rescoring of the top 60, using
       `doublet_shuffle` and `forward8`/`forward_score`.
     * Up to 6 more rounds of `sw_traceback` → `build_pssm` → `score_all` →
       `forward_calibrate`.
     * `pp_calibrate`: profile-profile Forward on the top 100, using
       `doublet_shuffle_pos` and `forward8_matrix`/`forward_matrix`.
     * One profile-profile-informed round: `sw_traceback` → `build_pssm` →
       `score_all` → `forward_calibrate` → `pp_calibrate`, then the E-value
       floor for its members (`admit_logE`).
     * Rank, format and write.
* Output: TSV `query  target  evalue  bitscore`, one contiguous block per
  query, in query input order.

## References

* T. F. Smith, M. S. Waterman (1981) Identification of common molecular
  subsequences. J Mol Biol 147:195-197.
* O. Gotoh (1982) An improved algorithm for matching biological sequences.
  J Mol Biol 162:705-708.
* M. Farrar (2007) Striped Smith-Waterman speeds database searches six times
  over other SIMD implementations. Bioinformatics 23:156-161.
* S. Henikoff, J. G. Henikoff (1992) Amino acid substitution matrices from
  protein blocks. PNAS 89:10915-10919 (BLOSUM62 matrix values).
* S. Henikoff, J. G. Henikoff (1994) Position-based sequence weights. J Mol
  Biol 243:574-578.
* S. F. Altschul et al. (1997) Gapped BLAST and PSI-BLAST. Nucleic Acids Res
  25:3389-3402 (PSSM construction, pseudocounts, inclusion threshold).
* S. Karlin, S. F. Altschul (1990) Methods for assessing the statistical
  significance of molecular sequence features. PNAS 87:2264-2268.
* S. F. Altschul, W. Gish (1996) Local alignment statistics. Methods Enzymol
  266:460-480 (gapped lambda/K for BLOSUM62 11/1).
* S. F. Altschul, B. W. Erickson (1985) Significance of nucleotide sequence
  alignments: a method for random sequence permutation that preserves
  dinucleotide and codon usage. Mol Biol Evol 2:526-538.
* D. B. Wilson (1996) Generating random spanning trees more quickly than the
  cover time. Proc. STOC (random arborescence for the shuffle).
* D. J. Lipman, W. R. Pearson (1985) Rapid and sensitive protein similarity
  searches. Science 227:1435-1441; W. R. Pearson (1998) Empirical statistical
  estimates for sequence similarity searches. J Mol Biol 276:71-84 (shuffle
  based significance).
* R. Durbin, S. Eddy, A. Krogh, G. Mitchison (1998) Biological Sequence
  Analysis, Cambridge Univ. Press (Forward algorithm for pair/profile models).
* S. R. Eddy (2008) A probabilistic model of local sequence alignment that
  simplifies statistical significance estimation. PLoS Comput Biol
  4:e1000069; S. R. Eddy (2011) Accelerated profile HMM searches. PLoS Comput
  Biol 7:e1002195 (Forward scores for homology search and their
  extreme-value behaviour).

* J. Söding (2005) Protein homology detection by HMM-HMM comparison.
  Bioinformatics 21:951-960 (profile-profile comparison through column
  co-emission scores).

No code was copied from these sources or from any other tool. Everything was
implemented from the published descriptions. BLOSUM62 values and the BLOSUM62
11/1 lambda/K are standard published constants. All other parameters were
chosen on the supplied development set only. No trained model or fitted
weight table is embedded.

## Development results

All measurements come from the only supplied development set, `dev/mini-v2`:
250 queries and 2,700 database sequences, half of which are decoys. Every
query is also a database member, and 143 queries are eligible for family
AUC1. Each run used a fresh copy of the tool directory built with `build.sh`,
8 threads, and the supplied `score.py` (`score_run_detailed`). Wall time is
the end-to-end time of `run.sh`, including FASTA parsing and all search
stages, and excluding the build. The host was shared with other jobs (load
average about 50 on 64 logical CPUs), so wall times carry noise of perhaps
10-20 %.

Command pattern (helper scripts live outside the tool directory):

```
cp -r search copy && copy/build.sh
time copy/run.sh dev/mini-v2/queries.faa dev/mini-v2/db.faa out.tsv 8 [key=value ...]
python -c "import score; print(score.score_run_detailed(Path('dev/mini-v2'), Path('out.tsv'), Path('dev/mini-v2'), wall))"
```

### Main results (family AUC1 is the headline metric)

| configuration | family | superfamily | fold | homolog | decoy-free family | CVE AUC | FP/query E<=0.1 | FP/query E<=0.01 | wall s |
|---|---|---|---|---|---|---|---|---|---|
| SW only (`iterations=1 fwd=0 pp=0`) | 0.4999 | 0.0520 | 0.0067 | 0.3916 | 0.5782 | 0.377 | 0.212 | 0.104 | 0.62 |
| SW + SW-shuffle calibration (`iterations=1 fwd=0 pp=0 shuf_n=20`) | 0.5180 | 0.0598 | 0.0089 | 0.4032 | 0.5422 | 0.389 | 0.024 | 0.008 | 0.91 |
| SW + Forward calibration (`iterations=1 pp=0`) | 0.5721 | 0.0661 | 0.0091 | 0.4305 | 0.5911 | 0.407 | 0.020 | 0.004 | 1.55 |
| 7 PSSM rounds, no Forward (`fwd=0 pp=0`) | 0.6813 | 0.2145 | 0.0270 | 0.5640 | 0.6936 | 0.553 | 0.056 | 0.056 | 2.72 |
| 7 rounds + Forward every round (`pp=0`, version 0.2.0 default) | 0.7171 | 0.2348 | 0.0286 | 0.5861 | 0.7336 | 0.567 | 0.036 | 0.028 | 3.9-4.0 |
| + profile-profile, top 100 (`pp_iter=0`, version 0.3.0 default) | 0.7415 | 0.2512 | 0.0252 | 0.6091 | 0.7686 | 0.596 | 0.124 | 0.036 | 12.0 |
| + one profile-profile-informed round (version 0.4.0, Forward T 0.8) | 0.7513 | 0.2687 | 0.0248 | 0.6258 | 0.7729 | 0.610 | 0.152 | 0.120 | 14.4 |
| Forward inverse temperature 0.9 (version 0.4.1, `loo=0`) | 0.7522 | 0.2840 | 0.0295 | 0.6328 | 0.7731 | 0.619 | 0.160 | 0.128 | 14.5 |
| **default 0.4.2** (E-value floor for pp-round members, `loo=2`) | **0.7527** | **0.2869** | 0.0295 | **0.6351** | **0.7737** | **0.625** | 0.160 | 0.060 | **14.6** |

The FP/query columns are the scorer's `fpepq_e01` and `fpepq_e001`: false
positives (decoys and different-fold real sequences) per query with
E <= 0.1 and E <= 0.01.

Measured with `/usr/bin/time`, the 0.4.2 default took 14.57 s wall, 111.9 s
user CPU and 66 MB peak RSS with 8 threads. With 3 threads it took 37.7 s,
byte-identical output. The scalar fallback (`avx2=0`) took 50.0 s wall with
identical metrics; some of its E-values differ from the AVX2 output in the
fourth significant digit (double- vs single-precision Forward). The 0.4.1 configuration took 14.47 s
wall, 111.2 s user and 64 MB (3 threads 37.6 s, byte-identical; scalar
50.7 s, identical metrics). The 0.4.0 configuration took 14.38 s wall,
110.4 s user and 69 MB. Each run writes 674,750 hit lines (every non-self database
sequence for each query). The 0.3.0 configuration (`pp_iter=0`) took 12.0 s
wall, 93.5 s user and 65 MB. Before the symmetric score triangle was added,
its identical output took 14.6 s. The 0.2.0 configuration (`pp=0`) took
3.98 s wall, 30.6 s user and 21 MB with 8 threads, and 30.9 s with 1 thread.

Against the 0.2.0 configuration (`pp=0`, Forward T 0.8), the 0.4.2 default
costs about 3.7x the runtime on this set and gains +0.036 family, +0.052
superfamily and +0.049 homolog AUC1, and +0.058 CVE AUC. The profile-profile
E-values are less conservative: 0.160 vs 0.036 false positives per query at
E <= 0.1, and 0.060 vs 0.028 at E <= 0.01.

Compared with the Forward-free run, Forward rescoring (without profile-profile)
improved family AUC1 for 31 queries and worsened it for 9. In the 0.2.0
configuration the first false positive had E >= 1 in 117 of the 143 eligible
queries, which is 79 % of the remaining AUC1 loss. Most errors are true family
members scoring below chance level, not miscalibrated false positives, and
this motivated the profile-profile stage. Small proteins (SCOP class g, 28
eligible queries) account for the largest share of the loss.

### Parameter exploration (family AUC1; other settings at their defaults of the time)
* Profile-profile temperature (replace mode, 60 candidates). With
  database-side profiles built from 60 Forward candidates / 10 shuffles:
  0.6 → 0.644, 0.8 → 0.727, 1.0 → 0.737, 1.25 → 0.728, 1.5 → 0.725. With
  30 / 8: 0.9 → 0.732, 1.0 → 0.7365, 1.1 → 0.735. Combining profile-profile and Forward p-values (best of two,
  Bonferroni factor 2) instead of replacing: 0.716 at T 0.8, 0.732 at T 1.0.
  Candidates rescored: 60 → 0.7365, 100 → 0.7415, 150 → 0.7382.
* Database-side profiles: Forward inclusion with 60 candidates / 10 shuffles
  → 0.7372 (15.7 s). With 30 / 8 → 0.7365 (13.6 s; kept). Analytic SW
  inclusion at E <= 1e-3 / 1e-5 without Forward → 0.7288 / 0.7297 (11.3 s).
* Query rounds with profile-profile on (`pp_iter=0`): 4 → 0.733,
  5 → 0.734, 7 → 0.7415.
* Database-side profiles with 2 rounds instead of 1: 0.7424 (superfamily
  0.2567, homolog 0.6127) at +30 % time; not adopted.
* Re-tuning with the full 0.4.0 pipeline: Forward inverse temperature 0.8 →
  0.7513, 0.9 → 0.7522 (superfamily 0.2840, adopted), 1.0 → 0.7471
  (CVE 0.589, 0.348 false positives per query at E <= 0.1).
  Database-side profile inclusion E-value 0.03 → 0.7510, 0.1 → 0.7522,
  0.3 → 0.7399. At temperature 0.8, other changes left family AUC1
  unchanged within noise: query inclusion 0.05 → 0.7495, profile-profile
  candidates 150 → 0.7512, profile-profile T 1.1 → 0.7447, Forward
  candidates 100 → 0.7505.
* Profile-profile-informed query rounds: 1 round at inclusion 0.01 → 0.7444
  (superfamily 0.2636). 1 round at 0.1 → 0.7513 (adopted). 1 round at 0.2 →
  0.7537, but 0.228 false positives per query at E <= 0.1. 2 rounds at 0.1 →
  0.7492 (superfamily 0.2843, homolog 0.6345, CVE 0.621, 15.4 s).
* PSSM rounds, earlier pipeline without Forward: 3 → 0.596, 4 → 0.604,
  5 → 0.609. Final pipeline: 5 → 0.711, 7 → 0.717, 10 → 0.717.
* Inclusion E-value (final pipeline): 0.05 → 0.710, 0.1 → 0.717,
  0.2 → 0.705.
* Pseudocount beta: 10 → 0.702, 20 → 0.717, 30 → 0.714.
* Forward inverse temperature (final-round-only Forward variant): 0.6 → 0.682,
  0.7 → 0.695, 0.8 → 0.701, 1.0 → 0.693, 1.25 → 0.686. With Forward in every
  round: 0.7 → 0.684, 0.8 → 0.715, 0.9 → 0.705.
* Forward candidates `fwd_k` 100 instead of 60: +0.000 to +0.004 at about
  +40 % time. Shuffles 40 instead of 20: no gain. 10 shuffles in inclusion
  rounds instead of 20: 0.717 vs 0.715, and 15 % faster. 6 shuffles: 0.707.
* Query-global/target-local ("glocal") Forward: 0.667. Best of local and glocal
  with a Bonferroni factor: 0.705. Local only (default): 0.717.
* Rejected ideas: SW and Forward p-value averaging (0.706/0.715); gap open
  10/12 (no gain); PSSM-round gap open 9 (0.704) and 13 (0.712); query-weight
  anchoring (worse); minimum query coverage for inclusion 0.2/0.4/0.6
  (0.716/0.706/0.691); soft down-weighting of borderline members (0.712,
  0.699); per-target length vs database-size E-value (0.596 vs 0.593, earlier
  pipeline); an 8-bit SIMD kernel (identical output, only about 2 % less CPU,
  so removed).
* False-positive analysis of 0.4.1 (scratch script over the 0.4.1 output and
  the dev truth): in all 143 eligible queries the first false positive was
  within the top 100, and it was a decoy in 107 of them. The 19 decoys with
  E <= 0.01 share only 4-8 consecutive residues with their source sequence
  (dipeptide-preserving shuffles), yet 13 scored E <= 1e-5. Rerunning four of
  these queries showed the
  cause: with `pp_iter=0` such decoys had borderline pp E-values (0.01-0.26);
  once admitted to the query profile in the profile-profile-informed round,
  they scored against a profile that contained them (E = 3.6e-39, bit score
  137.5, for one pair). E-value floor variants: `loo=1` (newly admitted members
  only) 0.7522, superfamily 0.2869; `loo=2` (all members of that round) 0.7527,
  superfamily 0.2869, homolog 0.6351, CVE 0.625, adopted; `loo=3` (every
  member in every round floored at its first-admission E-value) 0.7437. With
  `loo=2`, FPs at E <= 1e-5 fell from 13 to 4 decoys and from 7 to 3 real
  sequences, at the same runtime.
* Leave-one-out target profiles (`tp_noself=1`: rebuild a target profile
  without the query when the query is a member): 0.7518, FP/query at E <= 0.1
  0.148, 20.7 s instead of 14.6 s; with `loo=2` 0.7528. Not adopted: the query
  is a member of most true homologs' profiles, so it costs about 40 % more time
  for no gain.
* Per-candidate Gumbel scale in the profile-profile calibration (`pp_shrink`:
  each candidate's own shuffle variance, shrunk toward the pooled variance
  with the given prior degrees of freedom): 19 → family 0.7481, superfamily
  0.2885, homolog 0.6375, CVE 0.627, FP/query 0.092 at E <= 0.1 and 0.048 at
  E <= 0.01; 5 → 0.7434. Better calibrated but lower family AUC1, so not
  adopted (default 0: one pooled scale per query).
* Profile drift: some non-default settings let one query (an a.29 helical
  domain) drift into about 86 real false positives below E = 0.01. The 0.2.0
  default showed 0.036 false positives per query at E <= 0.1 (0.028 at
  E <= 0.01).

### Checks
* The SIMD Smith-Waterman output was byte-identical to the scalar kernel
  (`avx2=0`, plain SW). The full scalar path (`avx2=0`) reproduces the default
  metrics exactly: 50.0 s wall for 0.4.2, 50.7 s for 0.4.1, 50.4 s for 0.4.0, 61.9 s for
  0.3.0 (host load varied), 16 s for the `pp=0` configuration.
* Determinism: the default output was byte-identical across repeated runs and
  across 3 and 8 threads, for 0.3.0, 0.4.0, 0.4.1 and 0.4.2. The `pp=0` pipeline was also identical for
  1, 2, 3, 8 and 64 threads. The symmetric score triangle and the ordered
  streaming writer were each verified to leave the output byte-identical.
* Edge cases built from subsets of the dev files: queries absent from the
  database, a 5-sequence database, CRLF line endings with header
  descriptions, an empty record, duplicated database and query IDs, and
  sequences of 1-3 residues. All produced valid output: unique pairs,
  contiguous blocks, correct order.

## Limits

* Exhaustive search: query cost is proportional to query residues x database
  residues x rounds, plus a per-query Forward cost (60 candidates x 11-21
  sequences per round) and a profile-profile cost (100 candidates x 21 column
  orders). Phase 1 is quadratic in database size. Each database sequence is
  searched against the whole database, so it only runs when
  `(database residues)^2 <= 2e12`. Above that the tool silently falls back to
  the pipeline without profile-profile: about 0.717 instead of 0.752 family
  AUC1 on dev. There is no
  k-mer prefilter, and the round guard cuts query rounds on very large inputs.
  Runtime and memory on inputs larger than the development set were not
  measured, because no larger supplied data exists; extrapolations above are
  estimates only.
* Parameters were chosen on one small dev set: 143 family-eligible queries,
  and one query is worth about 0.007 family AUC1. Many differences listed
  above are within that noise.
* E-values come from three different sources: profile-profile for the top
  100, Forward for the rest of the last round's top 60, analytic
  Smith-Waterman for the remainder. They are mixed in the tail of each list.
  Profile-profile E-values are less conservative than the others: 0.160
  false positives per query at E <= 0.1 and 0.060 at E <= 0.01 on dev, against
  0.036 and 0.028 without profile-profile.
* Shuffle-based E-values carry sampling noise (20 shuffles, about 0.3 nats in
  the Gumbel location). Results are fully deterministic for fixed inputs, but
  near-tied hits can swap order between parameter settings.
* PSSM iteration can drift. A rare inclusion of a false positive then
  promotes related false positives. The profile-profile-informed round uses
  less conservative E-values for inclusion, which raises this risk somewhat.
  The E-value floor stops a sequence admitted in that round from promoting
  itself, but members admitted in the ordinary PSSM rounds are still scored
  against profiles that contain them (flooring those too lowered family AUC1
  to 0.7437).
* Bit scores are Smith-Waterman bit scores of the final query profile and do
  not follow the ranking for rescored candidates.
* Database-side profiles use a single round, so they are shallower than the
  query profiles.
* Multi-domain full-length proteins are untested, since the dev set has only
  single domains. One local alignment (or Forward sum) is scored per pair.
* CPU only (`device: cpu`, `sequence_type: protein`). The fast path needs
  x86-64 with AVX2/FMA; otherwise a scalar path runs, about 3.4x slower on
  dev (50.0 s vs 14.6 s wall with 8 threads).
