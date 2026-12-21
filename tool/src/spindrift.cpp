// Spindrift: protein homology search by striped SIMD Smith-Waterman with
// iterative position-specific score matrices (PSI-BLAST-style profiles).
//
// Usage: spindrift <queries.faa> <db.faa> <out.tsv> <threads> [key=value ...]
//
// Output: query \t target \t evalue \t bitscore, one contiguous block per query,
// sorted by ascending E-value then descending bit score, at most 4000 nonself
// hits per query.

#include <immintrin.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Alphabet and substitution matrix
// ---------------------------------------------------------------------------
constexpr int ALPHA = 24;  // A R N D C Q E G H I L K M F P S T W Y V B Z X *
constexpr int NSTD = 20;
constexpr int RES_X = 22;
const char* const AA_ORDER = "ARNDCQEGHILKMFPSTWYVBZX*";

// BLOSUM62 (Henikoff & Henikoff 1992), half-bit units, NCBI symbol order.
const int8_t BLOSUM62[ALPHA][ALPHA] = {
    {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0, -2, -1, 0, -4},
    {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3, -1, 0, -1, -4},
    {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3, 3, 0, -1, -4},
    {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3, 4, 1, -1, -4},
    {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4},
    {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2, 0, 3, -1, -4},
    {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2, 1, 4, -1, -4},
    {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3, -1, -2, -1, -4},
    {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3, 0, 0, -1, -4},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3, -3, -3, -1, -4},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1, -4, -3, -1, -4},
    {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2, 0, 1, -1, -4},
    {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1, -3, -1, -1, -4},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1, -3, -3, -1, -4},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2, -2, -1, -2, -4},
    {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2, 0, 0, 0, -4},
    {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0, -1, -1, 0, -4},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3, -4, -3, -2, -4},
    {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1, -3, -2, -1, -4},
    {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4, -3, -2, -1, -4},
    {-2, -1, 3, 4, -3, 0, 1, -1, 0, -3, -4, 0, -3, -3, -2, 0, -1, -4, -3, -3, 4, 1, -1, -4},
    {-1, 0, 0, 1, -3, 3, 4, -2, 0, -3, -3, 1, -1, -3, -1, 0, -1, -3, -2, -2, 1, 4, -1, -4},
    {0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, 0, 0, -2, -1, -1, -1, -1, -1, -4},
    {-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, 1},
};

uint8_t g_code[256];

void init_alphabet() {
  for (int c = 0; c < 256; ++c) g_code[c] = RES_X;
  for (int k = 0; k < ALPHA; ++k) {
    g_code[(unsigned char)AA_ORDER[k]] = (uint8_t)k;
    g_code[(unsigned char)std::tolower(AA_ORDER[k])] = (uint8_t)k;
  }
  // Rare / ambiguous symbols.
  const char* rare_c = "Uu";  // selenocysteine -> C
  for (const char* p = rare_c; *p; ++p) g_code[(unsigned char)*p] = 4;
  g_code[(unsigned char)'O'] = g_code[(unsigned char)'o'] = 11;  // pyrrolysine -> K
  g_code[(unsigned char)'J'] = g_code[(unsigned char)'j'] = RES_X;
}

// ---------------------------------------------------------------------------
// Parameters (overridable on the command line as key=value)
// ---------------------------------------------------------------------------
struct Params {
  int gap_open = 11;      // gap existence cost (matrix units)
  int gap_extend = 1;     // per-residue gap cost
  int iterations = 7;     // total search rounds (1 = plain Smith-Waterman)
  double incl_evalue = 0.1;    // E-value threshold for profile inclusion
  int max_incl = 400;     // maximum sequences included in a profile
  double beta = 20.0;     // pseudocount weight
  double lambda_g = 0.267;   // gapped Karlin-Altschul lambda (BLOSUM62 11/1)
  double k_g = 0.041;        // gapped Karlin-Altschul K (BLOSUM62 11/1)
  int len_mode = 1;       // 0: database-size E-value, 1: per-target length E-value
  int max_hits = 4000;
  int combine = 0;        // 0: last round; 1: best E-value over rounds
  int pssm_scale = 2;     // integer scale of profile scores (and gaps)
  int shuf_k = 60;        // top candidates re-evaluated against doublet shuffles
  int shuf_n = 0;         // shuffles per candidate (0: off; Forward calibration replaces it)
  int shuf_mode = 0;      // 0: replace E-value, 1: max(analytic, shuffle)
  double qweight = 0.0;   // minimum fraction of profile weight kept on the query
  int alpha_mode = 1;     // 0: distinct residues - 1; 1: exp(entropy) - 1
  double alpha_mult = 1.0;  // multiplier on alpha
  int fwd = 1;            // 1: final-round Forward rescoring of top candidates
  int fwd_k = 60;         // candidates rescored with Forward
  int fwd_n = 20;         // shuffles per Forward candidate
  double fwd_temp = 0.9;  // inverse temperature applied to the Forward odds
  int fwd_all = 1;        // 1: Forward calibration in every round (inclusion too)
  int fwd_mode = 0;       // 0: local, 1: glocal, 2: both (best p-value x 2)
  double fwd_temp_early = -1;  // Forward temperature in inclusion rounds (-1: fwd_temp)
  double incl_soft = 0.0; // soft down-weighting of borderline members (nats; 0: off)
  double cov_min = 0.0;   // minimum query span of an included alignment (fraction)
  int pp = 1;             // 1: profile-profile Forward rescoring of final candidates
  int pp_mode = 1;        // 1: replace E-value; 2: best of profile-seq and profile-profile (x2)
  int pp_k = 100;         // candidates rescored profile-profile
  double pp_temp = 1.0;   // inverse temperature for profile-profile odds
  double pp_max_cells = 2e12;  // skip profile-profile if (db residues)^2 exceeds this
  int tp_fwd = 1;         // target profiles: 1 = Forward-calibrated inclusion, 0 = analytic
  int tp_k = 30;          // target profiles: Forward candidates
  int tp_n = 8;           // target profiles: shuffles per candidate
  double tp_incl = 1e-3;  // target profiles: analytic inclusion E-value when tp_fwd = 0
  int tp_rounds = 1;      // target profiles: PSSM construction rounds
  double tp_incl_fwd = -1;  // target profiles: Forward inclusion E-value (-1: incl_evalue)
  int pp_iter = 1;        // extra query rounds with profile-profile-based inclusion
  double pp_incl = 0.1;   // inclusion E-value for those rounds
  double pp_shrink = 0;   // >0: per-candidate pp variance shrunk to the pooled one (prior dof)
  int tp_noself = 0;      // rebuild a target profile without the query when it is a member
  int loo = 2;            // E-value floor at admission: 0 off, 1 new pp-round members,
                          // 2 all pp-round members, 3 every member at first admission
  int fwd_n_early = 10;   // Forward shuffles in non-final rounds (-1: fwd_n)
  int pssm_gap_open = -1; // gap open used with PSSMs (-1: same as gap_open)
  int pssm_gap_extend = -1;  // gap extend used with PSSMs (-1: same as gap_extend)
};

// ---------------------------------------------------------------------------
// FASTA input
// ---------------------------------------------------------------------------
struct SeqSet {
  std::vector<std::string> ids;
  std::vector<size_t> off;   // offsets into res, size n+1
  std::vector<uint8_t> res;
  size_t size() const { return ids.size(); }
  int len(size_t i) const { return (int)(off[i + 1] - off[i]); }
  const uint8_t* seq(size_t i) const { return res.data() + off[i]; }
};

bool read_fasta(const char* path, SeqSet& out) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  std::vector<char> buf(1 << 20);
  std::string line;
  out.off.clear();
  bool in_header = false;
  bool at_line_start = true;
  std::string header;
  auto finish_header = [&]() {
    // ID = first whitespace-delimited token after '>'
    size_t a = 0;
    while (a < header.size() && (header[a] == ' ' || header[a] == '\t')) ++a;
    size_t b = a;
    while (b < header.size() && !std::isspace((unsigned char)header[b])) ++b;
    out.ids.push_back(header.substr(a, b - a));
    out.off.push_back(out.res.size());
    header.clear();
  };
  size_t nread;
  while ((nread = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
    for (size_t k = 0; k < nread; ++k) {
      char c = buf[k];
      if (in_header) {
        if (c == '\n') {
          in_header = false;
          at_line_start = true;
          finish_header();
        } else if (c != '\r') {
          header.push_back(c);
        }
        continue;
      }
      if (c == '\n' || c == '\r') {
        at_line_start = true;
        continue;
      }
      if (at_line_start && c == '>') {
        in_header = true;
        at_line_start = false;
        continue;
      }
      at_line_start = false;
      if (out.ids.empty()) continue;  // residues before first header
      if (std::isspace((unsigned char)c) || c == '*' || c == '-' || c == '.') continue;
      if (!std::isalpha((unsigned char)c)) continue;
      out.res.push_back(g_code[(unsigned char)c]);
    }
  }
  if (in_header) finish_header();
  std::fclose(f);
  out.off.push_back(out.res.size());
  return true;
}

// ---------------------------------------------------------------------------
// Background frequencies and ungapped lambda
// ---------------------------------------------------------------------------
struct Background {
  double p[NSTD];
  double lambda_u;          // ungapped lambda of BLOSUM62 under p
  double joint[NSTD][NSTD];  // implied target frequencies q(a,b)
};

Background make_background(const SeqSet& db) {
  Background bg;
  double cnt[NSTD];
  for (int a = 0; a < NSTD; ++a) cnt[a] = 1.0;  // small pseudocount
  for (uint8_t r : db.res)
    if (r < NSTD) cnt[r] += 1.0;
  double tot = 0;
  for (int a = 0; a < NSTD; ++a) tot += cnt[a];
  for (int a = 0; a < NSTD; ++a) bg.p[a] = cnt[a] / tot;
  // Solve sum_ab p_a p_b exp(lambda s_ab) = 1 for lambda > 0 by bisection.
  auto f = [&](double lam) {
    double s = 0;
    for (int a = 0; a < NSTD; ++a)
      for (int b = 0; b < NSTD; ++b) s += bg.p[a] * bg.p[b] * std::exp(lam * BLOSUM62[a][b]);
    return s - 1.0;
  };
  double lo = 1e-4, hi = 2.0;
  for (int it = 0; it < 200; ++it) {
    double mid = 0.5 * (lo + hi);
    if (f(mid) > 0) hi = mid; else lo = mid;
  }
  bg.lambda_u = 0.5 * (lo + hi);
  double z = 0;
  for (int a = 0; a < NSTD; ++a)
    for (int b = 0; b < NSTD; ++b) {
      bg.joint[a][b] = bg.p[a] * bg.p[b] * std::exp(bg.lambda_u * BLOSUM62[a][b]);
      z += bg.joint[a][b];
    }
  for (int a = 0; a < NSTD; ++a)
    for (int b = 0; b < NSTD; ++b) bg.joint[a][b] /= z;
  return bg;
}

// ---------------------------------------------------------------------------
// Profiles: row-major scores prof[i*ALPHA + a] (int16)
// ---------------------------------------------------------------------------
struct Profile {
  int m = 0;
  std::vector<int16_t> s;  // m * ALPHA
  int gap_open = 11, gap_extend = 1;
  int scale = 1;
  std::vector<float> freq;  // m * NSTD column distributions (PSSMs only)
};

Profile blosum_profile(const uint8_t* q, int m, const Params& P) {
  Profile pr;
  pr.m = m;
  pr.s.resize((size_t)m * ALPHA);
  for (int i = 0; i < m; ++i)
    for (int a = 0; a < ALPHA; ++a) pr.s[(size_t)i * ALPHA + a] = BLOSUM62[q[i]][a];
  pr.gap_open = P.gap_open;
  pr.gap_extend = P.gap_extend;
  pr.scale = 1;
  return pr;
}

// Striped layout for the SIMD kernel: data[a][seg][lane], lane k / segment j
// holds query position k*segLen + j.
constexpr int LANES = 16;

struct Striped {
  int m = 0, segLen = 0;
  int16_t* data = nullptr;
  size_t cap = 0;
  ~Striped() { std::free(data); }
  void build(const Profile& pr) {
    m = pr.m;
    segLen = (m + LANES - 1) / LANES;
    if (segLen < 1) segLen = 1;
    size_t need = (size_t)ALPHA * segLen * LANES;
    if (need > cap) {
      std::free(data);
      data = (int16_t*)std::aligned_alloc(64, ((need * 2 + 63) / 64) * 64);
      cap = need;
    }
    for (int a = 0; a < ALPHA; ++a) {
      int16_t* d = data + (size_t)a * segLen * LANES;
      for (int j = 0; j < segLen; ++j)
        for (int k = 0; k < LANES; ++k) {
          int i = k * segLen + j;
          d[j * LANES + k] = (i < m) ? pr.s[(size_t)i * ALPHA + a] : (int16_t)-8;
        }
    }
  }
};

// ---------------------------------------------------------------------------
// Smith-Waterman kernels
// ---------------------------------------------------------------------------
int sw_scalar(const Profile& pr, const uint8_t* t, int n, std::vector<int>& Hbuf,
              std::vector<int>& Ebuf) {
  const int m = pr.m;
  const int gOE = pr.gap_open + pr.gap_extend, gE = pr.gap_extend;
  Hbuf.assign(m + 1, 0);
  Ebuf.assign(m + 1, 0);  // here: F along query for each column handled inline
  // Column-wise over target, rows over query.
  // H[i] holds H(i, j-1) before update; E[i] holds horizontal gap state E(i, j-1).
  int best = 0;
  for (int j = 0; j < n; ++j) {
    const int a = t[j];
    int diag = 0;  // H(i-1, j-1)
    int F = 0;     // vertical gap state
    int Hup = 0;   // H(i-1, j)
    for (int i = 1; i <= m; ++i) {
      int e = std::max(Ebuf[i] - gE, Hbuf[i] - gOE);
      F = std::max(F - gE, Hup - gOE);
      int h = diag + pr.s[(size_t)(i - 1) * ALPHA + a];
      h = std::max(h, e);
      h = std::max(h, F);
      h = std::max(h, 0);
      diag = Hbuf[i];
      Hbuf[i] = h;
      Ebuf[i] = e;
      Hup = h;
      if (h > best) best = h;
    }
  }
  return best;
}

__attribute__((target("avx2"))) inline __m256i shl16(__m256i a) {
  return _mm256_alignr_epi8(a, _mm256_permute2x128_si256(a, a, 0x08), 14);
}

__attribute__((target("avx2"))) int sw_avx2(const Striped& sp, int gap_open, int gap_extend,
                                             const uint8_t* t, int n, __m256i* ws) {
  const int segLen = sp.segLen;
  __m256i* pvHStore = ws;
  __m256i* pvHLoad = ws + segLen;
  __m256i* pvE = ws + 2 * segLen;
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vGapOE = _mm256_set1_epi16((short)(gap_open + gap_extend));
  const __m256i vGapE = _mm256_set1_epi16((short)gap_extend);
  const __m256i vNegInf = _mm256_set1_epi16((short)-32768);
  const __m256i vLane0Min = _mm256_setr_epi16((short)-32768, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  for (int j = 0; j < segLen; ++j) {
    pvHStore[j] = vZero;
    pvHLoad[j] = vZero;
    pvE[j] = vZero;
  }
  __m256i vMax = vZero;
  const __m256i* prof = (const __m256i*)sp.data;
  for (int c = 0; c < n; ++c) {
    const __m256i* vP = prof + (size_t)t[c] * segLen;
    __m256i vF = vNegInf;
    __m256i vH = shl16(pvHStore[segLen - 1]);
    __m256i* tmp = pvHLoad;
    pvHLoad = pvHStore;
    pvHStore = tmp;
    for (int j = 0; j < segLen; ++j) {
      vH = _mm256_adds_epi16(vH, _mm256_load_si256(vP + j));
      __m256i vE = _mm256_load_si256(pvE + j);
      vH = _mm256_max_epi16(vH, vE);
      vH = _mm256_max_epi16(vH, vF);
      vH = _mm256_max_epi16(vH, vZero);
      vMax = _mm256_max_epi16(vMax, vH);
      _mm256_store_si256(pvHStore + j, vH);
      __m256i vHg = _mm256_subs_epi16(vH, vGapOE);
      vE = _mm256_subs_epi16(vE, vGapE);
      _mm256_store_si256(pvE + j, _mm256_max_epi16(vE, vHg));
      vF = _mm256_subs_epi16(vF, vGapE);
      vF = _mm256_max_epi16(vF, vHg);
      vH = _mm256_load_si256(pvHLoad + j);
    }
    // Lazy-F correction (Farrar 2007).
    vF = _mm256_or_si256(shl16(vF), vLane0Min);
    int j = 0;
    while (true) {
      __m256i vHs = _mm256_load_si256(pvHStore + j);
      __m256i vHg = _mm256_subs_epi16(vHs, vGapOE);
      __m256i cmp = _mm256_cmpgt_epi16(vF, vHg);
      if (_mm256_movemask_epi8(cmp) == 0) break;
      vHs = _mm256_max_epi16(vHs, vF);
      _mm256_store_si256(pvHStore + j, vHs);
      vHg = _mm256_subs_epi16(vHs, vGapOE);
      _mm256_store_si256(pvE + j, _mm256_max_epi16(_mm256_load_si256(pvE + j), vHg));
      vF = _mm256_subs_epi16(vF, vGapE);
      if (++j >= segLen) {
        j = 0;
        vF = _mm256_or_si256(shl16(vF), vLane0Min);
      }
    }
  }
  __m128i m8 = _mm_max_epi16(_mm256_castsi256_si128(vMax), _mm256_extracti128_si256(vMax, 1));
  m8 = _mm_max_epi16(m8, _mm_srli_si128(m8, 8));
  m8 = _mm_max_epi16(m8, _mm_srli_si128(m8, 4));
  m8 = _mm_max_epi16(m8, _mm_srli_si128(m8, 2));
  return (int)(short)_mm_extract_epi16(m8, 0);
}

bool g_has_avx2 = false;

// ---------------------------------------------------------------------------
// Smith-Waterman with traceback (for profile construction)
// col[i] = target residue aligned to query position i, GAPC for a deletion,
// -1 outside the aligned region.
// ---------------------------------------------------------------------------
constexpr int8_t GAPC = 25;

int sw_traceback(const Profile& pr, const uint8_t* t, int n, std::vector<int8_t>& col,
                 std::vector<uint8_t>& dir, std::vector<int>& Hb, std::vector<int>& Eb) {
  const int m = pr.m;
  const int gOE = pr.gap_open + pr.gap_extend, gE = pr.gap_extend;
  col.assign(m, -1);
  dir.resize((size_t)m * n);
  Hb.assign(m + 1, 0);
  Eb.assign(m + 1, -1000000);
  int best = 0, bi = -1, bj = -1;
  for (int j = 0; j < n; ++j) {
    const int a = t[j];
    int diag = 0, F = -1000000, Hup = 0;
    for (int i = 1; i <= m; ++i) {
      uint8_t d = 0;
      int eo = Hb[i] - gOE, ee = Eb[i] - gE;
      int e;
      if (ee > eo) { e = ee; d |= 4; } else { e = eo; }
      int fo = Hup - gOE, fe = F - gE;
      if (fe > fo) { F = fe; d |= 8; } else { F = fo; }
      int h = diag + pr.s[(size_t)(i - 1) * ALPHA + a];
      int src = 1;
      if (e > h) { h = e; src = 2; }
      if (F > h) { h = F; src = 3; }
      if (h <= 0) { h = 0; src = 0; }
      d |= (uint8_t)src;
      dir[(size_t)(i - 1) * n + j] = d;
      diag = Hb[i];
      Hb[i] = h;
      Eb[i] = e;
      Hup = h;
      if (h > best) { best = h; bi = i - 1; bj = j; }
    }
  }
  if (bi < 0) return 0;
  int i = bi, j = bj, state = 0;  // 0=H, 1=E, 2=F
  while (i >= 0 && j >= 0) {
    uint8_t d = dir[(size_t)i * n + j];
    if (state == 0) {
      int src = d & 3;
      if (src == 0) break;
      if (src == 1) { col[i] = (int8_t)t[j]; --i; --j; }
      else if (src == 2) state = 1;
      else state = 2;
    } else if (state == 1) {  // horizontal: target residue j inserted
      bool ext = d & 4;
      --j;
      if (!ext) state = 0;
    } else {  // vertical: query residue i against a gap
      bool ext = d & 8;
      col[i] = GAPC;
      --i;
      if (!ext) state = 0;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// PSSM construction (query-anchored multiple alignment, Henikoff weights,
// substitution-matrix pseudocounts; after Altschul et al. 1997)
// ---------------------------------------------------------------------------
Profile build_pssm(const uint8_t* q, int m, const std::vector<std::vector<int8_t>>& cols,
                   const std::vector<double>& sigw, const Background& bg, const Params& P) {
  const int nseq = (int)cols.size() + 1;  // query is sequence 0
  auto res_at = [&](int s, int i) -> int {
    if (s == 0) return q[i];
    return cols[s - 1][i];
  };
  // Henikoff position-based weights, averaged over each sequence's covered columns.
  std::vector<double> w(nseq, 0.0);
  std::vector<int> covered(nseq, 0);
  int cnt[ALPHA + 2];
  for (int i = 0; i < m; ++i) {
    std::memset(cnt, 0, sizeof(cnt));
    int distinct = 0;
    for (int s = 0; s < nseq; ++s) {
      int r = res_at(s, i);
      if (r < 0) continue;
      if (cnt[r]++ == 0) ++distinct;
    }
    for (int s = 0; s < nseq; ++s) {
      int r = res_at(s, i);
      if (r < 0) continue;
      w[s] += 1.0 / ((double)distinct * cnt[r]);
      covered[s]++;
    }
  }
  for (int s = 0; s < nseq; ++s) w[s] = covered[s] ? w[s] / covered[s] : 0.0;
  for (int s = 1; s < nseq; ++s) w[s] *= sigw[s - 1];
  if (P.qweight > 0 && nseq > 1) {
    double others = 0;
    for (int s = 1; s < nseq; ++s) others += w[s];
    double need = P.qweight / (1.0 - P.qweight) * others;
    if (w[0] < need) w[0] = need;
  }

  Profile pr;
  pr.m = m;
  pr.s.resize((size_t)m * ALPHA);
  const int sc = std::max(1, P.pssm_scale);
  pr.scale = sc;
  pr.gap_open = (P.pssm_gap_open >= 0 ? P.pssm_gap_open : P.gap_open) * sc;
  pr.gap_extend = (P.pssm_gap_extend >= 0 ? P.pssm_gap_extend : P.gap_extend) * sc;
  double f[NSTD], g[NSTD];
  pr.freq.resize((size_t)m * NSTD);
  for (int i = 0; i < m; ++i) {
    double tot = 0;
    std::fill(f, f + NSTD, 0.0);
    int seen[NSTD] = {0};
    int distinct = 0;
    for (int s = 0; s < nseq; ++s) {
      int r = res_at(s, i);
      if (r < 0 || r >= NSTD) continue;  // gaps and ambiguous residues skipped
      f[r] += w[s];
      tot += w[s];
      if (!seen[r]) { seen[r] = 1; ++distinct; }
    }
    double alpha = 0;
    if (tot > 0) {
      for (int a = 0; a < NSTD; ++a) f[a] /= tot;
      if (P.alpha_mode == 1) {
        double h = 0;
        for (int a = 0; a < NSTD; ++a)
          if (f[a] > 0) h -= f[a] * std::log(f[a]);
        alpha = std::exp(h) - 1.0;
      } else {
        alpha = std::max(0, distinct - 1);
      }
      alpha *= P.alpha_mult;
    } else {
      // Query residue ambiguous and no aligned residues: fall back to background.
      for (int a = 0; a < NSTD; ++a) f[a] = bg.p[a];
    }
    for (int a = 0; a < NSTD; ++a) {
      double s = 0;
      for (int b = 0; b < NSTD; ++b) s += f[b] * bg.joint[a][b] / bg.p[b];
      g[a] = s;
    }
    double sumQ = 0, Q[NSTD];
    for (int a = 0; a < NSTD; ++a) {
      Q[a] = (alpha * f[a] + P.beta * g[a]) / (alpha + P.beta);
      sumQ += Q[a];
    }
    for (int a = 0; a < NSTD; ++a) pr.freq[(size_t)i * NSTD + a] = (float)(Q[a] / sumQ);
    int16_t* row = &pr.s[(size_t)i * ALPHA];
    double avg = 0;
    for (int a = 0; a < NSTD; ++a) {
      double v = std::log(Q[a] / sumQ / bg.p[a]) / bg.lambda_u * sc;
      int iv = (int)std::lround(v);
      iv = std::max(-30 * sc, std::min(30 * sc, iv));
      row[a] = (int16_t)iv;
      avg += bg.p[a] * v;
    }
    // B = N/D, Z = Q/E, X = expectation, * = stop
    row[20] = (int16_t)std::lround(0.5 * (row[2] + row[3]));
    row[21] = (int16_t)std::lround(0.5 * (row[5] + row[6]));
    row[22] = (int16_t)std::min(-1 * sc, (int)std::lround(avg));
    row[23] = (int16_t)(-4 * sc);
  }
  return pr;
}

// ---------------------------------------------------------------------------
// Deterministic RNG and doublet-preserving shuffle (Altschul & Erickson 1985):
// a random Eulerian path through the residue-transition multigraph, with the
// last exit edges of each vertex forming a random arborescence (Wilson's
// algorithm) rooted at the final residue.
// ---------------------------------------------------------------------------
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
};

inline uint64_t mix3(uint64_t a, uint64_t b, uint64_t c) {
  Rng r(a * 0x100000001B3ULL ^ (b + 0x632BE59BD9B4E019ULL) * 0x9E3779B97F4A7C15ULL ^ c);
  r.next();
  return r.next();
}

void doublet_shuffle(const uint8_t* s, int n, uint8_t* out, Rng& rng, std::vector<uint8_t>& E) {
  if (n < 3) {
    std::memcpy(out, s, n);
    return;
  }
  int cnt[ALPHA] = {0};
  for (int i = 0; i + 1 < n; ++i) cnt[s[i]]++;
  int start[ALPHA + 1];
  start[0] = 0;
  for (int a = 0; a < ALPHA; ++a) start[a + 1] = start[a] + cnt[a];
  E.resize(n - 1);
  int pos[ALPHA];
  for (int a = 0; a < ALPHA; ++a) pos[a] = start[a];
  for (int i = 0; i + 1 < n; ++i) E[pos[s[i]]++] = s[i + 1];
  const int root = s[n - 1];
  bool in_tree[ALPHA] = {false};
  int last_idx[ALPHA], nextv[ALPHA];
  in_tree[root] = true;
  for (int v = 0; v < ALPHA; ++v) {
    if (cnt[v] == 0 || in_tree[v]) continue;
    int u = v;
    while (!in_tree[u]) {
      int k = (int)rng.below((uint32_t)cnt[u]);
      last_idx[u] = start[u] + k;
      nextv[u] = E[start[u] + k];
      u = nextv[u];
    }
    u = v;
    while (!in_tree[u]) {
      in_tree[u] = true;
      u = nextv[u];
    }
  }
  for (int v = 0; v < ALPHA; ++v) {
    if (cnt[v] == 0) continue;
    int b = start[v], e = start[v] + cnt[v];
    if (v != root) {
      std::swap(E[last_idx[v]], E[e - 1]);
      --e;
    }
    for (int i = e - 1; i > b; --i) {
      int j = b + (int)rng.below((uint32_t)(i - b + 1));
      std::swap(E[i], E[j]);
    }
  }
  int used[ALPHA] = {0};
  int u = s[0];
  out[0] = s[0];
  for (int i = 1; i < n; ++i) {
    if (used[u] >= cnt[u]) {  // cannot happen for a valid arborescence; be safe
      std::memcpy(out, s, n);
      return;
    }
    out[i] = E[start[u] + used[u]++];
    u = out[i];
  }
}

// ---------------------------------------------------------------------------
// Local Forward score (log of the summed odds of all local alignments) for a
// profile with affine gaps, in scaled probability space. Returns natural log.
// emis[i*ALPHA+a] = exp(lambda * s_i(a)); delta/eps = gap open/extend odds.
// ---------------------------------------------------------------------------
double forward_score(const std::vector<double>& emis, int m, const uint8_t* t, int n, double delta,
                     double eps, std::vector<double>& buf, bool glocal) {
  buf.assign((size_t)3 * (m + 1), 0.0);
  double* Mp = buf.data();          // M(i, j-1)
  double* Xp = Mp + (m + 1);        // X(i, j-1) (query residue vs gap)
  double* Yp = Xp + (m + 1);        // Y(i, j-1) (target residue vs gap)
  double logscale = 0.0, total = 0.0, start = 1.0;
  for (int j = 0; j < n; ++j) {
    const int a = t[j];
    double diag = 0.0;   // M+X+Y at (i-1, j-1)
    double mup = 0.0, xup = 0.0;  // M(i-1, j), X(i-1, j)
    double colmax = 0.0;
    for (int i = 1; i <= m; ++i) {
      double mprev = Mp[i], xprev = Xp[i], yprev = Yp[i];
      double st = (!glocal || i == 1) ? start : 0.0;
      double mv = emis[(size_t)(i - 1) * ALPHA + a] * (st + diag);
      double xv = (glocal && i == 1) ? start * delta : mup * delta + xup * eps;
      double yv = mprev * delta + yprev * eps;
      diag = mprev + xprev + yprev;
      Mp[i] = mv;
      Xp[i] = xv;
      Yp[i] = yv;
      mup = mv;
      xup = xv;
      if (!glocal) total += mv;
      else if (i == m) total += mv + xv;
      double c = mv + xv + yv;
      if (c > colmax) colmax = c;
    }
    if (colmax > 1e150) {
      double inv = 1.0 / colmax;
      for (int i = 1; i <= m; ++i) {
        Mp[i] *= inv;
        Xp[i] *= inv;
        Yp[i] *= inv;
      }
      total *= inv;
      start *= inv;
      logscale += std::log(colmax);
    }
  }
  if (total <= 0) return -1e30;
  return std::log(total) + logscale;
}

// AVX2 Forward over 8 equal-length sequences at once (one per float lane).
// emis: float table m*ALPHA; buf: 3*(m+1) __m256; out[l] = natural-log score.
__attribute__((target("avx2,fma"))) void forward8(const float* emis, int m,
                                                   const uint8_t* const* seqs, int n, float delta,
                                                   float eps, __m256* buf, double* out,
                                                   bool glocal) {
  __m256* Mp = buf;
  __m256* Xp = buf + (m + 1);
  __m256* Yp = buf + 2 * (m + 1);
  const __m256 vz = _mm256_setzero_ps();
  for (int i = 0; i <= m; ++i) {
    Mp[i] = vz;
    Xp[i] = vz;
    Yp[i] = vz;
  }
  const __m256 vdelta = _mm256_set1_ps(delta), veps = _mm256_set1_ps(eps);
  __m256 total = vz, start = _mm256_set1_ps(1.0f);
  double logscale[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  alignas(32) int idx[8];
  alignas(32) float cm[8], inv[8];
  for (int j = 0; j < n; ++j) {
    for (int l = 0; l < 8; ++l) idx[l] = seqs[l][j];
    const __m256i vidx = _mm256_load_si256((const __m256i*)idx);
    __m256 diag = vz, mup = vz, xup = vz, colmax = vz;
    const float* row = emis;
    if (!glocal) {
      for (int i = 1; i <= m; ++i, row += ALPHA) {
        __m256 e = _mm256_i32gather_ps(row, vidx, 4);
        __m256 mprev = Mp[i], xprev = Xp[i], yprev = Yp[i];
        __m256 mv = _mm256_mul_ps(e, _mm256_add_ps(start, diag));
        __m256 xv = _mm256_fmadd_ps(mup, vdelta, _mm256_mul_ps(xup, veps));
        __m256 yv = _mm256_fmadd_ps(mprev, vdelta, _mm256_mul_ps(yprev, veps));
        diag = _mm256_add_ps(_mm256_add_ps(mprev, xprev), yprev);
        Mp[i] = mv;
        Xp[i] = xv;
        Yp[i] = yv;
        mup = mv;
        xup = xv;
        total = _mm256_add_ps(total, mv);
        colmax = _mm256_max_ps(colmax, _mm256_add_ps(_mm256_add_ps(mv, xv), yv));
      }
    } else {
      // Query-global, target-local: start at query position 1 (match or
      // deletion), end at position m.
      for (int i = 1; i <= m; ++i, row += ALPHA) {
        __m256 e = _mm256_i32gather_ps(row, vidx, 4);
        __m256 mprev = Mp[i], xprev = Xp[i], yprev = Yp[i];
        __m256 mv, xv;
        if (i == 1) {
          mv = _mm256_mul_ps(e, start);
          xv = _mm256_mul_ps(start, vdelta);
        } else {
          mv = _mm256_mul_ps(e, diag);
          xv = _mm256_fmadd_ps(mup, vdelta, _mm256_mul_ps(xup, veps));
        }
        __m256 yv = _mm256_fmadd_ps(mprev, vdelta, _mm256_mul_ps(yprev, veps));
        diag = _mm256_add_ps(_mm256_add_ps(mprev, xprev), yprev);
        Mp[i] = mv;
        Xp[i] = xv;
        Yp[i] = yv;
        mup = mv;
        xup = xv;
        if (i == m) total = _mm256_add_ps(total, _mm256_add_ps(mv, xv));
        colmax = _mm256_max_ps(colmax, _mm256_add_ps(_mm256_add_ps(mv, xv), yv));
      }
    }
    _mm256_store_ps(cm, colmax);
    bool any = false;
    for (int l = 0; l < 8; ++l) {
      if (cm[l] > 1e18f) {
        inv[l] = 1.0f / cm[l];
        logscale[l] += std::log((double)cm[l]);
        any = true;
      } else {
        inv[l] = 1.0f;
      }
    }
    if (any) {
      const __m256 vinv = _mm256_load_ps(inv);
      for (int i = 1; i <= m; ++i) {
        Mp[i] = _mm256_mul_ps(Mp[i], vinv);
        Xp[i] = _mm256_mul_ps(Xp[i], vinv);
        Yp[i] = _mm256_mul_ps(Yp[i], vinv);
      }
      total = _mm256_mul_ps(total, vinv);
      start = _mm256_mul_ps(start, vinv);
    }
  }
  alignas(32) float tt[8];
  _mm256_store_ps(tt, total);
  for (int l = 0; l < 8; ++l) out[l] = (tt[l] > 0) ? std::log((double)tt[l]) + logscale[l] : -1e30;
}

// Column distributions implied by BLOSUM62 for a plain sequence:
// freq[i][a] = q(a | s_i); background for non-standard residues.
void blosum_freq(const uint8_t* q, int m, const Background& bg, std::vector<float>& freq) {
  freq.resize((size_t)m * NSTD);
  for (int i = 0; i < m; ++i) {
    float* row = &freq[(size_t)i * NSTD];
    int b = q[i];
    if (b < NSTD) {
      double z = 0;
      for (int a = 0; a < NSTD; ++a) z += bg.joint[a][b];
      for (int a = 0; a < NSTD; ++a) row[a] = (float)(bg.joint[a][b] / z);
    } else {
      for (int a = 0; a < NSTD; ++a) row[a] = (float)bg.p[a];
    }
  }
}

// Doublet-preserving shuffle that returns source positions: residue k of the
// shuffled sequence is s[pos[k]]. Same Eulerian-walk construction as above.
void doublet_shuffle_pos(const uint8_t* s, int n, int32_t* pos_out, Rng& rng,
                         std::vector<int32_t>& Ep) {
  if (n < 3) {
    for (int i = 0; i < n; ++i) pos_out[i] = i;
    return;
  }
  int cnt[ALPHA] = {0};
  for (int i = 0; i + 1 < n; ++i) cnt[s[i]]++;
  int start[ALPHA + 1];
  start[0] = 0;
  for (int a = 0; a < ALPHA; ++a) start[a + 1] = start[a] + cnt[a];
  Ep.resize(n - 1);
  int fill[ALPHA];
  for (int a = 0; a < ALPHA; ++a) fill[a] = start[a];
  for (int i = 0; i + 1 < n; ++i) Ep[fill[s[i]]++] = i + 1;
  const int root = s[n - 1];
  bool in_tree[ALPHA] = {false};
  int last_idx[ALPHA], nextv[ALPHA];
  in_tree[root] = true;
  for (int v = 0; v < ALPHA; ++v) {
    if (cnt[v] == 0 || in_tree[v]) continue;
    int u = v;
    while (!in_tree[u]) {
      int k = (int)rng.below((uint32_t)cnt[u]);
      last_idx[u] = start[u] + k;
      nextv[u] = s[Ep[start[u] + k]];
      u = nextv[u];
    }
    u = v;
    while (!in_tree[u]) {
      in_tree[u] = true;
      u = nextv[u];
    }
  }
  for (int v = 0; v < ALPHA; ++v) {
    if (cnt[v] == 0) continue;
    int b = start[v], e = start[v] + cnt[v];
    if (v != root) {
      std::swap(Ep[last_idx[v]], Ep[e - 1]);
      --e;
    }
    for (int i = e - 1; i > b; --i) {
      int j = b + (int)rng.below((uint32_t)(i - b + 1));
      std::swap(Ep[i], Ep[j]);
    }
  }
  int used[ALPHA] = {0};
  int u = s[0];
  pos_out[0] = 0;
  for (int i = 1; i < n; ++i) {
    if (used[u] >= cnt[u]) {  // cannot happen for a valid arborescence
      for (int k = 0; k < n; ++k) pos_out[k] = k;
      return;
    }
    int p = Ep[start[u] + used[u]++];
    pos_out[i] = p;
    u = s[p];
  }
}

// Local Forward over a precomputed emission-odds matrix O (m x n, row-major)
// with the target columns visited in the order perm[0..n-1].
double forward_matrix(const float* O, int m, int n, const int32_t* perm, double delta, double eps,
                      std::vector<double>& buf) {
  buf.assign((size_t)3 * (m + 1), 0.0);
  double* Mp = buf.data();
  double* Xp = Mp + (m + 1);
  double* Yp = Xp + (m + 1);
  double logscale = 0.0, total = 0.0, start = 1.0;
  for (int j = 0; j < n; ++j) {
    const int col = perm[j];
    double diag = 0.0, mup = 0.0, xup = 0.0, colmax = 0.0;
    for (int i = 1; i <= m; ++i) {
      double mprev = Mp[i], xprev = Xp[i], yprev = Yp[i];
      double mv = (double)O[(size_t)(i - 1) * n + col] * (start + diag);
      double xv = mup * delta + xup * eps;
      double yv = mprev * delta + yprev * eps;
      diag = mprev + xprev + yprev;
      Mp[i] = mv;
      Xp[i] = xv;
      Yp[i] = yv;
      mup = mv;
      xup = xv;
      total += mv;
      double c = mv + xv + yv;
      if (c > colmax) colmax = c;
    }
    if (colmax > 1e150) {
      double inv = 1.0 / colmax;
      for (int i = 1; i <= m; ++i) {
        Mp[i] *= inv;
        Xp[i] *= inv;
        Yp[i] *= inv;
      }
      total *= inv;
      start *= inv;
      logscale += std::log(colmax);
    }
  }
  if (total <= 0) return -1e30;
  return std::log(total) + logscale;
}

// AVX2 version: 8 column orders (lanes) over the same emission matrix.
__attribute__((target("avx2,fma"))) void forward8_matrix(const float* O, int m, int n,
                                                          const int32_t* const* perms,
                                                          float delta, float eps, __m256* buf,
                                                          double* out) {
  __m256* Mp = buf;
  __m256* Xp = buf + (m + 1);
  __m256* Yp = buf + 2 * (m + 1);
  const __m256 vz = _mm256_setzero_ps();
  for (int i = 0; i <= m; ++i) {
    Mp[i] = vz;
    Xp[i] = vz;
    Yp[i] = vz;
  }
  const __m256 vdelta = _mm256_set1_ps(delta), veps = _mm256_set1_ps(eps);
  __m256 total = vz, start = _mm256_set1_ps(1.0f);
  double logscale[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  alignas(32) int idx[8];
  alignas(32) float cm[8], inv[8];
  for (int j = 0; j < n; ++j) {
    for (int l = 0; l < 8; ++l) idx[l] = perms[l][j];
    const __m256i vidx = _mm256_load_si256((const __m256i*)idx);
    __m256 diag = vz, mup = vz, xup = vz, colmax = vz;
    const float* row = O;
    for (int i = 1; i <= m; ++i, row += n) {
      __m256 e = _mm256_i32gather_ps(row, vidx, 4);
      __m256 mprev = Mp[i], xprev = Xp[i], yprev = Yp[i];
      __m256 mv = _mm256_mul_ps(e, _mm256_add_ps(start, diag));
      __m256 xv = _mm256_fmadd_ps(mup, vdelta, _mm256_mul_ps(xup, veps));
      __m256 yv = _mm256_fmadd_ps(mprev, vdelta, _mm256_mul_ps(yprev, veps));
      diag = _mm256_add_ps(_mm256_add_ps(mprev, xprev), yprev);
      Mp[i] = mv;
      Xp[i] = xv;
      Yp[i] = yv;
      mup = mv;
      xup = xv;
      total = _mm256_add_ps(total, mv);
      colmax = _mm256_max_ps(colmax, _mm256_add_ps(_mm256_add_ps(mv, xv), yv));
    }
    _mm256_store_ps(cm, colmax);
    bool any = false;
    for (int l = 0; l < 8; ++l) {
      if (cm[l] > 1e18f) {
        inv[l] = 1.0f / cm[l];
        logscale[l] += std::log((double)cm[l]);
        any = true;
      } else {
        inv[l] = 1.0f;
      }
    }
    if (any) {
      const __m256 vinv = _mm256_load_ps(inv);
      for (int i = 1; i <= m; ++i) {
        Mp[i] = _mm256_mul_ps(Mp[i], vinv);
        Xp[i] = _mm256_mul_ps(Xp[i], vinv);
        Yp[i] = _mm256_mul_ps(Yp[i], vinv);
      }
      total = _mm256_mul_ps(total, vinv);
      start = _mm256_mul_ps(start, vinv);
    }
  }
  alignas(32) float tt[8];
  _mm256_store_ps(tt, total);
  for (int l = 0; l < 8; ++l) out[l] = (tt[l] > 0) ? std::log((double)tt[l]) + logscale[l] : -1e30;
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------
struct Stats {
  double lambda, logK;
};

inline double evalue_of(double score, int scale, int m, int n, double db_res, size_t db_n,
                        const Params& P) {
  double lam = P.lambda_g / scale;
  double logE;
  if (P.len_mode == 0)
    logE = std::log(P.k_g) + std::log((double)m) + std::log(db_res) - lam * score;
  else
    logE = std::log(P.k_g) + std::log((double)m) + std::log((double)std::max(n, 1)) +
           std::log((double)db_n) - lam * score;
  return logE;  // natural log of E
}

inline double bits_of(double score, int scale, const Params& P) {
  return (P.lambda_g / scale * score - std::log(P.k_g)) / std::log(2.0);
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------
struct Hit {
  double ev;     // printed E-value (parsed back)
  double bits;   // printed bit score (parsed back)
  int target;
  char evs[32];
  char bss[32];
};

struct Engine {
  const SeqSet& Q;
  const SeqSet& D;
  const Params& P;
  Background bg;
  double db_res = 0;
  std::vector<int> self_index;  // db index of query's own ID, or -1
  std::vector<int> target_canon;     // first db index carrying the same ID
  std::vector<char> target_has_dup;  // ID occurs more than once in the db
  std::vector<char> query_dup;       // query ID already used by an earlier query
  std::vector<std::string> out_text;
  FILE* out = nullptr;
  std::vector<std::vector<float>> tfreq;  // per-database-sequence profile columns (pp mode)
  std::vector<std::vector<int>> tmem;     // sorted members of each target profile (pp mode)
  std::vector<int32_t> tri;  // database-vs-database BLOSUM62 scores, strict upper triangle
  size_t tri_index(size_t a, size_t b) const {  // a < b
    const size_t N = D.size();
    return a * (2 * N - a - 1) / 2 + (b - a - 1);
  }

  Engine(const SeqSet& q, const SeqSet& d, const Params& p) : Q(q), D(d), P(p) {
    bg = make_background(D);
    db_res = (double)D.res.size();
    out_text.resize(Q.size());
  }

  struct ThreadWS {
    Striped sp;
    __m256i* ws = nullptr;
    size_t ws_cap = 0;
    std::vector<int> H, E;
    std::vector<uint8_t> dir;
    std::vector<uint8_t> shuf, edges, shufs;
    std::vector<int32_t> perms, epos;
    std::vector<float> omat;
    std::vector<float> tfx;  // leave-one-out target profile columns
    __m256* fbuf = nullptr;
    size_t fcap = 0;
    ~ThreadWS() {
      std::free(ws);
      std::free(fbuf);
    }
    void ensure(int segLen) {
      size_t need = (size_t)segLen * 3;
      if (need > ws_cap) {
        std::free(ws);
        size_t bytes = ((need * sizeof(__m256i) + 63) / 64) * 64;
        ws = (__m256i*)std::aligned_alloc(64, bytes);
        ws_cap = need;
      }
    }
  };

  void score_all(const Profile& pr, ThreadWS& T, std::vector<int>& scores) {
    const size_t nd = D.size();
    scores.assign(nd, 0);
    if (g_has_avx2) {
      T.sp.build(pr);
      T.ensure(T.sp.segLen);
      for (size_t t = 0; t < nd; ++t) {
        int n = D.len(t);
        if (n == 0) continue;
        int s = sw_avx2(T.sp, pr.gap_open, pr.gap_extend, D.seq(t), n, T.ws);
        if (s >= 32000) s = sw_scalar(pr, D.seq(t), n, T.H, T.E);
        scores[t] = s;
      }
    } else {
      for (size_t t = 0; t < nd; ++t) {
        int n = D.len(t);
        if (n == 0) continue;
        scores[t] = sw_scalar(pr, D.seq(t), n, T.H, T.E);
      }
    }
  }

  // Score one sequence with the profile whose striped form is in T.sp.
  int align_one(const Profile& pr, ThreadWS& T, const uint8_t* t, int n) {
    if (n == 0) return 0;
    if (g_has_avx2) {
      int s = sw_avx2(T.sp, pr.gap_open, pr.gap_extend, t, n, T.ws);
      if (s >= 32000) s = sw_scalar(pr, t, n, T.H, T.E);
      return s;
    }
    return sw_scalar(pr, t, n, T.H, T.E);
  }

  // Recalibrate the E-values of the top candidates against doublet-shuffled
  // versions of each target (Gumbel location from the shuffle mean, fixed lambda).
  void shuffle_calibrate(size_t qi, int round, const Profile& pr, ThreadWS& T,
                         const std::vector<int>& scores, std::vector<double>& logE, int self) {
    if (P.shuf_n <= 0 || P.shuf_k <= 0) return;
    const size_t nd = D.size();
    std::vector<std::pair<double, int>> cand;
    cand.reserve(nd);
    for (size_t t = 0; t < nd; ++t)
      if ((int)t != self && D.len(t) > 0) cand.push_back({logE[t], (int)t});
    size_t k = std::min(cand.size(), (size_t)P.shuf_k);
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
    const double lam = P.lambda_g / pr.scale;
    const double log_nd = std::log((double)nd);
    for (size_t c = 0; c < k; ++c) {
      int t = cand[c].second;
      int n = D.len(t);
      T.shuf.resize(n);
      Rng rng(mix3(qi, (uint64_t)t, (uint64_t)round));
      double sum = 0;
      for (int r = 0; r < P.shuf_n; ++r) {
        doublet_shuffle(D.seq(t), n, T.shuf.data(), rng, T.edges);
        sum += align_one(pr, T, T.shuf.data(), n);
      }
      double mean = sum / P.shuf_n;
      double mu = mean - 0.5772156649015329 / lam;
      double x = lam * (scores[t] - mu);
      double logp = (x > 30) ? -x : std::log(-std::expm1(-std::exp(-x)));
      double corrected = logp + log_nd;
      logE[t] = (P.shuf_mode == 0) ? corrected : std::max(logE[t], corrected);
    }
  }

  // Replace E-values of the top candidates with Forward-score E-values,
  // calibrated against doublet shuffles of each target (Gumbel fit per query).
  // fwd_mode 0: local Forward; 1: query-global/target-local ("glocal");
  // 2: both, taking the better p-value with a Bonferroni factor of 2.
  void forward_calibrate(size_t qi, const Profile& pr, ThreadWS& T, std::vector<double>& logE,
                         int self, bool final_round, int k_override = -1, int n_override = -1) {
    const size_t nd = D.size();
    int nshuf = (!final_round && P.fwd_n_early > 0) ? P.fwd_n_early : P.fwd_n;
    if (n_override > 0) nshuf = n_override;
    const size_t kmax = (k_override > 0) ? (size_t)k_override : (size_t)P.fwd_k;
    if (nshuf < 2) return;
    const double temp = (!final_round && P.fwd_temp_early > 0) ? P.fwd_temp_early : P.fwd_temp;
    const double lam = temp * bg.lambda_u / pr.scale;
    std::vector<double> emis((size_t)pr.m * ALPHA);
    for (size_t z = 0; z < emis.size(); ++z) emis[z] = std::exp(lam * pr.s[z]);
    const double delta = std::exp(-lam * (pr.gap_open + pr.gap_extend));
    const double eps = std::exp(-lam * pr.gap_extend);
    std::vector<std::pair<double, int>> cand;
    for (size_t t = 0; t < nd; ++t)
      if ((int)t != self && D.len(t) > 0) cand.push_back({logE[t], (int)t});
    const size_t k = std::min(cand.size(), kmax);
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
    std::vector<float> emisf;
    if (g_has_avx2) {
      emisf.assign(emis.begin(), emis.end());
      size_t need = (size_t)3 * (pr.m + 1);
      if (need > T.fcap) {
        std::free(T.fbuf);
        T.fbuf = (__m256*)std::aligned_alloc(64, ((need * sizeof(__m256) + 63) / 64) * 64);
        T.fcap = need;
      }
    }
    const int nmodes = (P.fwd_mode == 2) ? 2 : 1;
    std::vector<double> real_sc((size_t)nmodes * k), mean_sc((size_t)nmodes * k);
    double ss[2] = {0.0, 0.0};
    long dof = 0;
    std::vector<double> vals(nshuf), fb;
    for (size_t c = 0; c < k; ++c) {
      const int t = cand[c].second;
      const int n = D.len(t);
      // Sequence 0 is the real target, 1..nshuf are doublet shuffles.
      Rng rng(mix3(qi, (uint64_t)t, 1000003ULL));
      const int total_seqs = 1 + nshuf;
      T.shufs.resize((size_t)total_seqs * n);
      std::memcpy(T.shufs.data(), D.seq(t), n);
      for (int r = 0; r < nshuf; ++r)
        doublet_shuffle(D.seq(t), n, T.shufs.data() + (size_t)(r + 1) * n, rng, T.edges);
      for (int md = 0; md < nmodes; ++md) {
        const bool glocal = (P.fwd_mode == 1) || (md == 1);
        double real = 0;
        if (g_has_avx2) {
          double outv[8];
          const uint8_t* ptrs[8];
          for (int b = 0; b < total_seqs; b += 8) {
            for (int l = 0; l < 8; ++l)
              ptrs[l] = T.shufs.data() + (size_t)std::min(b + l, total_seqs - 1) * n;
            forward8(emisf.data(), pr.m, ptrs, n, (float)delta, (float)eps, T.fbuf, outv, glocal);
            for (int l = 0; l < 8 && b + l < total_seqs; ++l) {
              if (b + l == 0) real = outv[l];
              else vals[b + l - 1] = outv[l];
            }
          }
        } else {
          real = forward_score(emis, pr.m, T.shufs.data(), n, delta, eps, fb, glocal);
          for (int r = 0; r < nshuf; ++r)
            vals[r] = forward_score(emis, pr.m, T.shufs.data() + (size_t)(r + 1) * n, n, delta,
                                    eps, fb, glocal);
        }
        double sum = 0;
        for (int r = 0; r < nshuf; ++r) sum += vals[r];
        const double mean = sum / nshuf;
        for (int r = 0; r < nshuf; ++r) ss[md] += (vals[r] - mean) * (vals[r] - mean);
        real_sc[(size_t)md * k + c] = real;
        mean_sc[(size_t)md * k + c] = mean;
      }
      dof += nshuf - 1;
    }
    // Gumbel lambda per mode from the pooled within-target variance of the
    // shuffled scores; location per target from its own shuffle mean.
    double lamF[2] = {1.0, 1.0};
    for (int md = 0; md < nmodes; ++md)
      if (dof > 10 && ss[md] > 0)
        lamF[md] = std::max(0.25, std::min(4.0, 3.14159265358979 / std::sqrt(6.0 * ss[md] / dof)));
    auto gumbel_logp = [](double x) { return (x > 30) ? -x : std::log(-std::expm1(-std::exp(-x))); };
    const double log_nd = std::log((double)nd);
    for (size_t c = 0; c < k; ++c) {
      double best = 0.0;
      for (int md = 0; md < nmodes; ++md) {
        const double tau = mean_sc[(size_t)md * k + c] - 0.5772156649015329 / lamF[md];
        const double lp = gumbel_logp(lamF[md] * (real_sc[(size_t)md * k + c] - tau));
        best = (md == 0) ? lp : std::min(best, lp);
      }
      if (nmodes == 2) best = std::min(0.0, best + std::log(2.0));
      logE[cand[c].second] = best + log_nd;
    }
  }

  // One-round profile of database sequence t (scan, Forward calibration,
  // inclusion, PSSM); stores its column distributions in tfreq[t].
  void build_target_profile(int t, ThreadWS& T) {
    const int n = D.len(t);
    if (n == 0) return;
    const uint8_t* sq = D.seq(t);
    const size_t nd = D.size();
    Profile pr = blosum_profile(sq, n, P);
    std::vector<int> scores;
    if (!tri.empty()) {
      // BLOSUM62 local scores are symmetric: read them from the triangle.
      scores.assign(nd, 0);
      for (size_t u = 0; u < nd; ++u) {
        if ((int)u == t) continue;
        size_t a = std::min((size_t)t, u), b = std::max((size_t)t, u);
        scores[u] = tri[tri_index(a, b)];
      }
    } else {
      score_all(pr, T, scores);
    }
    std::vector<double> logE(nd);
    for (size_t u = 0; u < nd; ++u)
      logE[u] = D.len(u) ? evalue_of(scores[u], 1, n, D.len(u), db_res, nd, P) : 1e300;
    if (P.tp_fwd) forward_calibrate(Q.size() + (size_t)t, pr, T, logE, t, false, P.tp_k, P.tp_n);
    const double log_incl = std::log(P.tp_fwd ? (P.tp_incl_fwd > 0 ? P.tp_incl_fwd : P.incl_evalue) : P.tp_incl);
    std::vector<std::pair<double, int>> cand;
    for (size_t u = 0; u < nd; ++u)
      if ((int)u != t && D.len(u) > 0 && D.ids[u] != D.ids[t] && logE[u] <= log_incl)
        cand.push_back({logE[u], (int)u});
    std::sort(cand.begin(), cand.end());
    if ((int)cand.size() > P.max_incl) cand.resize(P.max_incl);
    std::vector<int> inc;
    for (auto& c : cand)
      if ((double)n * (double)D.len(c.second) <= 6.4e7) inc.push_back(c.second);
    std::sort(inc.begin(), inc.end());
    if (inc.empty()) {
      blosum_freq(sq, n, bg, tfreq[t]);
      return;
    }
    std::vector<std::vector<int8_t>> cols(inc.size());
    for (size_t k = 0; k < inc.size(); ++k)
      sw_traceback(pr, D.seq(inc[k]), D.len(inc[k]), cols[k], T.dir, T.H, T.E);
    std::vector<double> sigw(inc.size(), 1.0);
    Profile pp = build_pssm(sq, n, cols, sigw, bg, P);
    tmem[t] = inc;
    for (int round = 1; round < P.tp_rounds; ++round) {
      // Further rounds: scan with the PSSM, recalibrate, re-include.
      score_all(pp, T, scores);
      for (size_t u = 0; u < nd; ++u)
        logE[u] = D.len(u) ? evalue_of(scores[u], pp.scale, n, D.len(u), db_res, nd, P) : 1e300;
      if (P.tp_fwd) forward_calibrate(Q.size() + (size_t)t, pp, T, logE, t, false, P.tp_k, P.tp_n);
      std::vector<std::pair<double, int>> c2;
      for (size_t u = 0; u < nd; ++u)
        if ((int)u != t && D.len(u) > 0 && D.ids[u] != D.ids[t] && logE[u] <= log_incl)
          c2.push_back({logE[u], (int)u});
      std::sort(c2.begin(), c2.end());
      if ((int)c2.size() > P.max_incl) c2.resize(P.max_incl);
      std::vector<int> inc2;
      for (auto& c : c2)
        if ((double)n * (double)D.len(c.second) <= 6.4e7) inc2.push_back(c.second);
      std::sort(inc2.begin(), inc2.end());
      if (inc2.empty() || inc2 == inc) break;
      inc.swap(inc2);
      cols.assign(inc.size(), std::vector<int8_t>());
      for (size_t k = 0; k < inc.size(); ++k)
        sw_traceback(pp, D.seq(inc[k]), D.len(inc[k]), cols[k], T.dir, T.H, T.E);
      sigw.assign(inc.size(), 1.0);
      pp = build_pssm(sq, n, cols, sigw, bg, P);
      tmem[t] = inc;
    }
    tfreq[t].swap(pp.freq);
  }

  // Column distributions of target t's profile rebuilt without member `excl`
  // (leave-one-out: the query must not contribute to the target side of its
  // own profile-profile comparison). Exact for one-round target profiles.
  void target_freq_without(int t, int excl, ThreadWS& T, std::vector<float>& out) {
    const int n = D.len(t);
    const uint8_t* sq = D.seq(t);
    std::vector<int> inc;
    for (int u : tmem[t])
      if (u != excl) inc.push_back(u);
    if (inc.empty()) {
      blosum_freq(sq, n, bg, out);
      return;
    }
    Profile pr = blosum_profile(sq, n, P);
    std::vector<std::vector<int8_t>> cols(inc.size());
    for (size_t k = 0; k < inc.size(); ++k)
      sw_traceback(pr, D.seq(inc[k]), D.len(inc[k]), cols[k], T.dir, T.H, T.E);
    std::vector<double> sigw(inc.size(), 1.0);
    Profile pp = build_pssm(sq, n, cols, sigw, bg, P);
    out.swap(pp.freq);
  }

  // Profile-profile Forward rescoring of the top candidates: emission odds
  // (sum_a q_i(a) t_j(a) / p_a)^temp, calibrated against the target profile
  // with its columns permuted along doublet shuffles of the target sequence.
  void pp_calibrate(size_t qi, const Profile& pr, const std::vector<float>& qf, ThreadWS& T,
                    std::vector<double>& logE, int self) {
    const size_t nd = D.size();
    const int m = pr.m;
    const int nshuf = P.fwd_n;
    if (nshuf < 2) return;
    const double lamg = P.pp_temp * bg.lambda_u / pr.scale;
    const double delta = std::exp(-lamg * (pr.gap_open + pr.gap_extend));
    const double eps = std::exp(-lamg * pr.gap_extend);
    std::vector<float> qs((size_t)m * NSTD);
    for (int i = 0; i < m; ++i)
      for (int a = 0; a < NSTD; ++a)
        qs[(size_t)i * NSTD + a] = (float)(qf[(size_t)i * NSTD + a] / bg.p[a]);
    // Pairs whose emission matrix would exceed 2.5e7 cells (100 MB) keep their
    // current E-value.
    std::vector<std::pair<double, int>> cand;
    for (size_t t = 0; t < nd; ++t)
      if ((int)t != self && D.len(t) > 0 && !tfreq[t].empty() &&
          (double)m * (double)D.len(t) <= 2.5e7)
        cand.push_back({logE[t], (int)t});
    const size_t k = std::min(cand.size(), (size_t)P.pp_k);
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
    if (g_has_avx2) {
      size_t need = (size_t)3 * (m + 1);
      if (need > T.fcap) {
        std::free(T.fbuf);
        T.fbuf = (__m256*)std::aligned_alloc(64, ((need * sizeof(__m256) + 63) / 64) * 64);
        T.fcap = need;
      }
    }
    std::vector<double> real_sc(k), mean_sc(k), var_sc(k), vals(nshuf), fb;
    double ss = 0;
    long dof = 0;
    const float temp = (float)P.pp_temp;
    for (size_t c = 0; c < k; ++c) {
      const int t = cand[c].second;
      const int n = D.len(t);
      const float* tf = tfreq[t].data();
      if (P.tp_noself && self >= 0 && std::binary_search(tmem[t].begin(), tmem[t].end(), self)) {
        target_freq_without(t, self, T, T.tfx);
        tf = T.tfx.data();
      }
      T.omat.resize((size_t)m * n);
      for (int i = 0; i < m; ++i) {
        const float* qrow = &qs[(size_t)i * NSTD];
        float* orow = &T.omat[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
          const float* trow = tf + (size_t)j * NSTD;
          float dot = 0.f;
          for (int a = 0; a < NSTD; ++a) dot += qrow[a] * trow[a];
          orow[j] = std::exp(temp * std::log(std::max(dot, 1e-30f)));
        }
      }
      const int total_seqs = 1 + nshuf;
      T.perms.resize((size_t)total_seqs * n);
      for (int j = 0; j < n; ++j) T.perms[j] = j;
      Rng rng(mix3(qi, (uint64_t)t, 2000029ULL));
      for (int r = 0; r < nshuf; ++r)
        doublet_shuffle_pos(D.seq(t), n, T.perms.data() + (size_t)(r + 1) * n, rng, T.epos);
      double real = 0;
      if (g_has_avx2) {
        double outv[8];
        const int32_t* ptrs[8];
        for (int b = 0; b < total_seqs; b += 8) {
          for (int l = 0; l < 8; ++l)
            ptrs[l] = T.perms.data() + (size_t)std::min(b + l, total_seqs - 1) * n;
          forward8_matrix(T.omat.data(), m, n, ptrs, (float)delta, (float)eps, T.fbuf, outv);
          for (int l = 0; l < 8 && b + l < total_seqs; ++l) {
            if (b + l == 0) real = outv[l];
            else vals[b + l - 1] = outv[l];
          }
        }
      } else {
        real = forward_matrix(T.omat.data(), m, n, T.perms.data(), delta, eps, fb);
        for (int r = 0; r < nshuf; ++r)
          vals[r] = forward_matrix(T.omat.data(), m, n, T.perms.data() + (size_t)(r + 1) * n,
                                   delta, eps, fb);
      }
      double sum = 0;
      for (int r = 0; r < nshuf; ++r) sum += vals[r];
      const double mean = sum / nshuf;
      double ssc = 0;
      for (int r = 0; r < nshuf; ++r) ssc += (vals[r] - mean) * (vals[r] - mean);
      ss += ssc;
      dof += nshuf - 1;
      real_sc[c] = real;
      mean_sc[c] = mean;
      var_sc[c] = ssc / (nshuf - 1);
    }
    double lamF = 1.0;
    if (dof > 10 && ss > 0)
      lamF = std::max(0.25, std::min(4.0, 3.14159265358979 / std::sqrt(6.0 * ss / dof)));
    auto gumbel_logp = [](double x) { return (x > 30) ? -x : std::log(-std::expm1(-std::exp(-x))); };
    const double log_nd = std::log((double)nd);
    for (size_t c = 0; c < k; ++c) {
      const int t = cand[c].second;
      double lam = lamF;
      if (P.pp_shrink > 0 && dof > 10 && ss > 0) {
        const double v = (P.pp_shrink * (ss / dof) + (nshuf - 1) * var_sc[c]) / (P.pp_shrink + nshuf - 1);
        if (v > 0) lam = std::max(0.25, std::min(4.0, 3.14159265358979 / std::sqrt(6.0 * v)));
      }
      const double tau = mean_sc[c] - 0.5772156649015329 / lam;
      const double lp = gumbel_logp(lam * (real_sc[c] - tau));
      if (P.pp_mode == 1) {
        logE[t] = lp + log_nd;
      } else {
        double cur = std::min(0.0, logE[t] - log_nd);
        logE[t] = std::min(0.0, std::min(cur, lp) + std::log(2.0)) + log_nd;
      }
    }
  }

  void process(size_t qi, ThreadWS& T) {
    const int m = Q.len(qi);
    const uint8_t* q = Q.seq(qi);
    const size_t nd = D.size();
    std::string& out = out_text[qi];
    if (m == 0 || query_dup[qi] || Q.ids[qi].empty()) return;
    const int self = self_index[qi];

    Profile pr = blosum_profile(q, m, P);
    std::vector<int> scores;
    score_all(pr, T, scores);
    std::vector<double> logE(nd), best_logE(nd), final_score(nd);
    int cur_scale = 1;
    for (size_t t = 0; t < nd; ++t) {
      logE[t] = D.len(t) ? evalue_of(scores[t], 1, m, D.len(t), db_res, nd, P) : 1e300;
      best_logE[t] = logE[t];
      final_score[t] = scores[t];
    }
    shuffle_calibrate(qi, 0, pr, T, scores, logE, self);
    if (P.fwd && P.fwd_all && P.iterations > 1) forward_calibrate(qi, pr, T, logE, self, false);
    for (size_t t = 0; t < nd; ++t) best_logE[t] = logE[t];
    std::vector<int> prev_inc;
    // E-value a member had when it was admitted to the profile (no floor: -1e300).
    std::vector<double> admit_logE(nd, -1e300);
    const double log_incl = std::log(P.incl_evalue);
    for (int it = 1; it < P.iterations; ++it) {
      std::vector<std::pair<double, int>> cand;
      for (size_t t = 0; t < nd; ++t)
        if ((int)t != self && D.len(t) > 0 && logE[t] <= log_incl) cand.push_back({logE[t], (int)t});
      std::sort(cand.begin(), cand.end());
      if ((int)cand.size() > P.max_incl) cand.resize(P.max_incl);
      std::vector<int> inc;
      for (auto& c : cand) inc.push_back(c.second);
      std::sort(inc.begin(), inc.end());
      if (inc.empty() || inc == prev_inc) break;
      prev_inc = inc;
      // Traceback needs m*n bytes; pairs above the cap are left out of the profile.
      std::vector<int> inc_ok;
      for (int t : inc)
        if ((double)m * (double)D.len(t) <= 6.4e7) inc_ok.push_back(t);
      if (inc_ok.empty()) break;
      if (P.loo == 3)
        for (int t : inc_ok)
          if (admit_logE[t] == -1e300) admit_logE[t] = logE[t];
      std::vector<std::vector<int8_t>> cols(inc_ok.size());
      for (size_t k = 0; k < inc_ok.size(); ++k)
        sw_traceback(pr, D.seq(inc_ok[k]), D.len(inc_ok[k]), cols[k], T.dir, T.H, T.E);
      if (P.cov_min > 0) {
        // Keep only members whose alignment spans enough of the query.
        std::vector<int> keep_t;
        std::vector<std::vector<int8_t>> keep_c;
        for (size_t z = 0; z < inc_ok.size(); ++z) {
          int lo = -1, hi = -1;
          for (int i = 0; i < m; ++i)
            if (cols[z][i] >= 0) { if (lo < 0) lo = i; hi = i; }
          double span = (lo < 0) ? 0.0 : (double)(hi - lo + 1) / m;
          if (span >= P.cov_min) { keep_t.push_back(inc_ok[z]); keep_c.push_back(std::move(cols[z])); }
        }
        inc_ok.swap(keep_t);
        cols.swap(keep_c);
        if (inc_ok.empty()) break;
      }
      std::vector<double> sigw(inc_ok.size(), 1.0);
      if (P.incl_soft > 0) {
        // Down-weight members near the inclusion threshold:
        // weight = min(1, (log E_incl - log E) / incl_soft) with a floor of 0.1.
        for (size_t z = 0; z < inc_ok.size(); ++z) {
          double d = (log_incl - logE[inc_ok[z]]) / P.incl_soft;
          sigw[z] = std::max(0.1, std::min(1.0, d));
        }
      }
      pr = build_pssm(q, m, cols, sigw, bg, P);
      cur_scale = pr.scale;
      score_all(pr, T, scores);
      for (size_t t = 0; t < nd; ++t) {
        logE[t] = D.len(t) ? evalue_of(scores[t], cur_scale, m, D.len(t), db_res, nd, P) : 1e300;
        final_score[t] = (double)scores[t] / cur_scale;
      }
      shuffle_calibrate(qi, it, pr, T, scores, logE, self);
      if (P.fwd && P.fwd_all && it + 1 < P.iterations) forward_calibrate(qi, pr, T, logE, self, false);
      for (size_t t = 0; t < nd; ++t)
        if (logE[t] < best_logE[t]) best_logE[t] = logE[t];
    }
    if (P.fwd) forward_calibrate(qi, pr, T, logE, self, true);
    if (P.pp && !tfreq.empty()) {
      std::vector<float> qf;
      if (pr.freq.empty()) blosum_freq(q, m, bg, qf);
      else qf = pr.freq;
      pp_calibrate(qi, pr, qf, T, logE, self);
      // Optional extra round with inclusion decided by profile-profile E-values.
      for (int extra = 0; extra < P.pp_iter; ++extra) {
        const double log_pi = std::log(P.pp_incl);
        std::vector<std::pair<double, int>> cand;
        for (size_t t = 0; t < nd; ++t)
          if ((int)t != self && D.len(t) > 0 && logE[t] <= log_pi) cand.push_back({logE[t], (int)t});
        std::sort(cand.begin(), cand.end());
        if ((int)cand.size() > P.max_incl) cand.resize(P.max_incl);
        std::vector<int> inc;
        for (auto& c : cand)
          if ((double)m * (double)D.len(c.second) <= 6.4e7) inc.push_back(c.second);
        std::sort(inc.begin(), inc.end());
        if (inc.empty() || inc == prev_inc) break;
        for (int t : inc) {
          bool was_in = std::binary_search(prev_inc.begin(), prev_inc.end(), t);
          if ((P.loo == 1 && !was_in) || P.loo == 2 || (P.loo == 3 && admit_logE[t] == -1e300))
            admit_logE[t] = logE[t];
        }
        prev_inc = inc;
        std::vector<std::vector<int8_t>> cols(inc.size());
        for (size_t k = 0; k < inc.size(); ++k)
          sw_traceback(pr, D.seq(inc[k]), D.len(inc[k]), cols[k], T.dir, T.H, T.E);
        std::vector<double> sigw(inc.size(), 1.0);
        pr = build_pssm(q, m, cols, sigw, bg, P);
        score_all(pr, T, scores);
        for (size_t t = 0; t < nd; ++t) {
          logE[t] = D.len(t) ? evalue_of(scores[t], pr.scale, m, D.len(t), db_res, nd, P) : 1e300;
          final_score[t] = (double)scores[t] / pr.scale;
        }
        if (P.fwd) forward_calibrate(qi, pr, T, logE, self, true);
        pp_calibrate(qi, pr, pr.freq, T, logE, self);
      }
    }
    // A member's own E-value may not improve through its own presence in the profile.
    if (P.loo)
      for (size_t t = 0; t < nd; ++t) logE[t] = std::max(logE[t], admit_logE[t]);
    // Rank and format.
    std::vector<Hit> hits;
    hits.reserve(nd);
    for (size_t t = 0; t < nd; ++t) {
      if ((int)t == self || D.len(t) == 0 || D.ids[t].empty()) continue;
      if (D.ids[t] == Q.ids[qi]) continue;
      double le = (P.combine == 1) ? best_logE[t] : logE[t];
      double ev = std::exp(std::max(le, -690.0));
      double bits = bits_of(final_score[t], 1, P);
      Hit h;
      h.target = (int)t;
      std::snprintf(h.evs, sizeof(h.evs), "%.3e", ev);
      std::snprintf(h.bss, sizeof(h.bss), "%.2f", bits);
      h.ev = std::strtod(h.evs, nullptr);
      h.bits = std::strtod(h.bss, nullptr);
      hits.push_back(h);
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
      if (a.ev != b.ev) return a.ev < b.ev;
      if (a.bits != b.bits) return a.bits > b.bits;
      return a.target < b.target;
    });
    // Each target ID is reported once (first, best-ranked occurrence) and the
    // list is capped at max_hits.
    {
      std::vector<Hit> kept;
      kept.reserve(std::min(hits.size(), (size_t)P.max_hits));
      std::vector<char> seen_id;
      for (const Hit& h : hits) {
        if ((int)kept.size() >= P.max_hits) break;
        int c = target_canon[h.target];
        if (c != h.target) {  // duplicated ID: keep only its best-ranked entry
          if (seen_id.empty()) seen_id.assign(nd, 0);
          if (seen_id[c]) continue;
          seen_id[c] = 1;
        } else if (target_has_dup[h.target]) {
          if (seen_id.empty()) seen_id.assign(nd, 0);
          if (seen_id[c]) continue;
          seen_id[c] = 1;
        }
        kept.push_back(h);
      }
      hits.swap(kept);
    }
    out.reserve(hits.size() * 48);
    for (const Hit& h : hits) {
      out += Q.ids[qi];
      out += '\t';
      out += D.ids[h.target];
      out += '\t';
      out += h.evs;
      out += '\t';
      out += h.bss;
      out += '\n';
    }
  }

  void run(int nthreads) {
    // Map query IDs to database indices (self hits are never reported).
    self_index.assign(Q.size(), -1);
    {
      std::vector<std::pair<std::string, int>> dbi(D.size());
      for (size_t t = 0; t < D.size(); ++t) dbi[t] = {D.ids[t], (int)t};
      std::sort(dbi.begin(), dbi.end());
      for (size_t qi = 0; qi < Q.size(); ++qi) {
        auto it = std::lower_bound(dbi.begin(), dbi.end(), std::make_pair(Q.ids[qi], -1));
        if (it != dbi.end() && it->first == Q.ids[qi]) self_index[qi] = it->second;
      }
      // Duplicate database IDs (dbi is sorted by ID, then index).
      target_canon.assign(D.size(), 0);
      target_has_dup.assign(D.size(), 0);
      for (size_t k = 0; k < dbi.size();) {
        size_t e = k;
        while (e < dbi.size() && dbi[e].first == dbi[k].first) ++e;
        for (size_t z = k; z < e; ++z) {
          target_canon[dbi[z].second] = dbi[k].second;
          target_has_dup[dbi[z].second] = (e - k > 1);
        }
        k = e;
      }
      // Duplicate query IDs: only the first occurrence is searched.
      query_dup.assign(Q.size(), 0);
      std::vector<std::pair<std::string, int>> qids(Q.size());
      for (size_t qi = 0; qi < Q.size(); ++qi) qids[qi] = {Q.ids[qi], (int)qi};
      std::sort(qids.begin(), qids.end());
      for (size_t k = 1; k < qids.size(); ++k)
        if (qids[k].first == qids[k - 1].first) query_dup[qids[k].second] = 1;
    }
    // Optional phase 1: one-round profiles of all database sequences.
    if (P.pp) {
      double dres2 = db_res * db_res;
      if (dres2 <= P.pp_max_cells) {
        tfreq.assign(D.size(), std::vector<float>());
        tmem.assign(D.size(), std::vector<int>());
        const size_t N = D.size();
        if (N >= 2 && N <= 12000) {
          // Phase 1a: each pair scored once (row t covers targets u > t).
          tri.assign(N * (N - 1) / 2, 0);
          std::atomic<size_t> nr{0};
          auto rworker = [&]() {
            ThreadWS T;
            while (true) {
              size_t t = nr.fetch_add(1);
              if (t + 1 >= N) break;
              const int n = D.len(t);
              if (n == 0) continue;
              Profile pr = blosum_profile(D.seq(t), n, P);
              if (g_has_avx2) {
                T.sp.build(pr);
                T.ensure(T.sp.segLen);
              }
              for (size_t u = t + 1; u < N; ++u)
                tri[tri_index(t, u)] = align_one(pr, T, D.seq(u), D.len(u));
            }
          };
          std::vector<std::thread> rth;
          for (int i = 0; i < nthreads; ++i) rth.emplace_back(rworker);
          for (auto& x : rth) x.join();
        }
        std::atomic<size_t> nt{0};
        auto tworker = [&]() {
          ThreadWS T;
          while (true) {
            size_t k = nt.fetch_add(1);
            if (k >= D.size()) break;
            build_target_profile((int)k, T);
          }
        };
        std::vector<std::thread> tth;
        for (int i = 0; i < nthreads; ++i) tth.emplace_back(tworker);
        for (auto& x : tth) x.join();
        std::vector<int32_t>().swap(tri);
      }
    }
    // Queries are taken in input order (dynamic scheduling); finished blocks
    // are written in input order as soon as all earlier queries are done, so
    // the output is identical for any thread count and memory stays bounded.
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::vector<char> done(Q.size(), 0);
    size_t next_write = 0;
    auto worker = [&]() {
      ThreadWS T;
      while (true) {
        size_t k = next.fetch_add(1);
        if (k >= Q.size()) break;
        process(k, T);
        std::lock_guard<std::mutex> lock(mu);
        done[k] = 1;
        while (next_write < Q.size() && done[next_write]) {
          std::string& txt = out_text[next_write];
          if (!txt.empty()) std::fwrite(txt.data(), 1, txt.size(), out);
          std::string().swap(txt);
          ++next_write;
        }
      }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nthreads; ++i) th.emplace_back(worker);
    for (auto& x : th) x.join();
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s queries.faa db.faa out.tsv threads [key=value ...]\n", argv[0]);
    return 2;
  }
  init_alphabet();
  __builtin_cpu_init();
  g_has_avx2 = __builtin_cpu_supports("avx2");
  Params P;
  for (int k = 5; k < argc; ++k) {
    std::string kv = argv[k];
    size_t eq = kv.find('=');
    if (eq == std::string::npos) continue;
    std::string key = kv.substr(0, eq);
    double v = std::atof(kv.c_str() + eq + 1);
    if (key == "gap_open") P.gap_open = (int)v;
    else if (key == "gap_extend") P.gap_extend = (int)v;
    else if (key == "iterations") P.iterations = (int)v;
    else if (key == "incl_evalue") P.incl_evalue = v;
    else if (key == "max_incl") P.max_incl = (int)v;
    else if (key == "beta") P.beta = v;
    else if (key == "lambda") P.lambda_g = v;
    else if (key == "K") P.k_g = v;
    else if (key == "len_mode") P.len_mode = (int)v;
    else if (key == "combine") P.combine = (int)v;
    else if (key == "pssm_scale") P.pssm_scale = (int)v;
    else if (key == "avx2") g_has_avx2 = g_has_avx2 && v != 0;
    else if (key == "shuf_k") P.shuf_k = (int)v;
    else if (key == "shuf_n") P.shuf_n = (int)v;
    else if (key == "shuf_mode") P.shuf_mode = (int)v;
    else if (key == "qweight") P.qweight = v;
    else if (key == "alpha_mode") P.alpha_mode = (int)v;
    else if (key == "alpha_mult") P.alpha_mult = v;
    else if (key == "fwd") P.fwd = (int)v;
    else if (key == "fwd_k") P.fwd_k = (int)v;
    else if (key == "fwd_n") P.fwd_n = (int)v;
    else if (key == "fwd_temp") P.fwd_temp = v;
    else if (key == "fwd_all") P.fwd_all = (int)v;
    else if (key == "pssm_gap_open") P.pssm_gap_open = (int)v;
    else if (key == "fwd_mode") P.fwd_mode = (int)v;
    else if (key == "fwd_temp_early") P.fwd_temp_early = v;
    else if (key == "incl_soft") P.incl_soft = v;
    else if (key == "cov_min") P.cov_min = v;
    else if (key == "pp") P.pp = (int)v;
    else if (key == "pp_mode") P.pp_mode = (int)v;
    else if (key == "pp_k") P.pp_k = (int)v;
    else if (key == "pp_temp") P.pp_temp = v;
    else if (key == "pp_max_cells") P.pp_max_cells = v;
    else if (key == "tp_fwd") P.tp_fwd = (int)v;
    else if (key == "tp_k") P.tp_k = (int)v;
    else if (key == "tp_n") P.tp_n = (int)v;
    else if (key == "tp_incl") P.tp_incl = v;
    else if (key == "tp_rounds") P.tp_rounds = (int)v;
    else if (key == "tp_incl_fwd") P.tp_incl_fwd = v;
    else if (key == "pp_iter") P.pp_iter = (int)v;
    else if (key == "pp_incl") P.pp_incl = v;
    else if (key == "loo") P.loo = (int)v;
    else if (key == "tp_noself") P.tp_noself = (int)v;
    else if (key == "pp_shrink") P.pp_shrink = v;
    else if (key == "fwd_n_early") P.fwd_n_early = (int)v;
    else if (key == "pssm_gap_extend") P.pssm_gap_extend = (int)v;
    else std::fprintf(stderr, "warning: unknown parameter %s\n", key.c_str());
  }
  int nthreads = std::atoi(argv[4]);
  if (nthreads < 1) nthreads = 1;
  SeqSet Q, D;
  if (!read_fasta(argv[1], Q)) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
  if (!read_fasta(argv[2], D)) { std::fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
  // Workload guard: bound the number of profile rounds by the DP cell count so
  // that very large inputs still finish (one round is always performed).
  {
    double cells = (double)Q.res.size() * (double)D.res.size();
    const double budget = 1.2e13;
    int maxr = (int)std::floor(budget / std::max(cells, 1.0));
    if (maxr < P.iterations) P.iterations = std::max(1, maxr);
  }
  FILE* f = std::fopen(argv[3], "wb");
  if (!f) { std::fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
  Engine E(Q, D, P);
  E.out = f;
  E.run(nthreads);
  if (std::fclose(f) != 0) { std::fprintf(stderr, "error writing %s\n", argv[3]); return 1; }
  return 0;
}
