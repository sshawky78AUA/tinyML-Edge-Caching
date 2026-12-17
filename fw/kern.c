/* int8 inference kernels and baseline cache operations used to obtain the
 * per-decision cycle counts of the Cortex-M classes. The arithmetic follows
 * the TensorFlow Lite int8 reference scheme: int8 x int8 products, int32
 * accumulation with bias, fixed-point requantization, ReLU by clamping.
 * On cores with the DSP extension (__ARM_FEATURE_DSP) the inner product uses
 * SXTB16/SMLAD on pairs of operands, as in CMSIS-NN.
 *
 * Build one binary per test with -DTEST=<n>; the region of interest lies
 * between the calls to roi_begin() and roi_end().                       */
#include <stdint.h>
#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>
#endif

void __attribute__((noinline)) roi_begin(void) { __asm volatile("nop"); }
void __attribute__((noinline)) roi_end(void)   { __asm volatile("nop"); }

static inline int32_t requant(int32_t acc, int32_t mult, int shift, int32_t zp) {
  int64_t p = (int64_t)acc * mult;
  int32_t r = (int32_t)((p + ((int64_t)1 << 30)) >> 31);
  r = (shift > 0) ? (r << shift) : (r >> (-shift));
  r += zp;
  if (r < -128) r = -128; if (r > 127) r = 127;
  return r;
}

/* y = act(W x + b), W stored row-major [out][in] */
void __attribute__((noinline)) dense(const int8_t *x, int nin, const int8_t *W,
                                     const int32_t *b, int nout, int8_t *y, int relu) {
  for (int o = 0; o < nout; o++) {
    const int8_t *w = W + o * nin;
    int32_t acc = b[o];
    int i = 0;
#if defined(__ARM_FEATURE_DSP)
    for (; i + 3 < nin; i += 4) {
      uint32_t xv = *(const uint32_t *)(x + i), wv = *(const uint32_t *)(w + i);
      uint32_t x0 = __sxtb16(xv), x1 = __sxtb16(((xv >> 8) | (xv << 24)));
      uint32_t w0 = __sxtb16(wv), w1 = __sxtb16(((wv >> 8) | (wv << 24)));
      acc = __smlad(x0, w0, acc);
      acc = __smlad(x1, w1, acc);
    }
#endif
    for (; i < nin; i++) acc += (int32_t)x[i] * w[i];
    int32_t r = requant(acc, 1395864371, -7, 0);
    if (relu && r < 0) r = 0;
    y[o] = (int8_t)r;
  }
}

static int8_t sigmoid_lut[256];

#define MAXW 64*64
static int8_t W1[MAXW] __attribute__((aligned(4))), W2[MAXW] __attribute__((aligned(4))), W3[48*513+64*513] __attribute__((aligned(4)));
static int32_t B[1024];
static int8_t X[64] __attribute__((aligned(4))), H1[128] __attribute__((aligned(4))), H2[128] __attribute__((aligned(4))), OUT[520] __attribute__((aligned(4)));
static int8_t EMB[515*16];
static int32_t TS[4096]; static int32_t FREQ[4096];
volatile int32_t sink;

static void fill(void) {
  uint32_t s = 12345;
  for (int i = 0; i < MAXW; i++) { s = s*1103515245u + 12345u; W1[i] = (int8_t)(s >> 24); W2[i] = (int8_t)(s >> 16); }
  for (unsigned i = 0; i < sizeof(W3); i++) { s = s*1103515245u + 12345u; W3[i] = (int8_t)(s >> 24); }
  for (int i = 0; i < 1024; i++) B[i] = i;
  for (int i = 0; i < 64; i++) X[i] = (int8_t)(i*7);
  for (int i = 0; i < 520; i++) { s = s*1103515245u + 12345u; OUT[i] = (int8_t)(s >> 24); }
  for (int i = 0; i < 515*16; i++) EMB[i] = (int8_t)i;
  for (int i = 0; i < 4096; i++) { s = s*1103515245u + 12345u; TS[i] = (int32_t)(s >> 1); FREQ[i] = (int32_t)(s & 15); }
  for (int i = 0; i < 256; i++) sigmoid_lut[i] = (int8_t)(i - 128);
}

/* one binary-output MLP inference: nin -> h (x nh layers) -> 1 */
static void mlp(int nin, int h, int nh) {
  if (nh == 0) { dense(X, nin, W1, B, 1, OUT, 0); }
  else {
    dense(X, nin, W1, B, h, H1, 1);
    if (nh > 1) { dense(H1, h, W2, B, h, H2, 1); dense(H2, h, W3, B, 1, OUT, 0); }
    else dense(H1, h, W3, B, 1, OUT, 0);
  }
  sink = sigmoid_lut[(uint8_t)OUT[0]];
}

/* S3: gather Q3=3 embeddings of size d, optional hidden layer, 513 logits, top-2 */
static void s3(int d, int h) {
  int8_t *z = H1; const int tok[3] = {5, 77, 400};
  for (int q = 0; q < 3; q++) for (int j = 0; j < d; j++) z[q*d + j] = EMB[tok[q]*d + j];
  if (h) { dense(z, 3*d, W1, B, h, H2, 1); dense(H2, h, W3, B, 513, OUT, 0); }
  else dense(z, 3*d, W3, B, 513, OUT, 0);
  int b1 = 0, b2 = 1;
  for (int i = 0; i < 512; i++) {
    if (OUT[i] > OUT[b1]) { b2 = b1; b1 = i; } else if (i != b1 && OUT[i] > OUT[b2]) b2 = i;
  }
  sink = b1 + b2;
}

static void s3_cpu_part(void) {
  int8_t *z = H1; const int tok[3] = {5, 77, 400};
  for (int q = 0; q < 3; q++) for (int j = 0; j < 8; j++) z[q*8 + j] = EMB[tok[q]*8 + j];
  int b1 = 0, b2 = 1;
  for (int i = 0; i < 512; i++) {
    if (OUT[i] > OUT[b1]) { b2 = b1; b1 = i; } else if (i != b1 && OUT[i] > OUT[b2]) b2 = i;
  }
  sink = b1 + b2 + z[3];
}

/* baselines: EWMA score of one item over nw=6 windows (Q8 fixed point) */
static void ewma_item(void) {
  static const int32_t c[6] = {3,1,0,2,5,1}; int32_t s = 0, w = 256;
  for (int j = 0; j < 6; j++) { s += c[j]*w; w >>= 1; }
  sink = s;
}
/* LRU / LFU victim scans over n cached items */
static void lru_scan(int n) { int b = 0; for (int i = 1; i < n; i++) if (TS[i] < TS[b]) b = i; sink = b; }
static void lfu_scan(int n) {
  int b = 0;
  for (int i = 1; i < n; i++) if (FREQ[i] < FREQ[b] || (FREQ[i] == FREQ[b] && TS[i] < TS[b])) b = i;
  sink = b;
}


/* ---- node data structures (Section III-E): history ring, item and user
   indexes with open addressing, constant-time ARC/LRU lists ---- */
#define NHT 1500                 /* history entries in the test          */
#define NSLOT 2003               /* index slots, prime >= NHT/0.75       */
#define EMPTY 0xFFFFu
typedef struct { uint32_t t; uint16_t item, user, pitem, puser; } hent_t;   /* 12 B */
typedef struct { uint16_t key, last, cnt, pad; } slot_t;                    /*  8 B */
static hent_t HB_[NHT]; static slot_t IX[NSLOT]; static slot_t UX[NSLOT];
static uint16_t hpos = 0; static uint32_t hseq = 0;
static const uint8_t LOG2Q[256] = {0};   /* log lookup table (contents irrelevant to timing) */

static inline uint32_t hsh(uint32_t k) { return (k*2654435761u) % NSLOT; }
static slot_t *probe(slot_t *tab, uint16_t key, int ins) {
  uint32_t i = hsh(key);
  while (tab[i].key != EMPTY) { if (tab[i].key == key) return &tab[i]; i = (i + 1 == NSLOT) ? 0 : i + 1; }
  if (!ins) return 0;
  tab[i].key = key; tab[i].cnt = 0; tab[i].last = EMPTY; return &tab[i];
}
static void del_slot(slot_t *tab, slot_t *sl) {        /* backward-shift deletion */
  uint32_t i = sl - tab, j = i;
  for (;;) {
    j = (j + 1 == NSLOT) ? 0 : j + 1;
    if (tab[j].key == EMPTY) break;
    uint32_t h = hsh(tab[j].key);
    if ((j > i && (h <= i || h > j)) || (j < i && (h <= i && h > j))) { tab[i] = tab[j]; i = j; }
  }
  tab[i].key = EMPTY;
}
/* per request: push into the history ring, drop the oldest entry, update the item index */
static void idx_update(uint16_t item, uint16_t user, uint32_t t, int users) {
  hent_t *e = &HB_[hpos];
  if (hseq >= NHT) {                                   /* oldest entry leaves the history */
    slot_t *o = probe(IX, e->item, 0);
    if (o && --o->cnt == 0) del_slot(IX, o);
    if (users) { slot_t *u = probe(UX, e->user, 0); if (u && u->last == hpos) del_slot(UX, u); }
  }
  slot_t *s = probe(IX, item, 1);
  e->t = t; e->item = item; e->user = user; e->pitem = s->last; s->last = hpos; s->cnt++;
  if (users) { slot_t *u = probe(UX, user, 1); e->puser = u->last; u->last = hpos; } else e->puser = EMPTY;
  hpos = (hpos + 1 == NHT) ? 0 : hpos + 1; hseq++;
}
/* per scored item: look up its latest position and count, walk nd = 4 previous
   requests of the item, and form the 6 int8 features (log gaps, size, count) */
static void feat_item(uint16_t item, uint32_t tnow, uint32_t size) {
  slot_t *s = probe(IX, item, 0); int8_t f[6];
  uint32_t tp = tnow; uint16_t k = s ? s->last : EMPTY;
  for (int d = 0; d < 4; d++) {
    uint32_t g = 0xFFFFFFu;
    if (k != EMPTY) { g = tp - HB_[k].t; tp = HB_[k].t; k = HB_[k].pitem; }
    int b = 31 - __builtin_clz(g | 1); f[d] = (int8_t)(b*8 + LOG2Q[(g >> (b > 7 ? b - 7 : 0)) & 255]);
  }
  int b = 31 - __builtin_clz(size | 1); f[4] = (int8_t)(b*8);
  f[5] = (int8_t)(s ? (s->cnt > 127 ? 127 : s->cnt) : 0);
  sink = f[0] + f[1] + f[2] + f[3] + f[4] + f[5];
}
/* constant-time LRU/ARC: doubly linked lists of cached and ghost items, with a directory index */
#define NC 1024
typedef struct { uint16_t prev, next, item, list; } node_t;
static node_t ND[NC]; static uint16_t head[4], tail[4], len[4], freeh = EMPTY; static slot_t DIR[NSLOT];
static void unlink_(uint16_t n) { node_t *x = &ND[n];
  if (x->prev != EMPTY) ND[x->prev].next = x->next; else head[x->list] = x->next;
  if (x->next != EMPTY) ND[x->next].prev = x->prev; else tail[x->list] = x->prev; len[x->list]--; }
static void push_(uint16_t n, uint16_t l) { node_t *x = &ND[n]; x->list = l; x->prev = EMPTY; x->next = head[l];
  if (head[l] != EMPTY) ND[head[l]].prev = n; else tail[l] = n; head[l] = n; len[l]++; }
/* hit: move the item to the MRU end of T2 */
static void lru_touch(uint16_t item) { slot_t *s = probe(DIR, item, 0); uint16_t n = s->last; unlink_(n); push_(n, 1); }
/* miss under ARC: adapt p, evict the LRU item of T1 or T2 into its ghost list,
   trim a ghost list, insert the new item; all lists keep O(1) operations */
static uint32_t parc = 300;
static void arc_miss(uint16_t item) {
  slot_t *s = probe(DIR, item, 0); int ghost = s ? ND[s->last].list : -1;
  if (ghost == 2) parc = parc + 1 < NC ? parc + 1 : NC; else if (ghost == 3) parc = parc > 0 ? parc - 1 : 0;
  uint16_t from = (len[0] > parc || (ghost == 3 && len[0] == parc)) ? 0 : 1;
  uint16_t v = tail[from]; unlink_(v); push_(v, (uint16_t)(from + 2));          /* T -> B ghost */
  uint16_t gl = (len[2] > len[3]) ? 2 : 3; uint16_t g = tail[gl]; unlink_(g); /* trim a ghost list */
  slot_t *gs = probe(DIR, ND[g].item, 0); if (gs) del_slot(DIR, gs);
  if (s) { uint16_t n = s->last; unlink_(n); push_(n, 1); }
  else { slot_t *ns = probe(DIR, item, 1); ND[g].item = item; ns->last = g; push_(g, 0); }
}
/* miss under LRU: evict the LRU item, insert the new item at the MRU end */
static void lru_miss(uint16_t item) {
  uint16_t v = tail[0]; unlink_(v); slot_t *vs = probe(DIR, ND[v].item, 0); if (vs) del_slot(DIR, vs);
  slot_t *ns = probe(DIR, item, 1); ND[v].item = item; ns->last = v; push_(v, 0);
}
static void ds_fill(void) {
  uint32_t s = 777;
  for (int i = 0; i < NSLOT; i++) { IX[i].key = EMPTY; UX[i].key = EMPTY; DIR[i].key = EMPTY; }
  for (int i = 0; i < 3*NHT; i++) {                       /* warm the history with skewed items */
    s = s*1103515245u + 12345u; uint32_t r = s >> 16;
    uint16_t item = (uint16_t)((r % 97) * (r % 53) % 5000), user = (uint16_t)(r % 200);
    idx_update(item, user, (uint32_t)i*10, 1);
  }
  for (int l = 0; l < 4; l++) { head[l] = tail[l] = EMPTY; len[l] = 0; }
  for (int i = 0; i < NC; i++) {                          /* 400 in T1, 400 in T2, 112 in B1, 112 in B2 */
    uint16_t item = (uint16_t)(10000 + i); slot_t *d = probe(DIR, item, 1); d->last = (uint16_t)i; ND[i].item = item;
    push_((uint16_t)i, (uint16_t)(i < 400 ? 0 : i < 800 ? 1 : i < 912 ? 2 : 3));
  }
}

int main(void) {
  fill();
#if TEST >= 18
  ds_fill();
#endif
  roi_begin();
#if   TEST == 1
  mlp(7, 0, 0);            /* s1_lin   */
#elif TEST == 2
  mlp(7, 16, 2);           /* s1_mlp_s */
#elif TEST == 3
  mlp(7, 64, 2);           /* s1_mlp_l */
#elif TEST == 4
  mlp(6, 0, 0);            /* s2_lin   */
#elif TEST == 5
  mlp(6, 16, 2);           /* s2_mlp_s */
#elif TEST == 6
  mlp(6, 64, 2);           /* s2_mlp_l */
#elif TEST == 7
  s3(8, 0);                /* s3_lin   */
#elif TEST == 8
  s3(8, 32);               /* s3_mlp_s */
#elif TEST == 9
  s3(16, 64);              /* s3_mlp_l */
#elif TEST == 10
  mlp(9, 0, 0);            /* s4_lin   */
#elif TEST == 11
  mlp(9, 16, 2);           /* s4_mlp_s */
#elif TEST == 12
  mlp(9, 64, 2);           /* s4_mlp_l */
#elif TEST == 13
  ewma_item();             /* S1 baseline, per item */
#elif TEST == 14
  lru_scan(1000);          /* LRU scan of 1000 items */
#elif TEST == 15
  lfu_scan(1000);          /* LFU scan of 1000 items */
#elif TEST == 16
  ;                        /* empty ROI: marker overhead */
#elif TEST == 17
  s3_cpu_part();           /* S3 gather + top-2 only (CPU part on Class 3) */
#elif TEST == 18
  idx_update(4321, 17, 50000, 0);     /* per request: history + item index        */
#elif TEST == 19
  idx_update(4321, 17, 50000, 1);     /* per request, with the user index (S3/S4) */
#elif TEST == 20
  feat_item(HB_[(hpos + NHT - 3) % NHT].item, 60000, 20000);  /* per scored item in the history */
#elif TEST == 21
  arc_miss(10950);                    /* ARC miss, item in a ghost list            */
#elif TEST == 22
  arc_miss(20000);                    /* ARC miss, new item                        */
#elif TEST == 23
  lru_touch(10500);                   /* hit: move to MRU                          */
#elif TEST == 24
  lru_miss(20000);                    /* LRU miss                                  */
#endif
  roi_end();
  /* semihosting exit */
  register int r0 __asm("r0") = 0x18; register int r1 __asm("r1") = 0x20026;
  __asm volatile("bkpt 0xab" :: "r"(r0), "r"(r1));
  for (;;);
}

/* minimal vector table and reset handler */
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
void Reset_Handler(void) {
  uint32_t *s = &_sidata, *d = &_sdata; while (d < &_edata) *d++ = *s++;
  for (d = &_sbss; d < &_ebss;) *d++ = 0;
#if defined(__ARM_FP)
  *(volatile uint32_t *)0xE000ED88 |= (0xF << 20);   /* enable FPU */
#endif
  main();
}
__attribute__((section(".isr_vector"))) const void *vectors[] = { &_estack, Reset_Handler };
