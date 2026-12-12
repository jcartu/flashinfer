"""The RoCE proxy's idle doorbell wait: WFET gating and wait primitive, park-to-nap transition,
opt-outs, and dispatch and stop while idle."""

import shutil
import subprocess
from pathlib import Path

import pytest

_HARNESS = r"""
// Test-only hooks. A short park budget makes the park-to-nap transition reachable in at most
// about a second. proxy_main reports what it does next (park, nap, or poll) on both sides of the
// transition, and holds on idle iteration `hold_at` until the test releases it, so that the test
// knows which wait the proxy is in when it rings the doorbell or stops it. The proxy source sets
// _GNU_SOURCE before its own includes, so the hook uses compiler builtins only.
#define ROCE_WFE_IDLE_PARKS 1024
static int parking_at_limit = -1;     // on idle iteration ROCE_WFE_IDLE_PARKS
static int parking_after_limit = -1;  // on idle iteration ROCE_WFE_IDLE_PARKS + 1
static int napping_after_limit = -1;
static unsigned long long hold_at;  // 0: never hold
static int held, held_parking = -1, held_napping = -1, release_hold;
#define ROCE_PROXY_IDLE_HOOK(ctx, parking, napping, idle)                  \
  do {                                                                     \
    (void)(ctx);                                                           \
    if ((idle) == ROCE_WFE_IDLE_PARKS) {                                   \
      __atomic_store_n(&parking_at_limit, (parking), __ATOMIC_RELAXED);    \
    }                                                                      \
    if ((idle) == ROCE_WFE_IDLE_PARKS + 1) {                               \
      __atomic_store_n(&parking_after_limit, (parking), __ATOMIC_RELAXED); \
      __atomic_store_n(&napping_after_limit, (napping), __ATOMIC_RELAXED); \
    }                                                                      \
    if ((idle) == __atomic_load_n(&hold_at, __ATOMIC_RELAXED)) {           \
      __atomic_store_n(&held_parking, (parking), __ATOMIC_RELAXED);        \
      __atomic_store_n(&held_napping, (napping), __ATOMIC_RELAXED);        \
      __atomic_store_n(&held, 1, __ATOMIC_RELEASE);                        \
      while (!__atomic_load_n(&release_hold, __ATOMIC_ACQUIRE)) {          \
      }                                                                    \
    }                                                                      \
  } while (0)
#include ROCE_PROXY_SOURCE
#undef NDEBUG  // the checks below must run in every build
#include <assert.h>
#include <unistd.h>

#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)

#if defined(__aarch64__) && defined(__linux__)
static int cmp_u64(const void* a, const void* b) {
  uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
  return (x > y) - (x < y);
}

// The pct-th percentile of v[0..n), which is sorted in place.
static uint64_t pctl(uint64_t* v, int n, int pct) {
  qsort(v, (size_t)n, sizeof(v[0]), cmp_u64);
  return v[(n - 1) * pct / 100];
}

// Store trials. The reader publishes an even value 2i and waits for the writer's store of 2i + 1,
// parked either on that word or, as a control, in reference_wait(), so that only events and the
// deadline end its parks. The writer waits 200-700 us so that the reader is parked, then
// timestamps and stores. Control trials use their own word, so that their stores cannot clear a
// reservation a treatment trial left on its word. Each word has its own 4 KiB page, so its own
// exclusive reservation granule (at most 2 KiB). kStoreTrials trials of each kind alternate.
enum { kStoreTrials = 50 };
static uint64_t trial_word __attribute__((aligned(4096))) = UINT64_MAX;    // no trial yet
static uint64_t control_word __attribute__((aligned(4096))) = UINT64_MAX;  // no trial yet
static uint64_t stored_at __attribute__((aligned(4096)));
static uint64_t park_word __attribute__((aligned(4096))) = 5;  // parks of the timing checks

static uint64_t* trial_word_for(uint32_t i) { return (i & 1u) ? &control_word : &trial_word; }

// Reference wait, independent of roce_wait_change(): a bare WFET with no exclusive monitor armed,
// which only events and the deadline end.
static inline void reference_wait(uint64_t deadline) {
  __asm__ volatile(
      "mov x9, %0\n\t"
      "clrex\n\t"
      "sevl\n\t"
      "wfe\n\t"
      ".inst 0xd5031009\n"  // wfet x9
      :
      : "r"(deadline)
      : "x9", "memory");
}

static void* store_trials(void* arg) {
  (void)arg;
  for (uint32_t i = 0; i < 2 * kStoreTrials; i++) {
    uint64_t* word = trial_word_for(i);
    const uint64_t expected = (1ull << 32) | (2ull * i);
    while (__atomic_load_n(word, __ATOMIC_ACQUIRE) != expected) {
    }
    usleep(200 + (i * 97u) % 500);
    __atomic_store_n(&stored_at, roce_cntvct(), __ATOMIC_RELAXED);
    __atomic_store_n(word, expected + 1ull, __ATOMIC_RELEASE);
  }
  return NULL;
}

// One trial: ticks from the writer's timestamp to this thread seeing its store, or UINT64_MAX if
// the counter readings are out of order. Odd trials are controls, waiting in reference_wait().
static uint64_t store_trial(uint32_t i) {
  const uint64_t slice = roce_cntfrq() / 1000;
  uint64_t* word = trial_word_for(i);
  const uint64_t expected = (1ull << 32) | (2ull * i);
  __atomic_store_n(word, expected, __ATOMIC_RELEASE);
  while (__atomic_load_n(word, __ATOMIC_ACQUIRE) == expected) {
    if (i & 1u) {
      reference_wait(roce_cntvct() + slice);
    } else {
      roce_wait_change(word, expected, roce_cntvct() + slice);
    }
  }
  const uint64_t now = roce_cntvct(), at = LOAD(stored_at);
  return now >= at ? now - at : UINT64_MAX;
}

// Median length of `n` parks with a deadline `ticks` away, in roce_wait_change() on an unchanged
// value or, for the reference, in reference_wait().
static uint64_t median_park(int reference, uint64_t ticks, int n) {
  uint64_t d[400];
  assert(n <= 400);
  for (int i = 0; i < n; i++) {
    const uint64_t s = roce_cntvct();
    if (reference) {
      reference_wait(s + ticks);
    } else {
      roce_wait_change(&park_word, 5, s + ticks);
    }
    d[i] = roce_cntvct() - s;
  }
  return pctl(d, n, 50);
}

// roce_wait_change() itself, on cores with FEAT_WFxT. Every bound is on a median so that a few
// descheduled samples cannot fail it. Other events, mostly Linux's event stream, end parks too.
// The timing bounds scale to the interval between such events, measured with reference_wait() on
// the same CPU; if that interval is too short to tell the behaviours apart, the timing checks
// report themselves inconclusive instead of asserting.
static void check_wait_change(void) {
  const uint64_t f = roce_cntfrq(), slice = f / 1000;
  const double us = 1e6 / (double)f;
  cpu_set_t saved, one;
  int rc = pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved);
  assert(rc == 0);
  int cpus[2], n = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE && n < 2; cpu++) {
    if (CPU_ISSET(cpu, &saved)) cpus[n++] = cpu;
  }
  assert(n >= 1);
  CPU_ZERO(&one);
  CPU_SET(cpus[0], &one);
  rc = pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
  assert(rc == 0);
  // A value that already differs returns without parking (both low-32 and high-32 bit diffs):
  // the best of three batches of 5000 calls takes far less than 50 ms. Parking on each call would
  // take at least about 0.3 s.
  for (int hi = 0; hi < 2; hi++) {
    const uint64_t stale = hi ? ((1ull << 32) | 5ull) : 4ull;
    uint64_t best = UINT64_MAX;
    for (int batch = 0; batch < 3; batch++) {
      uint64_t t0 = roce_cntvct();
      for (int i = 0; i < 5000; i++) roce_wait_change(&park_word, stale, t0 + f);
      uint64_t t = roce_cntvct() - t0;
      best = t < best ? t : best;
    }
    assert(best < f / 20);
  }
  // Background wake interval: reference parks with the proxy's 1 ms deadline.
  const uint64_t wake = median_park(1, slice, 100);
  const int conclusive = wake >= f / 50000;  // at least 20 us
  // An unchanged value parks as long as the reference does (not parking: near zero).
  const uint64_t park = median_park(0, slice, 100);
  printf("park, 1 ms deadline: median %.1f us; reference %.1f us\n", park * us, wake * us);
  // A deadline at an eighth of that interval ends most parks: with the deadline ignored the median
  // would reach the next event, about eight deadlines, and without a park it would be near zero.
  const uint64_t short_slice = wake / 8;
  const uint64_t p50 = median_park(0, short_slice, 400);
  printf("park, %.1f us deadline: median %.1f us\n", short_slice * us, p50 * us);
  if (conclusive) {
    assert(2 * park >= wake);
    assert(p50 >= short_slice / 4);
    assert(p50 <= 2 * short_slice);
  } else {
    printf("park timing checks inconclusive: background wakes every %.1f us\n", wake * us);
  }
  // A store from another CPU ends a park through the exclusive monitor. Judged against a matched
  // control in reference_wait(), which only events and the deadline wake: the store's median lag
  // must stay under a quarter of the control's. (The proxy's real waker is a GPU store to pinned
  // host memory, which this does not exercise.) Reader and writer run on two distinct CPUs.
  if (n < 2) {
    printf("store trials skipped: fewer than two CPUs\n");
    rc = pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
    assert(rc == 0);
    return;
  }
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  CPU_ZERO(&one);
  CPU_SET(cpus[1], &one);
  rc = pthread_attr_setaffinity_np(&attr, sizeof(one), &one);
  assert(rc == 0);
  pthread_t thread;
  rc = pthread_create(&thread, &attr, store_trials, NULL);
  assert(rc == 0);
  uint64_t woken[kStoreTrials], control[kStoreTrials];
  int nw = 0, nc = 0;
  for (uint32_t i = 0; i < 2 * kStoreTrials; i++) {
    const uint64_t lag = store_trial(i);
    if (lag == UINT64_MAX) continue;
    if (i & 1u) {
      control[nc++] = lag;
    } else {
      woken[nw++] = lag;
    }
  }
  pthread_join(thread, NULL);
  pthread_attr_destroy(&attr);
  rc = pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
  assert(rc == 0);
  (void)rc;
  assert(nw >= kStoreTrials * 9 / 10 && nc >= kStoreTrials * 9 / 10);
  const uint64_t w50 = pctl(woken, nw, 50), c50 = pctl(control, nc, 50);
  printf("store from another CPU seen after: median %.1f us; control (reference wait) %.1f us\n",
         w50 * us, c50 * us);
  if (conclusive && c50 >= f / 50000) {  // control at least 20 us
    assert(4 * w50 <= c50);
  } else {
    printf("store-wake check inconclusive: background wakes alone take %.1f us\n", c50 * us);
  }
}
#endif

// One proxy context without HCAs: the idle loop's CQ drains and ring service are no-ops.
typedef struct {
  roce_ctx_t ctx;
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES];
} idle_rig_t;

static idle_rig_t rig;

static void join_within(pthread_t thread, int seconds) {
  struct timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += seconds;
  int rc = pthread_timedjoin_np(thread, NULL, &deadline);
  assert(rc == 0);
  (void)rc;
}

static void* run_proxy(void* arg) { return proxy_main(arg); }

// Start proxy_main on its own thread and return once it holds on idle iteration `at`; the caller
// releases it with resume(). `ring` only marks a ring context and is never dereferenced:
// ring_service skips rank 0 (this rank) and origin 1 (ring_relays_origin is zero), and there are
// no rails; with no HCAs the CQ drains poll nothing. Keep it that way if this fixture grows.
static pthread_t start_idle_seq(unsigned long long at, int hairpin_pacing, uint8_t* ring,
                                uint64_t initial_seq) {
  memset(&rig, 0, sizeof(rig));
  rig.ctx.world = 2;
  rig.ctx.rank = 0;
  rig.ctx.region = rig.control;
  rig.ctx.last_seq = initial_seq;
  *ctrl_u64(rig.control, CTRL_SEQ) = initial_seq;
  rig.ctx.hairpin_pacing = hairpin_pacing;
  rig.ctx.ring = ring;
  atomic_init(&rig.ctx.running, 1);
  atomic_init(&rig.ctx.failed, 0);
  __atomic_store_n(&parking_at_limit, -1, __ATOMIC_RELAXED);
  __atomic_store_n(&parking_after_limit, -1, __ATOMIC_RELAXED);
  __atomic_store_n(&napping_after_limit, -1, __ATOMIC_RELAXED);
  __atomic_store_n(&held_parking, -1, __ATOMIC_RELAXED);
  __atomic_store_n(&held_napping, -1, __ATOMIC_RELAXED);
  __atomic_store_n(&held, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&release_hold, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&hold_at, at, __ATOMIC_RELEASE);
  pthread_t thread;
  int rc = pthread_create(&thread, NULL, run_proxy, &rig.ctx);
  assert(rc == 0);
  (void)rc;
  for (int i = 0; i < 5000 && !LOAD(held); i++) {
    usleep(1000);
  }
  assert(LOAD(held));
  assert(!roce_failed(&rig.ctx));
  return thread;
}

static pthread_t start_idle(unsigned long long at, int hairpin_pacing, uint8_t* ring) {
  return start_idle_seq(at, hairpin_pacing, ring, 0ull);
}

static void resume(void) { __atomic_store_n(&release_hold, 1, __ATOMIC_RELEASE); }

// Ring the doorbell with an op kind that dispatch rejects (10) while the proxy is held, release it
// into the wait it selected, and expect it to fail on that op.
static void ring_rejected_doorbell_at(pthread_t thread, uint64_t seq) {
  ctrl_u32(rig.control, CTRL_SLOT_KIND)[seq & 1ull] = 10u;
  __atomic_store_n(ctrl_u64(rig.control, CTRL_SEQ), seq, __ATOMIC_RELEASE);
  resume();
  join_within(thread, 5);
  assert(roce_failed(&rig.ctx));
  char expected[64];
  snprintf(expected, sizeof(expected), "unknown op kind 10 at seq %" PRIu64, seq);
  assert(strstr(roce_error(&rig.ctx), expected) != NULL);
}

static void ring_rejected_doorbell(pthread_t thread) { ring_rejected_doorbell_at(thread, 1ull); }

// Clear running while the proxy is held, then release it: it still enters the selected wait
// once before it sees the flag, and must end without an error.
static void stop(pthread_t thread) {
  atomic_store(&rig.ctx.running, 0);
  resume();
  join_within(thread, 5);
  assert(!roce_failed(&rig.ctx));
}

// The wait the held proxy selected.
static void expect_wait(int parking, int napping) {
  assert(LOAD(held_parking) == parking);
  assert(LOAD(held_napping) == napping);
}

int main(void) {
  // Gating: parks only on non-ring, non-hairpin-paced transports of cores that report FEAT_WFxT.
  roce_ctx_t gate;
  memset(&gate, 0, sizeof(gate));
  assert(roce_wfe_eligible(&gate, ROCE_HWCAP2_WFXT) == 1);
  assert(roce_wfe_eligible(&gate, ~0ull) == 1);
  assert(roce_wfe_eligible(&gate, 0) == 0);
  assert(roce_wfe_eligible(&gate, ~ROCE_HWCAP2_WFXT) == 0);
  gate.hairpin_pacing = 1;
  assert(roce_wfe_eligible(&gate, ~0ull) == 0);
  gate.hairpin_pacing = 0;
  uint8_t ring = 1;
  gate.ring = &ring;
  assert(roce_wfe_eligible(&gate, ROCE_HWCAP2_WFXT) == 0);
  assert(roce_wfe_eligible(&gate, ~0ull) == 0);

  // Expected wait, derived from the Linux arm64 ABI rather than through the proxy's own lookup.
  // The proxy also polls when the counter runs below 1 kHz, where a 1 ms deadline is zero ticks.
#if defined(__aarch64__) && defined(__linux__)
#if defined(HWCAP2_WFXT)
  const int has_wfxt = (getauxval(AT_HWCAP2) & HWCAP2_WFXT) != 0;
#else
  const int has_wfxt = (int)((getauxval(AT_HWCAP2) >> 31) & 1u);  // bit 31: HWCAP2_WFXT
#endif
  const int expect_park = has_wfxt && roce_cntfrq() >= 1000;
  // Its timing checks need microsecond ticks; Armv8.6 and later counters run at 1 GHz.
  if (expect_park && roce_cntfrq() >= 1000000) check_wait_change();
#else
  const int expect_park = 0;
#endif

  // Early in an idle stretch the proxy parks (without WFET: polls); it dispatches a doorbell and
  // stops without an error. These check dispatch and liveness on the selected wait; that a store
  // ends a park is checked on roce_wait_change() above.
  pthread_t thread = start_idle(16, 0, NULL);
  expect_wait(expect_park, 0);
  const int mode = LOAD(held_parking);
  ring_rejected_doorbell(thread);
  thread = start_idle(16, 0, NULL);
  expect_wait(expect_park, 0);
  stop(thread);

  // After ROCE_WFE_IDLE_PARKS parks the proxy stops parking and naps (the polling loop naps only
  // after ROCE_IDLE_SPINS polls); a napping proxy still dispatches a doorbell and stops.
  thread = start_idle(ROCE_WFE_IDLE_PARKS + 16, 0, NULL);
  assert(LOAD(parking_at_limit) == expect_park);
  assert(LOAD(parking_after_limit) == 0);
  assert(LOAD(napping_after_limit) == expect_park);
  expect_wait(0, expect_park);
  ring_rejected_doorbell(thread);
  thread = start_idle(ROCE_WFE_IDLE_PARKS + 16, 0, NULL);
  expect_wait(0, expect_park);
  stop(thread);

  // Hairpin-paced and ring contexts keep polling, also on cores with FEAT_WFxT.
  thread = start_idle(16, 1, NULL);
  expect_wait(0, 0);
  stop(thread);
  uint8_t ring_marker = 0;
  thread = start_idle(16, 0, &ring_marker);
  expect_wait(0, 0);
  stop(thread);

  // ABI 15 64-bit CTRL_SEQ doorbell dispatch above UINT32_MAX.
  const uint64_t high_base = 1ull << 32;
  thread = start_idle_seq(16, 0, NULL, high_base);
  expect_wait(expect_park, 0);
  ring_rejected_doorbell_at(thread, high_base + 1ull);

  printf("idle wait: %s\n", mode == 1 ? "WFET" : "poll");
  printf("OK\n");
  return 0;
}
"""


def test_idle_wait_gating_doorbell_dispatch_and_stop(tmp_path):
    """The proxy parks only on non-ring, non-hairpin-paced transports of cores with FEAT_WFxT,
    switches to napping after ROCE_WFE_IDLE_PARKS parks, and dispatches a doorbell and stops
    promptly both while parking and after the switch.

    On cores with FEAT_WFxT (DGX Spark / GB10) the idle checks run on the WFET path and
    roce_wait_change() is checked directly: early return, deadline, and wakeup by a store from
    another CPU. Elsewhere the polling loop is checked.
    """
    from b12x.comm.roce import _proxy

    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("RoCE proxy C checks require a C compiler")
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_idle_wait.c"
    binary = tmp_path / "check_idle_wait"
    harness.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True, timeout=60
    )
    print(run.stdout, end="")
    assert run.stdout.splitlines()[-1] == "OK"
