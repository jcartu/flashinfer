// RDMA proxy for the b12x RoCE one-shot all-reduce.
//
// One rank owns one pinned host region laid out as:
//
//   recv[src][slot]  (world * SLOTS * slot_bytes)  filled by peers' RDMA writes
//   flag[src][slot][rail] sequence number written on each rail after that rail's
//                         payload stripe
//   send[slot]       (SLOTS * slot_bytes)          staged by the local GPU kernel
//   ctrl             (8192 bytes)                u64 doorbell and error sequence,
//                                                u32 per-slot descriptors and diagnostics,
//                                                u64 chunk-ready words and credits
//
// The GPU kernel stages its input into send[seq & 1], publishes nbytes and seq
// in ctrl, then spins on flag[peer][seq & 1][rail] for every peer and rail.  The
// proxy thread
// below spins on ctrl.seq and, for every peer, stripes the payload across every
// rail.  A rail is one (local HCA, peer HCA) link chosen per peer at connect time:
// on a switched fabric rail h is HCA h on both ends; on a switchless ring each
// peer is reached through the HCAs cabled to it.  Each stripe is followed by its own 8-byte seq
// write on the same reliable QP, so its flag cannot become visible before its payload.  The GPU
// waits for every stripe flag before consuming the receive slot.  Nothing on the receive path
// involves the host.
//
// Each rail is n_lane reliable QPs between the same two HCAs (lanes).  A stripe and its seq
// write always share one lane, so the flag-after-payload guarantee holds per stripe.  One-shot
// stripes and ring relays use lane 0; two-shot and variable-length chunk c uses lane
// c % n_lane, so consecutive chunks of one peer and rail proceed on separate QPs.  No buffer
// lifetime argument depends on ordering between chunks or between operations on one QP:
// every one rests on flags, the kernel's waits and pipe_done, which counts every lane.
//
// Messages too large for one-shot latency to matter take the pipelined two-shot
// path instead (ctrl kind[slot] = 1).  The region then also holds
//
//   pipe_send          (pipe_bytes)                 staged input; our reduced shard
//   pipe_recv[src][2]  (world * 2 * shard_cap)       peers' reduce-scatter and
//                                                   all-gather chunks
//   pipe_flag[2][src][chunk][rail]                   seq after each chunk stripe
//
// Shard j covers packs [j * P / world, (j + 1) * P / world) of a P-pack message and
// is split into chunks of chunk_packs.  The kernel publishes ready_rs[c] = seq
// once every block staged chunk c of every peer's shard and ready_ag[c] = seq once
// chunk c of its own shard is reduced; the proxy posts each chunk as its word
// turns, so staging, the wire and the reduction overlap.  The two-shot buffers
// need one copy only: a rank leaves op N after every peer's all-gather of N
// arrived, which every peer sent after reducing all of our N chunks, and a peer
// sends its N + 1 all-gather only after our N + 1 reduce-scatter, which we post
// after our N kernel finished reading.  pipe_send is the exception: our own
// all-gather of N reads our reduced shard from it, and that send is not part of
// what lets our kernel N finish.  So once every write of op N completed, this
// thread sets ctrl pipe_done = seq, and the kernel publishes its epoch only after
// seeing it; otherwise our next two-shot op could stage over the shard while it
// was still to be sent, and peers would gather that input as our reduced values.
//
// The two halves of the two-shot path are also separate operations over the same
// buffers and flags: a reduce-scatter (ctrl kind[slot] = 3) stages and posts the
// phase-0 chunks only, and its kernel keeps the reduced shard; a shard gather
// (ctrl kind[slot] = 4) stages this rank's shard of the message into pipe_send
// and posts the phase-1 chunks only.  Each releases pipe_send through pipe_done
// like a complete two-shot op.  The single-copy argument above covers two-shot ops following any
// kind, a reduce-scatter following anything but a reduce-scatter, and a shard gather following a
// one-shot, variable-length or reduce-scatter op: in each case some write of op N + 1 that a peer
// needs before finishing N + 1 (or the predecessor's own completion) depends on that peer having
// started N + 1.  Two transitions lack that dependency.  After a reduce-scatter, our next
// reduce-scatter or two-shot posts phase-0 chunks as soon as our kernel staged them, while a peer's
// kernel may still be reducing the previous op from the same rows; after a two-shot or shard
// gather, our next shard gather posts phase-1 chunks while a peer may still be gathering.  Either
// write could replace a flag before the peer saw it (a wait timeout) or the rows it is reading
// (silent corruption).  For those transitions every rank writes a start-of-op credit, the op's
// seq, into ctrl credit[rank] of every peer as it begins the op (our kernel N + 1 rang, so our
// kernel N finished), and holds the hazardous phase until every peer's credit reached the op.  No
// other op posts or waits for credits, so one-shot and back-to-back two-shot traffic is unchanged.
// On the ring transports a credit to a rank that is not a neighbor travels on rail 0 as an
// empty mailbox write.
//
// On closed rings of three or more ranks, pipelined reduce-scatter (ctrl kind[slot] = 7),
// shard gather (ctrl kind[slot] = 8), and fused reduce-scatter plus all-gather (ctrl kind[slot]
// = 9) also run as bidirectional 1-hop ring collectives over pipe_send, pipe_recv, and
// pipe_flag.  Each direction (clockwise and counter-clockwise) owns half of the payload across
// W shards; every RDMA write targets a direct neighbor striped across all rails and rotated
// across n_lane QPs with no CPU mailbox relay.  pipe_recv holds 4 * (W - 1) half-shard slots
// of shard_cap / 2 (2 * (W - 1) for RS, 2 * (W - 1) for AG), and pipe_flag uses rows 0..1
// (RS) and W..W + 1 (AG).  Cross-family transitions between two-shot/pipe and ring_bidir ops
// exchange start-of-op credits because their pipe_recv layouts overlap.
//
// A cabled fabric can relay the all-gather chunks (phase 1 of a two-shot op or a shard gather)
// when its ranks form pairs joined by direct cables (roce_set_relay).  A rank then sends its
// reduced shard to its partner and to one rank in every other pair, which forwards each chunk to
// its own partner after the flags of every rail of that chunk arrived: from its pipe_recv row for
// the source to the same row and flags at the partner, each stripe again followed by its flag on
// the same queue pair.  The receiver waits on the same flags as for a direct write.  A forwarder
// reads the row between the chunk's arrival and its own pipe_done, which counts the forwarded
// writes, so the row's reuse rules are those of its kernel's reads.  The bytes are copied, not
// combined, so results are unchanged bit for bit.  With two pairs, each rank's two-shot traffic is
// half cable and half switch instead of one third cable.
//
// A variable-length all-gather (ctrl kind[slot] = 2) streams each rank's contribution, whose size
// the kernel reads from device memory, through
//
//   varlen_recv[slot][src]  (2 * world * varlen_bytes)  src's contribution of the slot's op;
//                                                       our own row is the posting source
//   varlen_flag[slot][src][chunk][rail]                 seq after each chunk stripe
//
// The kernel stages chunk c of its contribution into its own row and publishes
// ready_vl[c] = seq; the proxy posts the chunk to the same row of every peer.  Ops alternate
// slots: a kernel finishes on its peers' rows alone, so our op N + 1 may stage (and overwrite
// ready_vl) before this thread posted our op N.  Its rows and flags are the other slot's, a
// ready word of N + 1 also releases chunk c of N, and no peer can begin op N + 2, which would
// reuse N's slot, before receiving our N.
//
// A 4-rank closed ring can perform a two-step neighbor-only all-reduce over the
// one-shot send/recv/flag slots (ctrl kind[slot] = 5 for step 1, 6 for step 2).
// Each step splits an even-pack payload into two equal halves (lo and hi), writes
// lo directly to one 1-hop neighbor and hi directly to the other with no CPU
// mailbox relay, and alternates which neighbor receives which half between steps
// so every rank obtains the full sum in two direct hops.
//
// This file is compiled by b12x.comm.roce._proxy at first use with the host
// gcc and libibverbs; it must stay plain C with no CUDA dependency.

#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

#define ROCE_MAX_PEERS 16
#define ROCE_MAX_HCAS 4
#define ROCE_MAX_RAILS 2
#define ROCE_MAX_LANES 4
#define ROCE_SLOTS 2
#define ROCE_FLAG_STRIDE 128
#define ROCE_PORT 1
#define ROCE_SEND_DEPTH 512
// Signaled-op ceilings per (HCA, peer, lane) QP. Direct stripes chain two WRs
// and ring relay packets chain three. Keeping local origin writes strictly
// below the relay forwarding cap preserves lane-0 priority for inbound relays
// while leaving room for up to ROCE_MAX_PEERS * RING_WINDOW unreserved
// per-origin ACKs plus provider SQE overhead.
#define ROCE_RELAY_OPS (ROCE_SEND_DEPTH / 8u)
#define ROCE_RESERVE_OPS 48u
_Static_assert(ROCE_RESERVE_OPS < ROCE_RELAY_OPS,
               "local origin reserve limit must stay strictly below relay cap");
#define ROCE_ABI_VERSION 15
#define ROCE_MAX_CHUNKS 64
#define ROCE_VARLEN_MAX_CHUNKS 512
#define ROCE_CTRL_BYTES 8192
// Control-page byte offsets. Sequence words are u64; descriptors and diagnostics are u32.
#define CTRL_SEQ 0x0000
#define CTRL_ERROR 0x0008
#define CTRL_SLOT_NBYTES 0x0010
#define CTRL_SLOT_KIND 0x0018
#define CTRL_SLOT_CHUNK_PACKS 0x0020
#define CTRL_SLOT_CHUNKS 0x0028
#define CTRL_ERROR_PEER 0x0030
#define CTRL_ERROR_HCA 0x0034
#define CTRL_ERROR_KIND 0x0038
#define CTRL_RESERVED 0x003C
#define CTRL_PIPE_DONE 0x0080
#define CTRL_READY_RS 0x0100
#define CTRL_READY_AG 0x0300
#define CTRL_READY_VL 0x0500
#define CTRL_CREDIT 0x1500

_Static_assert(CTRL_SEQ % 8 == 0 && CTRL_SEQ + 1 * 8 <= CTRL_ERROR,
               "CTRL_SEQ must be aligned and fit before CTRL_ERROR");
_Static_assert(CTRL_ERROR % 8 == 0 && CTRL_ERROR + 1 * 8 <= CTRL_SLOT_NBYTES,
               "CTRL_ERROR must be aligned and fit before CTRL_SLOT_NBYTES");
_Static_assert(CTRL_SLOT_NBYTES % 4 == 0 && CTRL_SLOT_NBYTES + 2 * 4 <= CTRL_SLOT_KIND,
               "CTRL_SLOT_NBYTES must be aligned and fit before CTRL_SLOT_KIND");
_Static_assert(CTRL_SLOT_KIND % 4 == 0 && CTRL_SLOT_KIND + 2 * 4 <= CTRL_SLOT_CHUNK_PACKS,
               "CTRL_SLOT_KIND must be aligned and fit before CTRL_SLOT_CHUNK_PACKS");
_Static_assert(CTRL_SLOT_CHUNK_PACKS % 4 == 0 && CTRL_SLOT_CHUNK_PACKS + 2 * 4 <= CTRL_SLOT_CHUNKS,
               "CTRL_SLOT_CHUNK_PACKS must be aligned and fit before CTRL_SLOT_CHUNKS");
_Static_assert(CTRL_SLOT_CHUNKS % 4 == 0 && CTRL_SLOT_CHUNKS + 2 * 4 <= CTRL_ERROR_PEER,
               "CTRL_SLOT_CHUNKS must be aligned and fit before CTRL_ERROR_PEER");
_Static_assert(CTRL_ERROR_PEER % 4 == 0 && CTRL_ERROR_PEER + 1 * 4 <= CTRL_ERROR_HCA,
               "CTRL_ERROR_PEER must be aligned and fit before CTRL_ERROR_HCA");
_Static_assert(CTRL_ERROR_HCA % 4 == 0 && CTRL_ERROR_HCA + 1 * 4 <= CTRL_ERROR_KIND,
               "CTRL_ERROR_HCA must be aligned and fit before CTRL_ERROR_KIND");
_Static_assert(CTRL_ERROR_KIND % 4 == 0 && CTRL_ERROR_KIND + 1 * 4 <= CTRL_RESERVED,
               "CTRL_ERROR_KIND must be aligned and fit before CTRL_RESERVED");
_Static_assert(CTRL_RESERVED % 4 == 0 && CTRL_RESERVED + 1 * 4 <= CTRL_PIPE_DONE,
               "CTRL_RESERVED must be aligned and fit before CTRL_PIPE_DONE");
_Static_assert(CTRL_PIPE_DONE % 8 == 0 && CTRL_PIPE_DONE + 1 * 8 <= CTRL_READY_RS,
               "CTRL_PIPE_DONE must be aligned and fit before CTRL_READY_RS");
_Static_assert(CTRL_READY_RS % 8 == 0 && CTRL_READY_RS + ROCE_MAX_CHUNKS * 8 <= CTRL_READY_AG,
               "CTRL_READY_RS must be aligned and fit before CTRL_READY_AG");
_Static_assert(CTRL_READY_AG % 8 == 0 && CTRL_READY_AG + ROCE_MAX_CHUNKS * 8 <= CTRL_READY_VL,
               "CTRL_READY_AG must be aligned and fit before CTRL_READY_VL");
_Static_assert(CTRL_READY_VL % 8 == 0 && CTRL_READY_VL + ROCE_VARLEN_MAX_CHUNKS * 8 <= CTRL_CREDIT,
               "CTRL_READY_VL must be aligned and fit before CTRL_CREDIT");
_Static_assert(CTRL_CREDIT % 8 == 0 && CTRL_CREDIT + ROCE_MAX_PEERS * 8 <= ROCE_CTRL_BYTES,
               "CTRL_CREDIT must be aligned and fit before ROCE_CTRL_BYTES");
_Static_assert(CTRL_PIPE_DONE % ROCE_FLAG_STRIDE == 0 &&
                   CTRL_PIPE_DONE + ROCE_FLAG_STRIDE <= CTRL_READY_RS,
               "pipe release must occupy its own cache line");

static inline volatile uint64_t* ctrl_u64(volatile uint8_t* ctrl, size_t offset) {
  return (volatile uint64_t*)(ctrl + offset);
}
static inline volatile uint32_t* ctrl_u32(volatile uint8_t* ctrl, size_t offset) {
  return (volatile uint32_t*)(ctrl + offset);
}
// Phases of a pipelined op that must wait for every peer's start-of-op credit.
#define CREDIT_RS 1u
#define CREDIT_AG 2u
#define KIND_ONESHOT 0
#define KIND_TWOSHOT 1
#define KIND_VARLEN 2
#define KIND_REDUCE_SCATTER 3
#define KIND_GATHER_SHARDS 4
#define KIND_RING2_STEP1 5u
#define KIND_RING2_STEP2 6u
#define KIND_RING_RS 7
#define KIND_RING_AG 8
#define KIND_RING_RSAG 9
// Two-step ring direct writes signal 1 in RING2_SIGNAL_STRIDE ops per (HCA, peer)
// QP. Capping signaled outstanding ops at RING2_MAX_OUTSTANDING keeps at most
// RING2_MAX_OUTSTANDING * RING2_SIGNAL_STRIDE * 2 + (RING2_SIGNAL_STRIDE - 1) * 2
// = 222 WRs in flight on a 512-deep send queue, leaving room for up to
// ROCE_RELAY_OPS three-WR relay ops (192 WRs) plus world=4 ring ACKs (64 WRs).
#define RING2_SIGNAL_STRIDE 16u
#define RING2_MAX_OUTSTANDING 6u
_Static_assert((RING2_SIGNAL_STRIDE & (RING2_SIGNAL_STRIDE - 1u)) == 0,
               "RING2_SIGNAL_STRIDE must be a power of two");
// Hardware-hairpin multi-hop transit pacing: keep total in-flight bytes per
// egress HCA across all multi-hop peers and lanes strictly below ConnectX-7's
// 512 KiB internal hairpin RQ SRAM so multi-MB pipelined, varlen, and large
// one-shot writes stay lossless on stock mode legacy + Global Pause without
// CPU mailbox relaying or PFC/switchdev.
#define HAIRPIN_SEG_BYTES (64u * 1024u)
#define HAIRPIN_MAX_INFLIGHT_SEGS 2u
_Static_assert(HAIRPIN_MAX_INFLIGHT_SEGS < ROCE_RESERVE_OPS,
               "hairpin pacing cap must fit within local origin reserve limit");
// run_pipe_op phase mask: reduce-scatter chunks, all-gather chunks.
#define PIPE_PHASE_RS 1u
#define PIPE_PHASE_AG 2u
// Model graphs leave sub-millisecond gaps between collectives.  Keep the
// proxy hot across those gaps; sleeping there adds one scheduler wakeup to
// every collective on the graph's critical path.  On aarch64 Linux cores with
// FEAT_WFxT, mesh transports wait in WFET instead of spinning (see
// roce_wait_change); no scheduler wakeup is involved there either.
#define ROCE_IDLE_SPINS 20000000

// Experimental neighbor transport in rank order. Only the two cable-neighbor QPs
// connect. Non-neighbor writes cross CPU-driven, bounded RDMA mailboxes.
// No GPU program or captured address depends on these startup-owned buffers.
//
// Every original sender owns RING_WINDOW mailbox slots per rail at every rank,
// so up to RING_WINDOW packets per sender and rail are in flight at once.
// The startup region, sized for the world, holds per (origin, rail, slot):
// mailboxes, then 8-byte acknowledgment words, then outgoing descriptors.
#define RING_CHUNK_BYTES 65536
#define RING_WINDOW 16
#define RING_COMPLETION (UINT64_C(1) << 63)
_Static_assert(ROCE_RELAY_OPS * 3u + ROCE_MAX_PEERS * RING_WINDOW <= ROCE_SEND_DEPTH,
               "send queue depth must hold reserved/relay chains plus all per-origin ring ACKs");
_Static_assert(RING2_MAX_OUTSTANDING* RING2_SIGNAL_STRIDE * 2u + (RING2_SIGNAL_STRIDE - 1u) * 2u +
                       ROCE_RELAY_OPS * 3u + 4u * RING_WINDOW <=
                   ROCE_SEND_DEPTH,
               "batched ring2 WRs plus relay chains and world=4 ACKs must fit ROCE_SEND_DEPTH");
typedef struct {
  uint64_t serial, target, offset, flag_offset, flag_value, nbytes, previous;
  uint8_t padding[72];
} ring_descriptor_t;
typedef struct {
  ring_descriptor_t descriptor;
  uint8_t data[RING_CHUNK_BYTES];
} ring_mailbox_t;

static size_t ring_slot(int origin, int rail, int slot) {
  return ((size_t)origin * ROCE_MAX_RAILS + (size_t)rail) * RING_WINDOW + (size_t)slot;
}
static size_t ring_slots(int world) { return (size_t)world * ROCE_MAX_RAILS * RING_WINDOW; }
static size_t ring_inbox_offset(size_t i) { return i * sizeof(ring_mailbox_t); }
static size_t ring_ack_offset(int world, size_t i) {
  return ring_slots(world) * sizeof(ring_mailbox_t) + i * sizeof(uint64_t);
}
static size_t ring_outgoing_offset(int world, size_t i) {
  return ring_slots(world) * (sizeof(ring_mailbox_t) + sizeof(uint64_t)) +
         i * sizeof(ring_descriptor_t);
}
static size_t ring_bytes(int world) {
  return ring_slots(world) *
         (sizeof(ring_mailbox_t) + sizeof(uint64_t) + sizeof(ring_descriptor_t));
}

typedef struct {
  uint64_t region_addr;
  uint64_t ring_addr;
  uint32_t ring_rkey[ROCE_MAX_HCAS];
  uint32_t rkey[ROCE_MAX_HCAS];
  uint16_t lid[ROCE_MAX_HCAS];
  uint8_t gid[ROCE_MAX_HCAS][16];
  uint32_t mtu[ROCE_MAX_HCAS];
  uint32_t qp_num[ROCE_MAX_HCAS][ROCE_MAX_PEERS][ROCE_MAX_LANES];
  uint32_t lanes;
  uint32_t ring_window;
  uint64_t ring_bytes;
} roce_blob_t;

typedef struct {
  struct ibv_context* ctx;
  struct ibv_pd* pd;
  struct ibv_mr* mr;
  struct ibv_cq* cq;
  struct ibv_qp* qp[ROCE_MAX_PEERS][ROCE_MAX_LANES];
  uint32_t outstanding[ROCE_MAX_PEERS][ROCE_MAX_LANES];
  uint8_t ring2_unsignaled[ROCE_MAX_PEERS];
  uint64_t writes_completed;
  uint64_t bytes_posted;
  union ibv_gid gid;
  uint16_t lid;
  enum ibv_mtu mtu;
  uint32_t max_inline;
  int gid_index;
} roce_hca_t;

typedef struct {
  int world;
  int rank;
  int n_hca;
  int n_rail;
  int n_lane;
  int traffic_class;
  roce_hca_t hca[ROCE_MAX_HCAS];
  uint8_t* region;
  size_t region_bytes;
  size_t slot_bytes;
  size_t recv_off;
  size_t flag_off;
  size_t send_off;
  size_t ctrl_off;
  size_t pipe_bytes;
  size_t pipe_send_off;
  size_t pipe_recv_off;
  size_t pipe_flag_off;
  size_t shard_cap;
  size_t varlen_bytes;
  size_t varlen_recv_off;
  size_t varlen_flag_off;
  int started;
  uint64_t peer_addr[ROCE_MAX_PEERS];
  // Per peer and rail: the local HCA that carries it and the peer's rkey on the
  // remote HCA at the other end of that link.
  int rail_hca[ROCE_MAX_PEERS][ROCE_MAX_RAILS];
  uint32_t peer_rkey[ROCE_MAX_RAILS][ROCE_MAX_PEERS];
  pthread_t thread;
  atomic_int running;
  atomic_int failed;
  uint64_t last_seq;
  uint32_t last_kind;  // kind of op last_seq (KIND_ONESHOT before the first op)
  uint64_t ops_posted;
  uint64_t writes_completed;
  uint8_t* ring;
  int ring_open;  // the ring is a line: no link between rank 0 and rank world - 1
  struct ibv_mr* ring_mr[ROCE_MAX_HCAS];
  uint64_t ring_addr[ROCE_MAX_PEERS];
  uint32_t ring_rkey[ROCE_MAX_RAILS][ROCE_MAX_PEERS];
  uint64_t ring_serial[ROCE_MAX_RAILS];
  uint64_t ring_seen[ROCE_MAX_PEERS][ROCE_MAX_RAILS][RING_WINDOW];
  int ring_pending[ROCE_MAX_PEERS][ROCE_MAX_RAILS][RING_WINDOW];
  // Validated copies of each in-flight mailbox's target and previous hop. The
  // mailbox is remote-writable, so completions index by these, never by the
  // descriptor as it reads later.
  uint8_t ring_target[ROCE_MAX_PEERS][ROCE_MAX_RAILS][RING_WINDOW];
  uint8_t ring_previous[ROCE_MAX_PEERS][ROCE_MAX_RAILS][RING_WINDOW];
  uint64_t ring_inflight[ROCE_MAX_PEERS][ROCE_MAX_RAILS][RING_WINDOW];
  uint8_t ring_relays_origin[ROCE_MAX_PEERS];
  uint64_t ring_forwarded;
  // All-gather relay (roce_set_relay): per peer, the rank that forwards our chunks to it (-1: we
  // send them); per source, the rank we forward its chunks to (-1: none).
  int relay;
  int8_t relay_via[ROCE_MAX_PEERS];
  int8_t relay_to[ROCE_MAX_PEERS];
  uint64_t relay_forwarded;
  // Hardware-hairpin transit peer mask (roce_set_hairpin_peers): non-zero for peers reached
  // through intermediate NIC hairpinning rather than a direct cable.
  int hairpin_pacing;
  uint8_t hairpin_peer[ROCE_MAX_PEERS];
  char err[512];
} roce_ctx_t;

static int drain_all(roce_ctx_t* c);
static int ring_complete(roce_ctx_t* c, int src, int rail, int slot);
static ring_mailbox_t* ring_inbox(const roce_ctx_t* c, int origin, int rail, int slot) {
  return (ring_mailbox_t*)(c->ring + ring_inbox_offset(ring_slot(origin, rail, slot)));
}
static uint64_t* ring_ack(const roce_ctx_t* c, int origin, int rail, int slot) {
  return (uint64_t*)(c->ring + ring_ack_offset(c->world, ring_slot(origin, rail, slot)));
}
static ring_descriptor_t* ring_outgoing(const roce_ctx_t* c, int origin, int rail, int slot) {
  return (ring_descriptor_t*)(c->ring +
                              ring_outgoing_offset(c->world, ring_slot(origin, rail, slot)));
}
// Next hop from `from` toward `target`: on a line always toward it; on a cycle the shorter way,
// clockwise on a tie.
static int ring_next_from(const roce_ctx_t* c, int from, int target) {
  if (c->ring_open) return target > from ? from + 1 : from - 1;
  int clockwise = (target - from + c->world) % c->world;
  int counter = (from - target + c->world) % c->world;
  return clockwise <= counter ? (from + 1) % c->world : (from + c->world - 1) % c->world;
}
static int ring_next(const roce_ctx_t* c, int target) { return ring_next_from(c, c->rank, target); }
static int ring_relayed(const roce_ctx_t* c, int peer) {
  if (c->ring == NULL || peer == c->rank) return 0;
  if (c->ring_open) return peer != c->rank + 1 && peer != c->rank - 1;
  return peer != (c->rank + 1) % c->world && peer != (c->rank + c->world - 1) % c->world;
}

void roce_destroy(roce_ctx_t* c);

static void set_err(roce_ctx_t* c, const char* what, int e) {
  snprintf(c->err, sizeof(c->err), "%s: %s", what, e ? strerror(e) : "failed");
}

int roce_abi_version(void) { return ROCE_ABI_VERSION; }

int roce_layout(int world, uint64_t slot_bytes, uint64_t pipe_bytes, uint64_t varlen_bytes,
                uint64_t* out) {
  // out = {recv_off, flag_off, send_off, ctrl_off, total_bytes, flag_stride, slots,
  //        pipe_send_off, pipe_recv_off, pipe_flag_off, shard_cap, max_chunks, pipe_bytes,
  //        varlen_recv_off, varlen_flag_off, varlen_bytes, varlen_max_chunks}
  if (world < 2 || world > ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes % 4096) != 0 ||
      (pipe_bytes % 4096) != 0 || (varlen_bytes % 4096) != 0 ||
      varlen_bytes > ((uint64_t)1 << 32)) {
    return -1;
  }
  // Reject a layout whose arithmetic would wrap; the caller sizes slots from
  // configuration, so a wrapped region must fail here rather than at the NIC.
  uint64_t recv_bytes, flag_bytes, send_bytes, send_off, ctrl_off, pipe_send_off, pipe_recv_off,
      pipe_flag_off, pipe_recv_bytes, total;
  if (slot_bytes > ((uint64_t)1 << 40) || pipe_bytes > ((uint64_t)1 << 32) ||
      __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS, slot_bytes, &recv_bytes) ||
      __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS * ROCE_MAX_RAILS,
                             (uint64_t)ROCE_FLAG_STRIDE, &flag_bytes) ||
      __builtin_mul_overflow((uint64_t)ROCE_SLOTS, slot_bytes, &send_bytes) ||
      __builtin_add_overflow(recv_bytes, flag_bytes, &send_off) ||
      __builtin_add_overflow(send_off, send_bytes, &ctrl_off) ||
      __builtin_add_overflow(ctrl_off, (uint64_t)ROCE_CTRL_BYTES, &pipe_send_off)) {
    return -1;
  }
  // A shard holds at most ceil(packs / world) packs.
  uint64_t shard_cap = (pipe_bytes / 16 + (uint64_t)world - 1) / (uint64_t)world * 16;
  shard_cap = (shard_cap + 4095) / 4096 * 4096;
  pipe_recv_off = pipe_send_off + pipe_bytes;
  pipe_recv_bytes = (uint64_t)world * 2 * shard_cap;
  pipe_flag_off = pipe_recv_off + pipe_recv_bytes;
  uint64_t pipe_flag_bytes =
      pipe_bytes == 0 ? 0
                      : (uint64_t)2 * world * ROCE_MAX_CHUNKS * ROCE_MAX_RAILS * ROCE_FLAG_STRIDE;
  // The variable-length area follows; without one the region is unchanged.
  uint64_t varlen_recv_off = pipe_flag_off + pipe_flag_bytes;
  uint64_t varlen_flag_off = varlen_recv_off + (uint64_t)ROCE_SLOTS * world * varlen_bytes;
  uint64_t varlen_flag_bytes = varlen_bytes == 0
                                   ? 0
                                   : (uint64_t)ROCE_SLOTS * world * ROCE_VARLEN_MAX_CHUNKS *
                                         ROCE_MAX_RAILS * ROCE_FLAG_STRIDE;
  total = varlen_flag_off + varlen_flag_bytes;
  uint64_t recv_off = 0;
  uint64_t flag_off = recv_off + recv_bytes;
  out[0] = recv_off;
  out[1] = flag_off;
  out[2] = send_off;
  out[3] = ctrl_off;
  out[4] = total;
  out[5] = ROCE_FLAG_STRIDE;
  out[6] = ROCE_SLOTS;
  out[7] = pipe_send_off;
  out[8] = pipe_recv_off;
  out[9] = pipe_flag_off;
  out[10] = shard_cap;
  out[11] = ROCE_MAX_CHUNKS;
  out[12] = pipe_bytes;
  out[13] = varlen_recv_off;
  out[14] = varlen_flag_off;
  out[15] = varlen_bytes;
  out[16] = ROCE_VARLEN_MAX_CHUNKS;
  return 0;
}

uint64_t roce_blob_bytes(void) { return sizeof(roce_blob_t); }

static int open_hca(roce_ctx_t* c, int h, const char* name, int gid_index) {
  int num = 0;
  struct ibv_device** list = ibv_get_device_list(&num);
  if (list == NULL) {
    set_err(c, "ibv_get_device_list", errno);
    return -1;
  }
  struct ibv_device* dev = NULL;
  for (int i = 0; i < num; i++) {
    if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
      dev = list[i];
      break;
    }
  }
  if (dev == NULL) {
    ibv_free_device_list(list);
    snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
    return -1;
  }
  roce_hca_t* hca = &c->hca[h];
  hca->ctx = ibv_open_device(dev);
  ibv_free_device_list(list);
  if (hca->ctx == NULL) {
    set_err(c, "ibv_open_device", errno);
    return -1;
  }
  struct ibv_port_attr port;
  if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) {
    set_err(c, "ibv_query_port", errno);
    return -1;
  }
  if (port.state != IBV_PORT_ACTIVE) {
    snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, ROCE_PORT);
    return -1;
  }
  hca->lid = port.lid;
  hca->mtu = port.active_mtu;
  hca->gid_index = gid_index;
  if (ibv_query_gid(hca->ctx, ROCE_PORT, hca->gid_index, &hca->gid) != 0) {
    set_err(c, "ibv_query_gid", errno);
    return -1;
  }
  hca->pd = ibv_alloc_pd(hca->ctx);
  if (hca->pd == NULL) {
    set_err(c, "ibv_alloc_pd", errno);
    return -1;
  }
  hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (hca->mr == NULL) {
    set_err(c, "ibv_reg_mr(pinned region)", errno);
    return -1;
  }
  hca->cq = ibv_create_cq(hca->ctx, ROCE_SEND_DEPTH * ROCE_MAX_PEERS * c->n_lane, NULL, NULL, 0);
  if (hca->cq == NULL) {
    set_err(c, "ibv_create_cq", errno);
    return -1;
  }
  hca->max_inline = UINT32_MAX;
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank) {
      continue;
    }
    struct ibv_qp_init_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.send_cq = hca->cq;
    attr.recv_cq = hca->cq;
    attr.qp_type = IBV_QPT_RC;
    attr.cap.max_send_wr = ROCE_SEND_DEPTH;
    attr.cap.max_recv_wr = 1;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    for (int l = 0; l < c->n_lane; l++) {
      attr.cap.max_inline_data = 256;
      hca->qp[p][l] = ibv_create_qp(hca->pd, &attr);
      if (hca->qp[p][l] == NULL) {
        attr.cap.max_inline_data = 16;
        hca->qp[p][l] = ibv_create_qp(hca->pd, &attr);
      }
      if (hca->qp[p][l] == NULL) {
        set_err(c, "ibv_create_qp", errno);
        return -1;
      }
      if (attr.cap.max_inline_data < 8) {
        snprintf(c->err, sizeof(c->err), "HCA %d granted max_inline_data=%u, need at least 8 bytes",
                 h, attr.cap.max_inline_data);
        return -1;
      }
      if (attr.cap.max_inline_data < hca->max_inline) {
        hca->max_inline = attr.cap.max_inline_data;
      }
      struct ibv_qp_attr init;
      memset(&init, 0, sizeof(init));
      init.qp_state = IBV_QPS_INIT;
      init.pkey_index = 0;
      init.port_num = ROCE_PORT;
      init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
      int rc = ibv_modify_qp(hca->qp[p][l], &init,
                             IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
      if (rc != 0) {
        set_err(c, "ibv_modify_qp(INIT)", rc);
        return -1;
      }
    }
  }
  return 0;
}

roce_ctx_t* roce_create_with_gids(int world, int rank, const char* const* hca_names, int n_hca,
                                  const int* gid_indices, int traffic_class, int n_lane,
                                  void* region, uint64_t region_bytes, uint64_t slot_bytes,
                                  uint64_t pipe_bytes, uint64_t varlen_bytes, char* err,
                                  uint64_t err_len) {
  uint64_t layout[17];
  if (roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes, layout) != 0 ||
      layout[4] > region_bytes || rank < 0 || rank >= world || n_hca < 1 || n_hca > ROCE_MAX_HCAS ||
      gid_indices == NULL || traffic_class < 0 || traffic_class > 255 || n_lane < 1 ||
      n_lane > ROCE_MAX_LANES) {
    snprintf(err, err_len, "invalid roce runtime geometry");
    return NULL;
  }
  for (int h = 0; h < n_hca; h++) {
    if (gid_indices[h] < 0 || gid_indices[h] > 255) {
      snprintf(err, err_len, "invalid roce gid index %d for HCA %d", gid_indices[h], h);
      return NULL;
    }
  }
  roce_ctx_t* c = calloc(1, sizeof(*c));
  if (c == NULL) {
    snprintf(err, err_len, "out of memory");
    return NULL;
  }
  c->world = world;
  c->rank = rank;
  c->n_hca = n_hca;
  c->traffic_class = traffic_class;
  c->n_lane = n_lane;
  c->region = region;
  c->region_bytes = region_bytes;
  c->slot_bytes = slot_bytes;
  c->recv_off = layout[0];
  c->flag_off = layout[1];
  c->send_off = layout[2];
  c->ctrl_off = layout[3];
  c->pipe_send_off = layout[7];
  c->pipe_recv_off = layout[8];
  c->pipe_flag_off = layout[9];
  c->shard_cap = layout[10];
  c->pipe_bytes = layout[12];
  c->varlen_recv_off = layout[13];
  c->varlen_flag_off = layout[14];
  c->varlen_bytes = layout[15];
  for (int h = 0; h < n_hca; h++) {
    if (open_hca(c, h, hca_names[h], gid_indices[h]) != 0) {
      snprintf(err, err_len, "%s", c->err);
      roce_destroy(c);
      return NULL;
    }
  }
  return c;
}

roce_ctx_t* roce_create(int world, int rank, const char* const* hca_names, int n_hca, int gid_index,
                        int traffic_class, int n_lane, void* region, uint64_t region_bytes,
                        uint64_t slot_bytes, uint64_t pipe_bytes, uint64_t varlen_bytes, char* err,
                        uint64_t err_len) {
  int gids[ROCE_MAX_HCAS];
  for (int h = 0; h < ROCE_MAX_HCAS; h++) {
    gids[h] = gid_index;
  }
  return roce_create_with_gids(world, rank, hca_names, n_hca, gids, traffic_class, n_lane, region,
                               region_bytes, slot_bytes, pipe_bytes, varlen_bytes, err, err_len);
}

// Enable before exchanging blobs; startup allocation, never during replay.
int roce_enable_ring_open(roce_ctx_t* c);
int roce_enable_ring(roce_ctx_t* c) {
  if ((c->world < 2 || c->world > ROCE_MAX_PEERS) || c->started || c->ring != NULL ||
      c->hairpin_pacing) {
    snprintf(c->err, sizeof(c->err),
             "experimental ring requires 2..16 ranks without hairpin pacing before connect");
    return -1;
  }
  void* memory = NULL;
  int rc = posix_memalign(&memory, 4096, ring_bytes(c->world));
  if (rc != 0) {
    set_err(c, "ring mailbox allocation", rc);
    return -1;
  }
  c->ring = memory;
  memset(c->ring, 0, ring_bytes(c->world));
  for (int h = 0; h < c->n_hca; h++) {
    c->ring_mr[h] = ibv_reg_mr(c->hca[h].pd, c->ring, ring_bytes(c->world),
                               IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (c->ring_mr[h] == NULL) {
      set_err(c, "register ring mailboxes", errno);
      return -1;
    }
  }
  return 0;
}

// The ring as a line in rank order: ranks 0 and world - 1 have one neighbor each and share no link.
int roce_enable_ring_open(roce_ctx_t* c) {
  if (roce_enable_ring(c) != 0) return -1;
  c->ring_open = 1;
  return 0;
}

int roce_local_blob(roce_ctx_t* c, void* out, uint64_t out_len) {
  if (out_len < sizeof(roce_blob_t)) {
    return -1;
  }
  roce_blob_t blob;
  memset(&blob, 0, sizeof(blob));
  blob.region_addr = (uint64_t)(uintptr_t)c->region;
  blob.ring_addr = (uint64_t)(uintptr_t)c->ring;
  blob.lanes = (uint32_t)c->n_lane;
  blob.ring_window = c->ring == NULL ? 0 : (uint32_t)RING_WINDOW;
  blob.ring_bytes = c->ring == NULL ? 0 : (uint64_t)ring_bytes(c->world);
  for (int h = 0; h < c->n_hca; h++) {
    blob.rkey[h] = c->hca[h].mr->rkey;
    blob.ring_rkey[h] = c->ring == NULL ? 0 : c->ring_mr[h]->rkey;
    blob.lid[h] = c->hca[h].lid;
    blob.mtu[h] = (uint32_t)c->hca[h].mtu;
    memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
    for (int p = 0; p < c->world; p++) {
      for (int l = 0; l < c->n_lane; l++) {
        blob.qp_num[h][p][l] = (p == c->rank) ? 0 : c->hca[h].qp[p][l]->qp_num;
      }
    }
  }
  memcpy(out, &blob, sizeof(blob));
  return 0;
}

// Move local HCA h's queue pair `lane` for rank p to RTS, connected to the same lane of the
// peer's HCA r.
static int connect_qp(roce_ctx_t* c, int h, int r, int p, int lane, const roce_blob_t* peer) {
  roce_hca_t* hca = &c->hca[h];
  struct ibv_qp_attr rtr;
  memset(&rtr, 0, sizeof(rtr));
  rtr.qp_state = IBV_QPS_RTR;
  rtr.path_mtu =
      (enum ibv_mtu)(peer->mtu[r] < (uint32_t)hca->mtu ? peer->mtu[r] : (uint32_t)hca->mtu);
  rtr.dest_qp_num = peer->qp_num[r][c->rank][lane];
  rtr.rq_psn = 0;
  rtr.max_dest_rd_atomic = 1;
  rtr.min_rnr_timer = 12;
  rtr.ah_attr.is_global = 1;
  rtr.ah_attr.dlid = peer->lid[r];
  rtr.ah_attr.sl = 0;
  rtr.ah_attr.src_path_bits = 0;
  rtr.ah_attr.port_num = ROCE_PORT;
  memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[r], 16);
  rtr.ah_attr.grh.sgid_index = (uint8_t)hca->gid_index;
  rtr.ah_attr.grh.hop_limit = 64;
  rtr.ah_attr.grh.traffic_class = (uint8_t)c->traffic_class;
  rtr.ah_attr.grh.flow_label = 0;
  int rc = ibv_modify_qp(hca->qp[p][lane], &rtr,
                         IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                             IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  if (rc != 0) {
    set_err(c, "ibv_modify_qp(RTR)", rc);
    return -1;
  }
  struct ibv_qp_attr rts;
  memset(&rts, 0, sizeof(rts));
  rts.qp_state = IBV_QPS_RTS;
  rts.timeout = 14;
  rts.retry_cnt = 7;
  rts.rnr_retry = 7;
  rts.sq_psn = 0;
  rts.max_rd_atomic = 1;
  rc = ibv_modify_qp(hca->qp[p][lane], &rts,
                     IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                         IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
  if (rc != 0) {
    set_err(c, "ibv_modify_qp(RTS)", rc);
    return -1;
  }
  return 0;
}

// routes holds world * n_rail * 2 ints: for peer p and rail k, the local HCA
// index then the peer's HCA index of the link that carries the rail (the
// entries for this rank are ignored).  Both ends must pass mirrored routes.
int roce_connect(roce_ctx_t* c, const void* blobs, uint64_t blobs_len, const int32_t* routes,
                 int n_rail) {
  if (blobs_len < sizeof(roce_blob_t) * (uint64_t)c->world) {
    snprintf(c->err, sizeof(c->err), "peer blob buffer too small");
    return -1;
  }
  if (n_rail < 1 || n_rail > ROCE_MAX_RAILS) {
    snprintf(c->err, sizeof(c->err), "invalid rail count %d", n_rail);
    return -1;
  }
  const uint32_t expected_ring_window = c->ring == NULL ? 0 : (uint32_t)RING_WINDOW;
  const uint64_t expected_ring_bytes = c->ring == NULL ? 0 : (uint64_t)ring_bytes(c->world);
  const roce_blob_t* all = (const roce_blob_t*)blobs;
  for (int p = 0; p < c->world; p++) {
    if ((all[p].ring_addr != 0) != (c->ring != NULL)) {
      snprintf(c->err, sizeof(c->err), "ranks disagree on experimental ring transport");
      return -1;
    }
    if (all[p].lanes != (uint32_t)c->n_lane) {
      snprintf(c->err, sizeof(c->err), "rank %d uses %u queue-pair lanes where this rank uses %d",
               p, all[p].lanes, c->n_lane);
      return -1;
    }
    if (all[p].ring_window != expected_ring_window || all[p].ring_bytes != expected_ring_bytes) {
      snprintf(c->err, sizeof(c->err),
               "rank %d uses ring window %u (%llu bytes) where this rank uses %u (%llu bytes)", p,
               all[p].ring_window, (unsigned long long)all[p].ring_bytes, expected_ring_window,
               (unsigned long long)expected_ring_bytes);
      return -1;
    }
    c->peer_addr[p] = all[p].region_addr;
    c->ring_addr[p] = all[p].ring_addr;
  }
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank || ring_relayed(c, p)) {
      continue;
    }
    for (int k = 0; k < n_rail; k++) {
      int h = routes[(p * n_rail + k) * 2];
      int r = routes[(p * n_rail + k) * 2 + 1];
      if (h < 0 || h >= c->n_hca || r < 0 || r >= ROCE_MAX_HCAS || all[p].mtu[r] == 0 ||
          all[p].qp_num[r][c->rank][0] == 0) {
        snprintf(c->err, sizeof(c->err), "invalid route to rank %d rail %d: %d -> %d", p, k, h, r);
        return -1;
      }
      for (int j = 0; j < k; j++) {
        if (c->rail_hca[p][j] == h) {
          snprintf(c->err, sizeof(c->err), "rank %d rails %d and %d share HCA %d", p, j, k, h);
          return -1;
        }
      }
      c->rail_hca[p][k] = h;
    }
  }
  c->n_rail = n_rail;
  memset(c->ring_relays_origin, 0, sizeof(c->ring_relays_origin));
  if (c->ring != NULL) {
    for (int origin = 0; origin < c->world; origin++) {
      if (origin == c->rank) continue;
      for (int target = 0; target < c->world; target++) {
        if (target == origin || target == c->rank) continue;
        int cur = origin;
        for (int hop = 0; hop < c->world && cur != target; hop++) {
          cur = ring_next_from(c, cur, target);
          if (cur == c->rank) {
            c->ring_relays_origin[origin] = 1;
            break;
          }
        }
      }
    }
  }
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank || ring_relayed(c, p)) {
      continue;
    }
    c->peer_addr[p] = all[p].region_addr;
    for (int k = 0; k < n_rail; k++) {
      int h = c->rail_hca[p][k];
      int r = routes[(p * n_rail + k) * 2 + 1];
      c->peer_rkey[k][p] = all[p].rkey[r];
      c->ring_rkey[k][p] = all[p].ring_rkey[r];
      for (int l = 0; l < c->n_lane; l++) {
        if (connect_qp(c, h, r, p, l, &all[p]) != 0) {
          return -1;
        }
      }
    }
  }
  return 0;
}

// plan holds 2 * world ints: plan[p] is the rank that forwards our all-gather chunks to rank p
// (-1: we send them ourselves) and plan[world + s] the rank we forward rank s's chunks to (-1:
// none).  Call after roce_connect and before roce_start.  Every rank must pass the plan derived
// from the same topology: a chunk nobody forwards stops its receiver's kernel at its wait timeout.
int roce_set_relay(roce_ctx_t* c, const int32_t* plan, int n) {
  if (c->started || c->n_rail == 0 || c->ring != NULL || n != 2 * c->world) {
    snprintf(c->err, sizeof(c->err),
             "all-gather relay needs a connected mesh transport that has not started and a plan "
             "of %d entries, got %d",
             2 * c->world, n);
    return -1;
  }
  for (int p = 0; p < c->world; p++) {
    int via = plan[p], to = plan[c->world + p];
    int bad = (p == c->rank && (via != -1 || to != -1)) ||
              (via != -1 &&
               (via < 0 || via >= c->world || via == c->rank || via == p || plan[via] != -1)) ||
              (to != -1 && (to < 0 || to >= c->world || to == c->rank || to == p));
    if (bad) {
      snprintf(c->err, sizeof(c->err), "invalid all-gather relay plan entry for rank %d: %d, %d", p,
               via, to);
      return -1;
    }
  }
  for (int p = 0; p < c->world; p++) {
    c->relay_via[p] = (int8_t)plan[p];
    c->relay_to[p] = (int8_t)plan[c->world + p];
  }
  c->relay = 1;
  return 0;
}

// Mark peers reached across intermediate NIC hardware hairpinning (non-zero in
// `peers[p]`) so pipelined, variable-length, and over-budget one-shot writes to
// those peers are posted after 1-hop neighbors and paced to
// HAIRPIN_MAX_INFLIGHT_SEGS (128 KiB) per egress HCA across all multi-hop
// peers. Call before roce_start on non-ring transports.
int roce_set_hairpin_peers(roce_ctx_t* c, const uint8_t* peers, int n) {
  if (c == NULL) {
    return -1;
  }
  if (c->started || c->ring != NULL) {
    snprintf(c->err, sizeof(c->err),
             "hairpin peer mask requires a non-ring transport before start");
    return -1;
  }
  if (peers == NULL) {
    snprintf(c->err, sizeof(c->err), "hairpin peer mask pointer must be non-null");
    return -1;
  }
  if (n != c->world) {
    snprintf(c->err, sizeof(c->err), "hairpin peer mask requires %d entries, got %d", c->world, n);
    return -1;
  }
  int any = 0;
  for (int p = 0; p < c->world; p++) {
    c->hairpin_peer[p] = (p != c->rank && peers[p] != 0) ? 1u : 0u;
    if (c->hairpin_peer[p]) {
      any = 1;
    }
  }
  c->hairpin_pacing = any;
  return 0;
}

static int drain_cq(roce_ctx_t* c, int h) {
  struct ibv_wc wc[32];
  int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
  if (n < 0) {
    set_err(c, "ibv_poll_cq", errno);
    return -1;
  }
  for (int i = 0; i < n; i++) {
    int relayed = (wc[i].wr_id & RING_COMPLETION) != 0;
    int src = (int)((wc[i].wr_id >> 16) & 255);
    int slot = (int)((wc[i].wr_id >> 8) & 255);
    int rail = (int)(wc[i].wr_id & 255);
    int peer = relayed ? (int)c->ring_target[src][rail][slot] : (int)(wc[i].wr_id & 255);
    int lane = relayed ? 0 : (int)((wc[i].wr_id >> 8) & 255);
    if (wc[i].status != IBV_WC_SUCCESS) {
      snprintf(c->err, sizeof(c->err), "RDMA write to rank %u failed: %s (vendor_err 0x%x, seq %" PRIu64 ")",
               (unsigned)peer, ibv_wc_status_str(wc[i].status), wc[i].vendor_err, c->last_seq);
      return -1;
    }
    c->hca[h].outstanding[peer][lane] -= 1;
    c->hca[h].writes_completed += 1;
    c->writes_completed += 1;
    if (relayed && ring_complete(c, src, rail, slot) != 0) return -1;
  }
  return 0;
}

// Wait until lane `lane` of HCA h has fewer than `limit` signaled ops outstanding to peer p.
static int reserve_limit(roce_ctx_t* c, int h, int p, int lane, uint32_t limit) {
  roce_hca_t* hca = &c->hca[h];
  while (hca->outstanding[p][lane] >= limit) {
    if (drain_all(c) != 0) {
      return -1;
    }
    // A peer that stopped acknowledging keeps the QP retrying for
    // a long time; honour a stop request instead of blocking
    // roce_stop (and so teardown) behind it.
    if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
      snprintf(c->err, sizeof(c->err), "RoCE proxy stopped with %u writes outstanding to rank %d",
               hca->outstanding[p][lane], p);
      return -1;
    }
  }
  return 0;
}

// Wait until lane `lane` of HCA h can take one more stripe to peer p. Direct stripes need two
// requests and relay packets chain three. Capping local origin writes at ROCE_RESERVE_OPS (48),
// strictly below ring_service_slot()'s ROCE_RELAY_OPS (64, at most 192 chained WRs), preserves
// lane-0 headroom for inbound relay forwarding plus up to 256 unreserved per-origin ACKs at
// world=16 with RING_WINDOW=16 and provider SQE overhead.
static int reserve(roce_ctx_t* c, int h, int p, int lane) {
  return reserve_limit(c, h, p, lane, ROCE_RESERVE_OPS);
}

// Each original sender has RING_WINDOW private mailbox slots per rail at every
// relay. It reuses a slot only after the end-to-end ack of the packet that last
// used it returns. Different senders never hold each other's mailbox credit, so
// a cycle of active senders cannot deadlock. Credit waits still progress
// incoming relay work and shared-QP completions; ACK posting relies on the
// queue slack left by reserve. A packet's remaining shortest-path distance
// decreases at every hop. Its header and payload remain live until the
// downstream ack.
static int ring_complete(roce_ctx_t* c, int origin, int rail, int slot) {
  int previous = (int)c->ring_previous[origin][rail][slot];
  int h = c->rail_hca[previous][rail];
  uint64_t serial = c->ring_inflight[origin][rail][slot];
  struct ibv_sge sge = {.addr = (uintptr_t)&serial, .length = 8};
  struct ibv_send_wr wr = {0}, *bad = NULL;
  wr.wr_id = (uint64_t)previous;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr =
      c->ring_addr[previous] + ring_ack_offset(c->world, ring_slot(origin, rail, slot));
  wr.wr.rdma.rkey = c->ring_rkey[rail][previous];
  int rc = ibv_post_send(c->hca[h].qp[previous][0], &wr, &bad);
  if (rc != 0) {
    set_err(c, "ring ack", rc);
    return -1;
  }
  c->hca[h].outstanding[previous][0]++;
  c->ring_seen[origin][rail][slot] = serial;
  c->ring_pending[origin][rail][slot] = 0;
  c->ring_forwarded++;
  return 0;
}

// The caller reserves queue capacity; this function never progresses another
// packet recursively. In particular a forwarding mailbox is marked pending
// before any subsequent progress call can inspect it again. Returns 1 when the
// slot's next packet has not arrived or cannot be posted yet, so the caller
// holds every later serial of that sender and rail.
static int ring_submit(roce_ctx_t* c, int origin, int rail, int slot, int next,
                       const uint8_t* payload, uint32_t lkey, const ring_descriptor_t* descriptor) {
  int h = c->rail_hca[next][rail];
  ring_descriptor_t* d = ring_outgoing(c, origin, rail, slot);
  *d = *descriptor;
  d->previous = (uint64_t)c->rank;
  uint64_t serial = d->serial;
  uint64_t mailbox = c->ring_addr[next] + ring_inbox_offset(ring_slot(origin, rail, slot));
  struct ibv_sge data = {.addr = (uintptr_t)payload, .length = (uint32_t)d->nbytes, .lkey = lkey};
  struct ibv_sge header = {
      .addr = (uintptr_t)d + 8, .length = sizeof(*d) - 8, .lkey = c->ring_mr[h]->lkey};
  struct ibv_sge bell = {.addr = (uintptr_t)&serial, .length = 8};
  struct ibv_send_wr a = {0}, b = {0}, z = {0}, *bad = NULL;
  a.wr_id = b.wr_id = z.wr_id = (uint64_t)next;
  a.sg_list = &data;
  a.num_sge = 1;
  a.opcode = IBV_WR_RDMA_WRITE;
  if (d->nbytes > 0 && d->nbytes <= c->hca[h].max_inline) {
    a.send_flags = IBV_SEND_INLINE;
  }
  a.wr.rdma.remote_addr = mailbox + offsetof(ring_mailbox_t, data);
  a.wr.rdma.rkey = c->ring_rkey[rail][next];
  a.next = &b;
  b.sg_list = &header;
  b.num_sge = 1;
  b.opcode = IBV_WR_RDMA_WRITE;
  if (sizeof(*d) - 8 <= c->hca[h].max_inline) {
    b.send_flags = IBV_SEND_INLINE;
  }
  b.wr.rdma.remote_addr = mailbox + 8;
  b.wr.rdma.rkey = c->ring_rkey[rail][next];
  b.next = &z;
  z.sg_list = &bell;
  z.num_sge = 1;
  z.opcode = IBV_WR_RDMA_WRITE;
  z.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
  z.wr.rdma.remote_addr = mailbox;
  z.wr.rdma.rkey = c->ring_rkey[rail][next];
  // Ring contexts only: a relay chain of up to three work requests, gated by reserve() in
  // ring_post and by ROCE_RELAY_OPS in ring_service_slot. It lies outside the CQ bound of the WFET
  // idle wait, which ring contexts never use (roce_wfe_eligible).
  int rc = ibv_post_send(c->hca[h].qp[next][0], d->nbytes ? &a : &b, &bad);
  if (rc != 0) {
    set_err(c, "ring submit", rc);
    return -1;
  }
  c->hca[h].outstanding[next][0]++;
  c->hca[h].bytes_posted += d->nbytes;
  return 0;
}

static int ring_distance(const roce_ctx_t* c, int a, int b) {
  if (c->ring_open) return a > b ? a - b : b - a;
  int cw = (b - a + c->world) % c->world, ccw = (a - b + c->world) % c->world;
  return cw < ccw ? cw : ccw;
}

static int ring_service_slot(roce_ctx_t* c, int origin, int rail, int slot) {
  int* pending = &c->ring_pending[origin][rail][slot];
  if (*pending == 2) {
    uint64_t inflight = c->ring_inflight[origin][rail][slot];
    if (__atomic_load_n(ring_ack(c, origin, rail, slot), __ATOMIC_ACQUIRE) == inflight &&
        ring_complete(c, origin, rail, slot) != 0)
      return -1;
    return 0;
  }
  ring_mailbox_t* box = ring_inbox(c, origin, rail, slot);
  ring_descriptor_t* d = &box->descriptor;
  uint64_t serial = __atomic_load_n(&d->serial, __ATOMIC_ACQUIRE);
  uint64_t seen = c->ring_seen[origin][rail][slot];
  if (serial == seen) return 1;
  if (*pending) return 0;
  int target = (int)d->target, previous = (int)d->previous;
  if (serial < seen || (serial - 1) % RING_WINDOW != (uint64_t)slot ||
      d->target >= (uint64_t)c->world || d->previous >= (uint64_t)c->world || previous == c->rank ||
      ring_relayed(c, previous) || target == c->rank ||
      ring_distance(c, previous, target) != ring_distance(c, c->rank, target) + 1 ||
      d->nbytes > RING_CHUNK_BYTES || d->offset > c->region_bytes ||
      d->nbytes > c->region_bytes - d->offset ||
      (d->flag_offset != UINT64_MAX &&
       (d->flag_offset > c->region_bytes - 8 || d->flag_value > (uint64_t)INT64_MAX))) {
    snprintf(c->err, sizeof(c->err), "invalid ring mailbox from origin %d rail %d slot %d", origin,
             rail, slot);
    return -1;
  }
  c->ring_target[origin][rail][slot] = (uint8_t)target;
  c->ring_previous[origin][rail][slot] = (uint8_t)previous;
  c->ring_inflight[origin][rail][slot] = serial;
  int next = ring_next(c, target);
  int h = c->rail_hca[next][rail];
  if (c->hca[h].outstanding[next][0] >= ROCE_RELAY_OPS) return 1;
  if (next != target) {
    if (ring_submit(c, origin, rail, slot, next, box->data, c->ring_mr[h]->lkey, d) != 0) return -1;
    *pending = 2;
    return 0;
  }
  struct ibv_sge data = {
      .addr = (uintptr_t)box->data, .length = (uint32_t)d->nbytes, .lkey = c->ring_mr[h]->lkey};
  uint64_t value = d->flag_value;
  struct ibv_sge flag = {.addr = (uintptr_t)&value, .length = 8};
  struct ibv_send_wr write = {0}, mark = {0}, *bad = NULL;
  uint64_t id = RING_COMPLETION | ((uint64_t)origin << 16) | ((uint64_t)slot << 8) | (uint64_t)rail;
  write.wr_id = id;
  write.sg_list = &data;
  write.num_sge = 1;
  write.opcode = IBV_WR_RDMA_WRITE;
  write.send_flags = IBV_SEND_SIGNALED;
  write.wr.rdma.remote_addr = c->peer_addr[target] + d->offset;
  write.wr.rdma.rkey = c->peer_rkey[rail][target];
  struct ibv_send_wr* first = &write;
  if (d->flag_offset != UINT64_MAX) {
    mark.wr_id = id;
    mark.sg_list = &flag;
    mark.num_sge = 1;
    mark.opcode = IBV_WR_RDMA_WRITE;
    mark.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    mark.wr.rdma.remote_addr = c->peer_addr[target] + d->flag_offset;
    mark.wr.rdma.rkey = c->peer_rkey[rail][target];
    if (d->nbytes) {
      write.next = &mark;
      write.send_flags = 0;
    } else
      first = &mark;
  } else if (!d->nbytes) {
    snprintf(c->err, sizeof(c->err), "empty ring write without a flag");
    return -1;
  }
  int rc = ibv_post_send(c->hca[h].qp[target][0], first, &bad);
  if (rc != 0) {
    set_err(c, "ring forward", rc);
    return -1;
  }
  *pending = 1;
  c->hca[h].outstanding[target][0]++;
  c->hca[h].bytes_posted += d->nbytes;
  return 0;
}

// Forwards each sender's packets on a rail in serial order. A stripe's readiness
// flag rides its last chunk, and writes on one queue pair land in posting order,
// so chunks whose serials straddle the window boundary must be forwarded in the
// order the sender posted them. A relay sees only the serials whose route passes
// through it, so the order comes from the serials that have arrived: slots
// holding an unforwarded packet are forwarded in ascending serial order, and
// forwarding stops at the first that has no queue capacity.
static int ring_service(roce_ctx_t* c) {
  if (c->ring == NULL) return 0;
  for (int origin = 0; origin < c->world; origin++) {
    if (origin == c->rank || !c->ring_relays_origin[origin]) continue;
    for (int rail = 0; rail < c->n_rail; rail++) {
      int ready[RING_WINDOW], count = 0;
      uint64_t serials[RING_WINDOW];
      // The slot loads below are not one snapshot: a later packet can land between them. A packet
      // read here as unarrived but whose successor is read as arrived would be forwarded after it,
      // and the successor of a stripe's last chunk carries the receiver's readiness flag. The first
      // pass bounds the forwarded serials by the newest arrival it observed. Packets from one
      // origin on one rail reach this relay through one queue pair in posting order, so every
      // earlier packet had landed before that load and the second pass sees each of them.
      uint64_t bound = 0;
      for (int slot = 0; slot < RING_WINDOW; slot++) {
        if (c->ring_pending[origin][rail][slot]) {
          if (ring_service_slot(c, origin, rail, slot) < 0) return -1;
          continue;
        }
        uint64_t serial = __atomic_load_n(&ring_inbox(c, origin, rail, slot)->descriptor.serial,
                                          __ATOMIC_ACQUIRE);
        if (serial != c->ring_seen[origin][rail][slot] && serial > bound) bound = serial;
      }
      for (int slot = 0; bound != 0 && slot < RING_WINDOW; slot++) {
        if (c->ring_pending[origin][rail][slot]) continue;
        uint64_t serial = __atomic_load_n(&ring_inbox(c, origin, rail, slot)->descriptor.serial,
                                          __ATOMIC_ACQUIRE);
        if (serial == c->ring_seen[origin][rail][slot] || serial > bound) continue;
        int at = count++;
        while (at > 0 && serials[at - 1] > serial) {
          serials[at] = serials[at - 1];
          ready[at] = ready[at - 1];
          at--;
        }
        serials[at] = serial;
        ready[at] = slot;
      }
      for (int k = 0; k < count; k++) {
        int rc = ring_service_slot(c, origin, rail, ready[k]);
        if (rc < 0) return -1;
        if (rc > 0) break;
      }
    }
  }
  return 0;
}

static inline uint32_t rail_stripe_packs(uint32_t packs, int rail, int n_rail) {
  return packs / (uint32_t)n_rail + ((uint32_t)rail < packs % (uint32_t)n_rail);
}

// Post without waiting for delivery. A slot is reused only after its previous
// packet's end-to-end ack, which also releases its outgoing descriptor. The
// payload source is read by the first-hop write alone; its lifetime follows
// the same completion rules as a direct write.
static int ring_post_rail(roce_ctx_t* c, int target, int rail, const uint8_t* send,
                          uint64_t offset, uint32_t bytes, uint64_t flag_offset,
                          uint64_t value) {
  int next = ring_next(c, target);
  uint32_t posted = 0;
  do {
    uint32_t length = bytes - posted;
    if (length > RING_CHUNK_BYTES) length = RING_CHUNK_BYTES;
    int last = posted + length == bytes;
    int h = c->rail_hca[next][rail];
    uint64_t serial = ++c->ring_serial[rail];
    int slot = (int)((serial - 1) % RING_WINDOW);
    uint64_t prior = serial > RING_WINDOW ? serial - RING_WINDOW : 0;
    while (__atomic_load_n(ring_ack(c, c->rank, rail, slot), __ATOMIC_ACQUIRE) != prior) {
      if (drain_all(c) != 0) return -1;
      volatile uint8_t* ctrl = c->region + c->ctrl_off;
      if (!atomic_load_explicit(&c->running, memory_order_relaxed) ||
          __atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE)) {
        snprintf(c->err, sizeof(c->err), "ring stopped waiting for rank %d via rank %d", target,
                 next);
        return -1;
      }
    }
    if (reserve(c, h, next, 0) != 0) return -1;
    ring_descriptor_t d = {
        .serial = serial,
        .target = (uint64_t)target,
        .offset = offset + posted,
        .nbytes = length,
        .flag_offset = last ? flag_offset : UINT64_MAX,
        .flag_value = value};
    if (ring_submit(c, c->rank, rail, slot, next, send + posted,
                    c->hca[h].mr->lkey, &d) != 0)
      return -1;
    posted += length;
  } while (posted < bytes);
  return 0;
}

static int ring_post(roce_ctx_t* c, int target, const uint8_t* send, uint64_t offset,
                     uint32_t packs, uint64_t flag_offset, uint64_t value) {
  uint32_t pack_offset = 0;
  for (int rail = 0; rail < c->n_rail; rail++) {
    uint32_t count = rail_stripe_packs(packs, rail, c->n_rail);
    uint32_t bytes = count * 16;
    uint64_t stripe_offset = (uint64_t)pack_offset * 16;
    if (ring_post_rail(c, target, rail, send + stripe_offset, offset + stripe_offset,
                       bytes, flag_offset + (uint64_t)rail * ROCE_FLAG_STRIDE, value) != 0)
      return -1;
    pack_offset += count;
  }
  return 0;
}

// Post one RDMA write segment (or empty-payload flag write) on rail `k` to
// peer `p` on `lane`. When `with_flag` is non-zero, chains the inline 8-byte
// readiness `seq` write (signaled when `flag_signaled` is non-zero) onto the
// data write; otherwise signals the data write directly.
static int post_rail_wr(roce_ctx_t* c, roce_hca_t* hca, int p, int k, int lane,
                        const uint8_t* local_buf, uint64_t remote_addr, uint32_t bytes,
                        uint64_t flag_off, uint64_t seq, int with_flag, int flag_signaled,
                        const char* op_name) {
  uint64_t seq_copy = seq;
  struct ibv_sge flag_sge = {
      .addr = (uint64_t)(uintptr_t)&seq_copy,
      .length = 8,
      .lkey = 0,
  };
  struct ibv_send_wr flag_wr;
  memset(&flag_wr, 0, sizeof(flag_wr));
  flag_wr.wr_id = (uint64_t)p | ((uint64_t)lane << 8);
  flag_wr.sg_list = &flag_sge;
  flag_wr.num_sge = 1;
  flag_wr.opcode = IBV_WR_RDMA_WRITE;
  flag_wr.send_flags = IBV_SEND_INLINE | (flag_signaled ? IBV_SEND_SIGNALED : 0);
  flag_wr.wr.rdma.remote_addr = c->peer_addr[p] + flag_off + (uint64_t)k * ROCE_FLAG_STRIDE;
  flag_wr.wr.rdma.rkey = c->peer_rkey[k][p];

  struct ibv_send_wr data_wr;
  struct ibv_sge data_sge;
  struct ibv_send_wr* first_wr = &flag_wr;
  if (bytes != 0) {
    data_sge = (struct ibv_sge){
        .addr = (uint64_t)(uintptr_t)local_buf,
        .length = bytes,
        .lkey = hca->mr->lkey,
    };
    memset(&data_wr, 0, sizeof(data_wr));
    data_wr.wr_id = (uint64_t)p | ((uint64_t)lane << 8);
    data_wr.sg_list = &data_sge;
    data_wr.num_sge = 1;
    data_wr.opcode = IBV_WR_RDMA_WRITE;
    if (bytes <= hca->max_inline) {
      data_wr.send_flags = IBV_SEND_INLINE;
    }
    if (with_flag) {
      data_wr.next = &flag_wr;
    } else {
      data_wr.send_flags |= IBV_SEND_SIGNALED;
    }
    data_wr.wr.rdma.remote_addr = remote_addr;
    data_wr.wr.rdma.rkey = c->peer_rkey[k][p];
    first_wr = &data_wr;
  }
  struct ibv_send_wr* bad = NULL;
  int rc = ibv_post_send(hca->qp[p][lane], first_wr, &bad);
  if (rc != 0) {
    set_err(c, op_name, rc);
    return -1;
  }
  if (!with_flag || flag_signaled) {
    hca->outstanding[p][lane] += 1;
  }
  hca->bytes_posted += bytes;
  return 0;
}

// Write `packs` 16-byte packs from local `send` to peer p at region offset
// `remote_off`, striped across every rail, each stripe followed on its QP by a
// 8-byte seq write to `flag_off + rail * ROCE_FLAG_STRIDE`.  An empty payload
// still writes every flag, so receivers wait the same way for every chunk.
static int post_striped(roce_ctx_t* c, int p, const uint8_t* send, uint64_t remote_off,
                        uint32_t packs, uint64_t flag_off, uint64_t seq, int lane) {
  if (ring_relayed(c, p)) return ring_post(c, p, send, remote_off, packs, flag_off, seq);
  uint32_t pack_offset = 0;
  uint64_t remote = c->peer_addr[p];
  for (int k = 0; k < c->n_rail; k++) {
    int h = c->rail_hca[p][k];
    roce_hca_t* hca = &c->hca[h];
    if (reserve(c, h, p, lane) != 0) {
      return -1;
    }
    uint32_t stripe_packs = rail_stripe_packs(packs, k, c->n_rail);
    uint32_t stripe_bytes = stripe_packs * 16;
    uint64_t byte_offset = (uint64_t)pack_offset * 16;
    if (post_rail_wr(c, hca, p, k, lane, send + byte_offset, remote + remote_off + byte_offset,
                     stripe_bytes, flag_off, seq, 1, 1, "ibv_post_send") != 0) {
      return -1;
    }
    pack_offset += stripe_packs;
  }
  return 0;
}

// Total in-flight signaled WRs on egress HCA `h` across all multi-hop
// hardware-hairpin peers and lanes. Scoping the cap per egress HCA prevents
// multiple multi-hop peers sharing an arc (e.g. world >= 6 rings or chains)
// from collectively oversubscribing an intermediate NIC's 512 KiB hairpin RQ.
static uint32_t hairpin_hca_outstanding(const roce_ctx_t* c, int h) {
  uint32_t total = 0;
  for (int q = 0; q < c->world; q++) {
    if (!c->hairpin_peer[q]) {
      continue;
    }
    for (int l = 0; l < c->n_lane; l++) {
      total += c->hca[h].outstanding[q][l];
    }
  }
  return total;
}

// True when a one-shot write of `nbytes` to every peer could exceed the
// per-egress-HCA multi-hop hairpin budget (128 KiB) on any egress HCA,
// accounting for all multi-hop hairpin peers sharing that HCA plus any
// in-flight hairpin writes already queued on it.
static int hairpin_oneshot_needs_pacing(const roce_ctx_t* c, uint32_t nbytes) {
  if (!c->hairpin_pacing || c->n_rail <= 0) {
    return 0;
  }
  uint64_t total_packs = nbytes / 16u;
  uint64_t per_rail_bytes = ((total_packs + (uint64_t)c->n_rail - 1u) / (uint64_t)c->n_rail) * 16u;
  uint64_t hca_budget = (uint64_t)HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS;
  uint64_t hca_bytes[ROCE_MAX_HCAS];
  memset(hca_bytes, 0, sizeof(hca_bytes));
  for (int p = 0; p < c->world; p++) {
    if (!c->hairpin_peer[p]) {
      continue;
    }
    for (int k = 0; k < c->n_rail; k++) {
      int h = c->rail_hca[p][k];
      uint64_t existing = (uint64_t)hairpin_hca_outstanding(c, h) * HAIRPIN_SEG_BYTES;
      hca_bytes[h] += per_rail_bytes;
      if (existing + hca_bytes[h] > hca_budget) {
        return 1;
      }
    }
  }
  return 0;
}

// Write `packs` 16-byte packs to a multi-hop hardware-hairpin peer `p`,
// sub-segmenting each rail's stripe into <= HAIRPIN_SEG_BYTES signaled writes
// capped at HAIRPIN_MAX_INFLIGHT_SEGS (128 KiB) in flight per egress HCA
// across all multi-hop peers and lanes. Rails interleave segment-by-segment so
// multi-rail arcs progress concurrently; each rail's 8-byte readiness seq flag
// chains inline onto its final segment on the same reliable QP.
static int post_striped_paced(roce_ctx_t* c, int p, const uint8_t* send, uint64_t remote_off,
                              uint32_t packs, uint64_t flag_off, uint64_t seq, int lane) {
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  uint64_t remote = c->peer_addr[p];
  uint32_t stripe_bytes[ROCE_MAX_RAILS];
  uint64_t byte_offset[ROCE_MAX_RAILS];
  uint32_t posted[ROCE_MAX_RAILS];
  int done[ROCE_MAX_RAILS];
  uint32_t pack_offset = 0;
  int remaining = c->n_rail;
  for (int k = 0; k < c->n_rail; k++) {
    uint32_t stripe_packs = rail_stripe_packs(packs, k, c->n_rail);
    stripe_bytes[k] = stripe_packs * 16;
    byte_offset[k] = (uint64_t)pack_offset * 16;
    posted[k] = 0;
    done[k] = 0;
    pack_offset += stripe_packs;
  }
  while (remaining > 0) {
    int progressed = 0;
    for (int k = 0; k < c->n_rail; k++) {
      if (done[k]) {
        continue;
      }
      int h = c->rail_hca[p][k];
      roce_hca_t* hca = &c->hca[h];
      if (hca->outstanding[p][lane] >= ROCE_RESERVE_OPS ||
          hairpin_hca_outstanding(c, h) >= HAIRPIN_MAX_INFLIGHT_SEGS) {
        continue;
      }
      uint32_t rem = stripe_bytes[k] - posted[k];
      uint32_t seg = rem > HAIRPIN_SEG_BYTES ? HAIRPIN_SEG_BYTES : rem;
      int last = (posted[k] + seg == stripe_bytes[k]);
      uint64_t seg_off = byte_offset[k] + posted[k];
      if (post_rail_wr(c, hca, p, k, lane, send + seg_off, remote + remote_off + seg_off, seg,
                       flag_off, seq, last, 1, "ibv_post_send(paced)") != 0) {
        return -1;
      }
      posted[k] += seg;
      if (last) {
        done[k] = 1;
        remaining -= 1;
      }
      progressed = 1;
    }
    if (!progressed) {
      if (drain_all(c) != 0) {
        return -1;
      }
      if (__atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE) != 0) {
        snprintf(c->err, sizeof(c->err), "RoCE paced write to rank %d abandoned: kernel timed out",
                 p);
        return -1;
      }
      if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
        snprintf(c->err, sizeof(c->err), "RoCE proxy stopped during paced write to rank %d", p);
        return -1;
      }
    }
  }
  return 0;
}

static int drain_cqs(roce_ctx_t* c) {
  for (int h = 0; h < c->n_hca; h++) {
    if (drain_cq(c, h) != 0) {
      return -1;
    }
  }
  return 0;
}

static int drain_all(roce_ctx_t* c) {
  if (drain_cqs(c) != 0) {
    return -1;
  }
  return ring_service(c);
}

// Post one-shot op seq to every peer: the whole payload, one stripe plus its flag
// write per rail, each on the HCA routed to that peer for the rail. Post relayed
// multi-hop peers first so the critical-path hop starts earliest on a ring.
static int post_op(roce_ctx_t* c, uint64_t seq, uint32_t nbytes) {
  if (nbytes == 0 || nbytes % 16 != 0 || nbytes > c->slot_bytes) {
    snprintf(c->err, sizeof(c->err),
             "RoCE payload size must be a positive multiple of 16 bytes within the slot, got %u",
             nbytes);
    return -1;
  }
  uint32_t slot = seq & 1u;
  const uint8_t* send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
  uint64_t remote_off = c->recv_off + ((uint64_t)c->rank * ROCE_SLOTS + slot) * c->slot_bytes;
  uint64_t flag_off = c->flag_off + ((uint64_t)c->rank * ROCE_SLOTS + slot) * (uint64_t)c->n_rail *
                                        ROCE_FLAG_STRIDE;
  int pace_hairpin = (c->ring == NULL) && hairpin_oneshot_needs_pacing(c, nbytes);
  int passes = (c->ring != NULL || pace_hairpin) ? 2 : 1;
  for (int pass = 0; pass < passes; pass++) {
    int want_relayed = (c->ring != NULL && pass == 0);
    int want_paced = (pace_hairpin && pass == 1);
    // Rotate destination order by rank so each step forms a 1:1 permutation across peers instead
    // of synchronizing (world - 1):1 incast onto rank 0, 1, ...
    for (int step = 1; step < c->world; step++) {
      int p = (c->rank + step) % c->world;
      if (c->ring != NULL && (ring_relayed(c, p) != 0) != want_relayed) {
        continue;
      }
      if (pace_hairpin && (c->hairpin_peer[p] != 0) != want_paced) {
        continue;
      }
      int rc = want_paced
                   ? post_striped_paced(c, p, send, remote_off, nbytes / 16, flag_off, seq, 0)
                   : post_striped(c, p, send, remote_off, nbytes / 16, flag_off, seq, 0);
      if (rc != 0) {
        return -1;
      }
    }
  }
  c->ops_posted += 1;
  return drain_all(c);
}

// Write `packs` 16-byte packs directly to 1-hop neighbor `p` on lane 0, striped
// across all rails, signaling 1 in RING2_SIGNAL_STRIDE ops per (HCA, peer) QP.
static int post_direct_striped_batched(roce_ctx_t* c, int p, const uint8_t* send,
                                       uint64_t remote_off, uint32_t packs, uint64_t flag_off,
                                       uint64_t seq) {
  uint32_t pack_offset = 0;
  uint64_t remote = c->peer_addr[p];
  for (int k = 0; k < c->n_rail; k++) {
    int h = c->rail_hca[p][k];
    roce_hca_t* hca = &c->hca[h];
    if (reserve_limit(c, h, p, 0, RING2_MAX_OUTSTANDING) != 0) {
      return -1;
    }
    uint32_t stripe_packs = rail_stripe_packs(packs, k, c->n_rail);
    uint32_t stripe_bytes = stripe_packs * 16;
    uint64_t byte_offset = (uint64_t)pack_offset * 16;
    int signaled = (hca->ring2_unsignaled[p] == 0);
    if (post_rail_wr(c, hca, p, k, 0, send + byte_offset, remote + remote_off + byte_offset,
                     stripe_bytes, flag_off, seq, 1, signaled, "ibv_post_send(ring2)") != 0) {
      return -1;
    }
    hca->ring2_unsignaled[p] =
        (uint8_t)((hca->ring2_unsignaled[p] + 1u) & (RING2_SIGNAL_STRIDE - 1u));
    pack_offset += stripe_packs;
  }
  return 0;
}

// Post one step (step=0 for KIND_RING2_STEP1, step=1 for KIND_RING2_STEP2) of a
// 4-rank closed-ring two-step split-buffer all-reduce. Both halves go directly
// to 1-hop neighbors with no mailbox relay.
static int post_ring2_step(roce_ctx_t* c, uint64_t seq, uint32_t nbytes, int step) {
  if (c->world != 4 || c->ring == NULL || c->ring_open) {
    snprintf(c->err, sizeof(c->err),
             "RoCE two-step ring op requires a 4-rank closed ring (world=%d, ring=%d, open=%d)",
             c->world, c->ring != NULL, c->ring_open);
    return -1;
  }
  if (nbytes == 0 || (nbytes % 32) != 0 || nbytes > c->slot_bytes) {
    snprintf(c->err, sizeof(c->err),
             "RoCE two-step ring payload size must be a positive multiple of 32 bytes within the "
             "slot, got %u",
             nbytes);
    return -1;
  }
  uint32_t slot = seq & 1u;
  int even = (c->rank & 1) == 0;
  int cw = (c->rank + 1) & 3;
  int ccw = (c->rank + 3) & 3;
  int p_lo = (even ^ step) ? cw : ccw;
  int p_hi = (even ^ step) ? ccw : cw;
  uint32_t half_bytes = nbytes / 2;
  uint32_t half_packs = nbytes / 32;
  const uint8_t* send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
  uint64_t remote_off = c->recv_off + ((uint64_t)c->rank * ROCE_SLOTS + slot) * c->slot_bytes;
  uint64_t flag_off = c->flag_off + ((uint64_t)c->rank * ROCE_SLOTS + slot) * (uint64_t)c->n_rail *
                                        ROCE_FLAG_STRIDE;
  if (post_direct_striped_batched(c, p_lo, send, remote_off, half_packs, flag_off, seq) != 0) {
    return -1;
  }
  if (post_direct_striped_batched(c, p_hi, send + half_bytes, remote_off + half_bytes, half_packs,
                                  flag_off, seq) != 0) {
    return -1;
  }
  c->ops_posted += 1;
  return 0;
}

// First pack of shard j of a total-pack message (the kernel uses the same split).
static inline uint32_t shard_start(const roce_ctx_t* c, uint32_t total, int j) {
  return (uint32_t)(((uint64_t)j * total) / (uint64_t)c->world);
}

// Post chunk `chunk` of two-shot phase `phase` (0 reduce-scatter: peer p's shard
// of our staged input; 1 all-gather: our reduced shard) to every peer.
static int post_pipe_chunk(roce_ctx_t* c, uint64_t seq, int phase, uint32_t chunk, uint32_t total,
                           uint32_t chunk_packs) {
  const uint8_t* send = c->region + c->pipe_send_off;
  int passes = c->hairpin_pacing ? 2 : 1;
  for (int pass = 0; pass < passes; pass++) {
    int want_paced = (c->hairpin_pacing && pass == 1);
    for (int step = 1; step < c->world; step++) {
      int p = (c->rank + step) % c->world;
      if (phase == 1 && c->relay && c->relay_via[p] >= 0) {
        continue;
      }
      if (c->hairpin_pacing && (c->hairpin_peer[p] != 0) != want_paced) {
        continue;
      }
      int shard = phase == 0 ? p : c->rank;
      uint32_t first = shard_start(c, total, shard);
      uint32_t end = shard_start(c, total, shard + 1);
      uint64_t lo = (uint64_t)first + (uint64_t)chunk * chunk_packs;
      uint64_t hi = lo + chunk_packs;
      if (lo > end) {
        lo = end;
      }
      if (hi > end) {
        hi = end;
      }
      uint64_t remote_off = c->pipe_recv_off +
                            ((uint64_t)c->rank * 2 + (uint64_t)phase) * c->shard_cap +
                            (lo - first) * 16;
      uint64_t flag_off =
          c->pipe_flag_off + ((((uint64_t)phase * c->world + c->rank) * ROCE_MAX_CHUNKS + chunk) *
                              (uint64_t)c->n_rail) *
                                 ROCE_FLAG_STRIDE;
      int rc = want_paced
                   ? post_striped_paced(c, p, send + lo * 16, remote_off, (uint32_t)(hi - lo),
                                        flag_off, seq, (int)(chunk % (uint32_t)c->n_lane))
                   : post_striped(c, p, send + lo * 16, remote_off, (uint32_t)(hi - lo), flag_off,
                                  seq, (int)(chunk % (uint32_t)c->n_lane));
      if (rc != 0) {
        return -1;
      }
    }
  }
  return 0;
}

// True once every rail's flag of all-gather chunk `chunk` from rank s holds seq.  Each flag follows
// its stripe on one queue pair, so the chunk's bytes are in our pipe_recv row for s.
static int pipe_chunk_arrived(const roce_ctx_t* c, uint64_t seq, int s, uint32_t chunk) {
  uint64_t base = c->pipe_flag_off +
                  ((((uint64_t)c->world + s) * ROCE_MAX_CHUNKS + chunk) * (uint64_t)c->n_rail) *
                      ROCE_FLAG_STRIDE;
  for (int k = 0; k < c->n_rail; k++) {
    const uint64_t* flag = (const uint64_t*)(c->region + base + (uint64_t)k * ROCE_FLAG_STRIDE);
    if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != seq) {
      return 0;
    }
  }
  return 1;
}

// Forward all-gather chunk `chunk` of rank s, which arrived in our pipe_recv row for s, to the same
// row and flags at rank relay_to[s].
static int forward_pipe_chunk(roce_ctx_t* c, uint64_t seq, int s, uint32_t chunk, uint32_t total,
                              uint32_t chunk_packs) {
  uint32_t first = shard_start(c, total, s);
  uint32_t end = shard_start(c, total, s + 1);
  uint64_t lo = (uint64_t)first + (uint64_t)chunk * chunk_packs;
  uint64_t hi = lo + chunk_packs;
  if (lo > end) {
    lo = end;
  }
  if (hi > end) {
    hi = end;
  }
  uint64_t row = c->pipe_recv_off + ((uint64_t)s * 2 + 1) * c->shard_cap + (lo - first) * 16;
  uint64_t flag_off = c->pipe_flag_off +
                      ((((uint64_t)c->world + s) * ROCE_MAX_CHUNKS + chunk) * (uint64_t)c->n_rail) *
                          ROCE_FLAG_STRIDE;
  if (post_striped(c, c->relay_to[s], c->region + row, row, (uint32_t)(hi - lo), flag_off, seq,
                   (int)(chunk % (uint32_t)c->n_lane)) != 0) {
    return -1;
  }
  c->relay_forwarded += 1;
  return 0;
}

static uint32_t kind_phases(uint32_t kind) {
  switch (kind) {
    case KIND_TWOSHOT:
    case KIND_RING_RSAG:
      return PIPE_PHASE_RS | PIPE_PHASE_AG;
    case KIND_REDUCE_SCATTER:
    case KIND_RING_RS:
      return PIPE_PHASE_RS;
    case KIND_GATHER_SHARDS:
    case KIND_RING_AG:
      return PIPE_PHASE_AG;
    default:
      return 0;
  }
}

static int kind_1hop(uint32_t kind) { return kind >= KIND_RING_RS && kind <= KIND_RING_RSAG; }

// The phases of an op of `kind` following an op of `prev` that must wait for peers' credits (see
// the header): phase 0 after a reduce-scatter, phase 1 of a shard gather after an op that gathers,
// and the first phase of any cross-family transition between pipe and ring_bidir (which partition
// pipe_recv with different phase layouts).
static uint32_t credit_phases(uint32_t prev, uint32_t kind) {
  uint32_t prev_p = kind_phases(prev);
  uint32_t cur_p = kind_phases(kind);
  if (prev_p == 0 || cur_p == 0) {
    return 0;
  }
  if (kind_1hop(prev) != kind_1hop(kind)) {
    return (cur_p & PIPE_PHASE_RS) != 0 ? CREDIT_RS : CREDIT_AG;
  }
  uint32_t need = 0;
  if (prev_p == PIPE_PHASE_RS && (cur_p & PIPE_PHASE_RS) != 0) {
    need |= CREDIT_RS;
  }
  if ((prev_p & PIPE_PHASE_AG) != 0 && cur_p == PIPE_PHASE_AG) {
    need |= CREDIT_AG;
  }
  return need;
}

// Tell every peer that we began op seq, so our kernel finished the previous op: one inline 8-byte
// write of seq into the peer's ctrl credit[our rank], on rail 0 and lane 0, or an empty rail-0
// mailbox write through the ring for a rank that is not a neighbor.
static int post_credits(roce_ctx_t* c, uint64_t seq) {
  uint64_t value = seq;
  uint64_t credit_off = c->ctrl_off + CTRL_CREDIT + 8ull * c->rank;
  for (int step = 1; step < c->world; step++) {
    int p = (c->rank + step) % c->world;
    if (ring_relayed(c, p)) {
      if (ring_post_rail(c, p, 0, c->region, 0, 0, credit_off, seq) != 0) {
        return -1;
      }
      continue;
    }
    int h = c->rail_hca[p][0];
    if (reserve(c, h, p, 0) != 0) {
      return -1;
    }
    struct ibv_sge sge = {.addr = (uint64_t)(uintptr_t)&value, .length = 8, .lkey = 0};
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = (uint64_t)p;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = c->peer_addr[p] + credit_off;
    wr.wr.rdma.rkey = c->peer_rkey[0][p];
    int rc = ibv_post_send(c->hca[h].qp[p][0], &wr, &bad);
    if (rc != 0) {
      set_err(c, "ibv_post_send(credit)", rc);
      return -1;
    }
    c->hca[h].outstanding[p][0] += 1;
  }
  return 0;
}

// True once every peer's credit reached seq.
static int credits_arrived(const roce_ctx_t* c, uint64_t seq) {
  const uint64_t* credit = (const uint64_t*)(c->region + c->ctrl_off + CTRL_CREDIT);
  for (int p = 0; p < c->world; p++) {
    uint64_t got = __atomic_load_n(&credit[p], __ATOMIC_ACQUIRE);
    if (p != c->rank && (int64_t)(got - seq) < 0) {
      return 0;
    }
  }
  return 1;
}

// Release pipe_send: wait until every posted write completed, so the NIC no longer reads the
// buffer the next op will overwrite, then publish CTRL_PIPE_DONE.
static int pipe_op_release(roce_ctx_t* c, uint64_t seq, const char* what) {
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  c->ops_posted += 1;
  for (;;) {
    if (drain_all(c) != 0) {
      return -1;
    }
    uint32_t pending = 0;
    for (int h = 0; h < c->n_hca; h++) {
      for (int p = 0; p < c->world; p++) {
        for (int l = 0; l < c->n_lane; l++) {
          pending += c->hca[h].outstanding[p][l];
        }
      }
    }
    if (pending == 0) {
      break;
    }
    uint64_t err_seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE);
    if (err_seq != 0) {
      snprintf(c->err, sizeof(c->err), "%s op %" PRIu64 " abandoned: kernel timed out at seq %" PRIu64, what, seq,
               err_seq);
      return -1;
    }
    if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
      snprintf(c->err, sizeof(c->err), "RoCE proxy stopped releasing %s op %" PRIu64, what, seq);
      return -1;
    }
  }
  __atomic_store_n(ctrl_u64(ctrl, CTRL_PIPE_DONE), seq, __ATOMIC_RELEASE);
  return 0;
}

// Run pipelined op seq over the phases in `phases`: post each reduce-scatter
// chunk once the kernel staged it and each all-gather chunk once the kernel
// reduced (or, for a shard gather, staged) it.  With the relay, also forward each relayed source's
// all-gather chunk as it arrives.
static int run_pipe_op(roce_ctx_t* c, uint64_t seq, uint32_t nbytes, uint32_t chunk_packs,
                       uint32_t chunks, uint32_t phases, uint32_t credit) {
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  uint32_t total = nbytes / 16;
  uint32_t widest = (total + (uint32_t)c->world - 1) / (uint32_t)c->world;
  if (nbytes == 0 || nbytes % 16 != 0 || nbytes > c->pipe_bytes || chunks == 0 ||
      chunks > ROCE_MAX_CHUNKS || chunk_packs == 0 || (uint64_t)chunks * chunk_packs < widest) {
    snprintf(c->err, sizeof(c->err),
             "invalid pipelined op %" PRIu64 ": %u bytes in %u chunks of %u packs (capacity %zu)", seq,
             nbytes, chunks, chunk_packs, c->pipe_bytes);
    return -1;
  }
  uint32_t rs = (phases & PIPE_PHASE_RS) ? 0 : chunks;
  uint32_t ag = (phases & PIPE_PHASE_AG) ? 0 : chunks;
  uint32_t forwarded[ROCE_MAX_PEERS];
  int forwarding = 0;  // relayed sources with chunks still to forward
  for (int s = 0; s < c->world; s++) {
    forwarded[s] = chunks;
    if (c->relay && (phases & PIPE_PHASE_AG) && c->relay_to[s] >= 0) {
      forwarded[s] = 0;
      forwarding++;
    }
  }
  uint64_t idle = 0;
  while (rs < chunks || ag < chunks || forwarding > 0) {
    int posted = 0;
    if (credit != 0 && credits_arrived(c, seq)) {
      credit = 0;  // every peer began this op: no phase can overrun a peer's previous op
    }
    if (rs < chunks && !(credit & CREDIT_RS) &&
        __atomic_load_n((ctrl_u64(ctrl, CTRL_READY_RS) + rs), __ATOMIC_ACQUIRE) == seq) {
      if (post_pipe_chunk(c, seq, 0, rs, total, chunk_packs) != 0) {
        return -1;
      }
      rs++;
      posted = 1;
    }
    if (ag < chunks && !(credit & CREDIT_AG) &&
        __atomic_load_n((ctrl_u64(ctrl, CTRL_READY_AG) + ag), __ATOMIC_ACQUIRE) == seq) {
      if (post_pipe_chunk(c, seq, 1, ag, total, chunk_packs) != 0) {
        return -1;
      }
      ag++;
      posted = 1;
    }
    for (int s = 0; forwarding > 0 && !(credit & CREDIT_AG) && s < c->world; s++) {
      if (forwarded[s] < chunks && pipe_chunk_arrived(c, seq, s, forwarded[s])) {
        if (forward_pipe_chunk(c, seq, s, forwarded[s], total, chunk_packs) != 0) {
          return -1;
        }
        if (++forwarded[s] == chunks) {
          forwarding--;
        }
        posted = 1;
      }
    }
    if (posted) {
      if (c->ring != NULL && drain_all(c) != 0) {
        return -1;
      }
      idle = 0;
      continue;
    }
    if (++idle % 64 == 0) {
      if (drain_all(c) != 0) {
        return -1;
      }
      // A kernel whose peer wait timed out publishes no further chunks.
      uint64_t err_seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE);
      if (err_seq != 0) {
        snprintf(c->err, sizeof(c->err), "two-shot op %" PRIu64 " abandoned: kernel timed out at seq %" PRIu64,
                 seq, err_seq);
        return -1;
      }
      if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
        snprintf(c->err, sizeof(c->err), "RoCE proxy stopped inside two-shot op %" PRIu64, seq);
        return -1;
      }
    }
  }
  return pipe_op_release(c, seq, "two-shot");
}

static inline void ring_dir_shard_bounds(const roce_ctx_t* c, int dir, int shard, uint32_t total,
                                         uint32_t* first_out, uint32_t* end_out) {
  uint32_t half_p = total / 2u;
  uint32_t base = dir == 0 ? 0u : half_p;
  uint32_t len = dir == 0 ? half_p : (total - half_p);
  *first_out = base + (uint32_t)(((uint64_t)shard * len) / (uint64_t)c->world);
  *end_out = base + (uint32_t)(((uint64_t)(shard + 1) * len) / (uint64_t)c->world);
}

// Post one 1-hop chunk along `dir` (0 = CW, 1 = CCW) for `shard`.  When `src_slot < 0`,
// read from pipe_send at the shard's global offset; otherwise forward zero-copy from
// pipe_recv[src_slot].  Clamping lo/hi to end preserves empty-chunk flag writes so
// receivers wait uniformly for every chunk.
static int post_ring_bidir_chunk(roce_ctx_t* c, uint64_t seq, int dir, int shard, uint32_t total,
                                 uint32_t c_idx, uint32_t chunk_packs, int src_slot, int dst_slot,
                                 int flag_row, uint32_t flag_idx) {
  uint32_t first, end;
  ring_dir_shard_bounds(c, dir, shard, total, &first, &end);
  uint64_t lo = (uint64_t)first + (uint64_t)c_idx * chunk_packs;
  uint64_t hi = lo + chunk_packs;
  if (lo > end) {
    lo = end;
  }
  if (hi > end) {
    hi = end;
  }
  uint64_t half_cap = c->shard_cap / 2u;
  uint64_t off_bytes = (lo - first) * 16u;
  const uint8_t* src =
      src_slot < 0 ? (c->region + c->pipe_send_off + lo * 16u)
                   : (c->region + c->pipe_recv_off + (uint64_t)src_slot * half_cap + off_bytes);
  uint64_t remote_off = c->pipe_recv_off + (uint64_t)dst_slot * half_cap + off_bytes;
  uint64_t flag_off =
      c->pipe_flag_off +
      (((uint64_t)flag_row * ROCE_MAX_CHUNKS + (uint64_t)flag_idx) * (uint64_t)c->n_rail) *
          ROCE_FLAG_STRIDE;
  int peer = dir == 0 ? (c->rank + 1) % c->world : (c->rank + c->world - 1) % c->world;
  return post_striped(c, peer, src, remote_off, (uint32_t)(hi - lo), flag_off, seq,
                      (int)(flag_idx % (uint32_t)c->n_lane));
}

// Concurrent multi-rail, bidirectional 1-hop closed-ring collective supporting:
//   PIPE_PHASE_RS                  (KIND_RING_RS   = 7): standalone 1-hop Reduce-Scatter
//   PIPE_PHASE_AG                  (KIND_RING_AG   = 8): standalone 1-hop All-Gather
//   PIPE_PHASE_RS | PIPE_PHASE_AG  (KIND_RING_RSAG = 9): fused Reduce-Scatter + All-Gather
// Every RDMA write crosses strictly 1 hop to CW/CCW direct neighbors, striped across all
// n_rail links and rotated across n_lane QPs per rail (zero 2-hop CPU mailbox relay).
static int run_ring_bidir_op(roce_ctx_t* c, uint64_t seq, uint32_t nbytes, uint32_t chunk_packs,
                             uint32_t chunks, uint32_t phases, uint32_t credit) {
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  int W = c->world;
  int R = c->rank;
  int do_rs = (phases & PIPE_PHASE_RS) != 0;
  int do_ag = (phases & PIPE_PHASE_AG) != 0;
  if (c->ring == NULL || c->ring_open || W < 3 || nbytes == 0 || nbytes % 16 != 0 ||
      nbytes > c->pipe_bytes || (uint64_t)(W - 1) * chunks > ROCE_MAX_CHUNKS) {
    snprintf(c->err, sizeof(c->err),
             "invalid ring_bidir op %" PRIu64 ": world=%d nbytes=%u chunks=%u chunk_packs=%u phases=%u", seq,
             W, nbytes, chunks, chunk_packs, phases);
    return -1;
  }
  uint32_t total = nbytes / 16u;
  uint32_t half_max = (total + 1u) / 2u;
  uint32_t widest = (half_max + (uint32_t)W - 1u) / (uint32_t)W;
  uint64_t half_cap = c->shard_cap / 2u;
  if ((uint64_t)chunks * chunk_packs < widest) {
    snprintf(c->err, sizeof(c->err), "ring_bidir op %" PRIu64 " chunk coverage %u*%u < widest %u", seq,
             chunks, chunk_packs, widest);
    return -1;
  }
  if ((uint64_t)widest * 16u > half_cap) {
    snprintf(c->err, sizeof(c->err), "ring_bidir op %" PRIu64 " half-shard %llu exceeds half_cap %llu", seq,
             (unsigned long long)((uint64_t)widest * 16u), (unsigned long long)half_cap);
    return -1;
  }

  uint32_t rs_sent[ROCE_MAX_PEERS];
  uint32_t ag_fwd[2][ROCE_MAX_PEERS];
  for (int s = 0; s < W - 1; s++) {
    rs_sent[s] = do_rs ? 0u : chunks;
    ag_fwd[0][s] = (do_ag && s >= 1) ? 0u : chunks;
    ag_fwd[1][s] = (do_ag && s >= 1) ? 0u : chunks;
  }
  uint32_t ag0_sent = do_ag ? 0u : chunks;
  uint64_t idle = 0;
  uint32_t post_batch = 0;

  for (;;) {
    int done = (ag0_sent == chunks);
    for (int s = 0; s < W - 1; s++) {
      if (rs_sent[s] < chunks) done = 0;
      if (s >= 1 && (ag_fwd[0][s] < chunks || ag_fwd[1][s] < chunks)) done = 0;
    }
    if (done) break;

    if (credit != 0 && credits_arrived(c, seq)) {
      credit = 0;
    }

    int posted = 0;

    // 1. Prioritize zero-copy 1-hop AG forwarding so incoming shards keep the ring pipeline full.
    if (do_ag && !(credit & CREDIT_AG)) {
      for (int s = 1; s < W - 1; s++) {
        for (int dir = 0; dir < 2; dir++) {
          uint32_t c_idx = ag_fwd[dir][s];
          if (c_idx < chunks) {
            uint32_t prev_flag_idx = (uint32_t)(s - 1) * chunks + c_idx;
            if (pipe_chunk_arrived(c, seq, dir, prev_flag_idx)) {
              int sh = dir == 0 ? ((R - s + 2 * W) % W) : ((R + s) % W);
              int src_slot = 2 * (W - 1) + dir * (W - 1) + (s - 1);
              uint32_t dst_flag_idx = (uint32_t)s * chunks + c_idx;
              if (post_ring_bidir_chunk(c, seq, dir, sh, total, c_idx, chunk_packs, src_slot,
                                        src_slot + 1, W + dir, dst_flag_idx) != 0) {
                return -1;
              }
              ag_fwd[dir][s]++;
              posted = 1;
            }
          }
        }
      }
    }

    // 2. RS step s: once the kernel marks RS step s chunk c_idx ready, send CW and CCW 1-hop.
    if (do_rs && !(credit & CREDIT_RS)) {
      for (int s = 0; s < W - 1; s++) {
        uint32_t c_idx = rs_sent[s];
        if (c_idx < chunks) {
          uint32_t r_word = (uint32_t)s * chunks + c_idx;
          if (__atomic_load_n((ctrl_u64(ctrl, CTRL_READY_RS) + r_word), __ATOMIC_ACQUIRE) == seq) {
            int sh_dir[2] = {(R - 1 - s + 2 * W) % W, (R + 1 + s) % W};
            for (int dir = 0; dir < 2; dir++) {
              if (post_ring_bidir_chunk(c, seq, dir, sh_dir[dir], total, c_idx, chunk_packs, -1,
                                        dir * (W - 1) + s, dir, r_word) != 0) {
                return -1;
              }
            }
            rs_sent[s]++;
            posted = 1;
          }
        }
      }
    }

    // 3. AG step 0: send own shard R directly 1-hop CW and CCW across all rails.
    if (do_ag && !(credit & CREDIT_AG) && ag0_sent < chunks &&
        __atomic_load_n((ctrl_u64(ctrl, CTRL_READY_AG) + ag0_sent), __ATOMIC_ACQUIRE) == seq) {
      uint32_t c_idx = ag0_sent;
      for (int dir = 0; dir < 2; dir++) {
        if (post_ring_bidir_chunk(c, seq, dir, R, total, c_idx, chunk_packs, -1,
                                  2 * (W - 1) + dir * (W - 1), W + dir, c_idx) != 0) {
          return -1;
        }
      }
      ag0_sent++;
      posted = 1;
    }

    if (posted) {
      if ((++post_batch & 3u) == 0u) {
        if (drain_cqs(c) != 0) {
          return -1;
        }
      }
      idle = 0;
      continue;
    }
    if (++idle % 64 == 0) {
      if (drain_all(c) != 0) return -1;
      uint64_t err_seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE);
      if (err_seq != 0) {
        snprintf(c->err, sizeof(c->err), "ring_bidir op %" PRIu64 " abandoned: kernel timed out at seq %" PRIu64,
                 seq, err_seq);
        return -1;
      }
      if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
        snprintf(c->err, sizeof(c->err), "RoCE proxy stopped inside ring_bidir op %" PRIu64, seq);
        return -1;
      }
    }
  }
  return pipe_op_release(c, seq, "ring_bidir");
}

// Run variable-length all-gather op seq: post each chunk of our contribution, from our row of
// the op's slot to the same row of every peer, once the kernel staged it.
static int run_varlen_op(roce_ctx_t* c, uint64_t seq, uint32_t nbytes, uint32_t chunk_packs,
                         uint32_t chunks) {
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  uint32_t total = nbytes / 16;
  uint32_t expected = chunk_packs == 0 ? 0 : (total + chunk_packs - 1) / chunk_packs;
  if (expected == 0) {
    expected = 1;  // an empty contribution still sends one chunk of flags
  }
  if (c->varlen_bytes == 0 || nbytes % 16 != 0 || nbytes > c->varlen_bytes || chunk_packs == 0 ||
      chunks != expected || chunks > ROCE_VARLEN_MAX_CHUNKS) {
    snprintf(c->err, sizeof(c->err),
             "invalid variable-length op %" PRIu64 ": %u bytes in %u chunks of %u packs (capacity %zu)", seq,
             nbytes, chunks, chunk_packs, c->varlen_bytes);
    return -1;
  }
  uint32_t slot = seq & 1u;
  uint64_t row_off =
      c->varlen_recv_off + ((uint64_t)slot * c->world + (uint64_t)c->rank) * c->varlen_bytes;
  uint32_t posted = 0;
  uint64_t idle = 0;
  while (posted < chunks) {
    // A ready word of a later op releases this one's chunk too (see the header).
    uint64_t ready = __atomic_load_n((ctrl_u64(ctrl, CTRL_READY_VL) + posted), __ATOMIC_ACQUIRE);
    if ((int64_t)(ready - seq) >= 0) {
      uint64_t lo = (uint64_t)posted * chunk_packs;
      uint64_t hi = lo + chunk_packs;
      if (lo > total) {
        lo = total;
      }
      if (hi > total) {
        hi = total;
      }
      int passes = c->hairpin_pacing ? 2 : 1;
      for (int pass = 0; pass < passes; pass++) {
        int want_paced = (c->hairpin_pacing && pass == 1);
        for (int step = 1; step < c->world; step++) {
          int p = (c->rank + step) % c->world;
          if (c->hairpin_pacing && (c->hairpin_peer[p] != 0) != want_paced) {
            continue;
          }
          uint64_t flag_off =
              c->varlen_flag_off +
              ((((uint64_t)slot * c->world + c->rank) * ROCE_VARLEN_MAX_CHUNKS + posted) *
               (uint64_t)c->n_rail) *
                  ROCE_FLAG_STRIDE;
          int rc = want_paced ? post_striped_paced(c, p, c->region + row_off + lo * 16,
                                                   row_off + lo * 16, (uint32_t)(hi - lo), flag_off,
                                                   seq, (int)(posted % (uint32_t)c->n_lane))
                              : post_striped(c, p, c->region + row_off + lo * 16, row_off + lo * 16,
                                             (uint32_t)(hi - lo), flag_off, seq,
                                             (int)(posted % (uint32_t)c->n_lane));
          if (rc != 0) {
            return -1;
          }
        }
      }
      posted++;
      idle = 0;
      continue;
    }
    if (++idle % 64 == 0) {
      if (drain_all(c) != 0) {
        return -1;
      }
      uint64_t err_seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_ERROR), __ATOMIC_ACQUIRE);
      if (err_seq != 0) {
        snprintf(c->err, sizeof(c->err),
                 "variable-length op %" PRIu64 " abandoned: kernel stopped at seq %" PRIu64, seq,
                 err_seq);
        return -1;
      }
      if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
        snprintf(c->err, sizeof(c->err), "RoCE proxy stopped inside variable-length op %" PRIu64, seq);
        return -1;
      }
    }
  }
  c->ops_posted += 1;
  return drain_all(c);
}

// Idle doorbell wait.  On aarch64 cores with FEAT_WFxT (HWCAP2_WFXT, e.g. the
// Cortex-X925/A725 CPUs of GB10), the proxy parks in WFET with the exclusive
// monitor armed on the doorbell's cache line instead of spinning on it.  The
// GPU's store of the next sequence to the coherent pinned host region is
// expected to clear the monitor and wake the core; WFET's absolute deadline
// (1 ms) bounds every park, so a missed wake costs at most that.  Until the
// nap, at most one park budget (1 ms) passes between doorbell and running-flag
// checks and at most eight (8 ms) between completion-queue drains, which is
// where completion errors surface; earlier wakes shorten both, and scheduling
// and drain work are not included.  Other CPUs, the ring transports (whose idle
// loop also forwards neighbors' mailbox traffic that never touches the doorbell
// line) and hairpin-paced transports keep the spin.  So do other operating
// systems: only Linux's AT_HWCAP2 is queried.  When Linux's arm64 event stream
// is on ("evtstrm" in /proc/cpuinfo), it also ends parks, so they are usually
// much shorter than the deadline (131 us on GB10).
//
// The longer gap between drains must not let completions overrun a CQ.  On the
// transports that park, every post waits in reserve() (post_striped, credits,
// all-gather relay forwards), so each (HCA, peer, lane) queue pair owes at most
// ROCE_RESERVE_OPS signaled ops, each of at most two work requests (payload and
// flag); an error flushes every one of them with its own completion.  The CQ of
// each HCA holds at least ROCE_SEND_DEPTH * ROCE_MAX_PEERS completions per lane.
// A drain (drain_cq) takes up to 32 completions per HCA, so a backlog clears
// over several drains, all within the CQ's capacity.
_Static_assert(2u * ROCE_RESERVE_OPS * (ROCE_MAX_PEERS - 1) <= ROCE_SEND_DEPTH * ROCE_MAX_PEERS,
               "a CQ must hold every completion the parked transports can owe");
#define ROCE_HWCAP2_WFXT (1ull << 31)  // AT_HWCAP2 bit for FEAT_WFxT (HWCAP2_WFXT)
#if defined(__aarch64__) && defined(__linux__) && defined(HWCAP2_WFXT)
_Static_assert(ROCE_HWCAP2_WFXT == HWCAP2_WFXT, "AT_HWCAP2 FEAT_WFxT bit");
#endif
static inline int roce_wfe_eligible(const roce_ctx_t* c, uint64_t hwcap2) {
  return c->ring == NULL && !c->hairpin_pacing && (hwcap2 & ROCE_HWCAP2_WFXT) != 0;
}
// After this many parks without a doorbell the proxy naps between polls instead,
// exactly as the spinning loop does after ROCE_IDLE_SPINS, so a long idle stretch
// leaves the core to the kernel's idle states: at most 8192 park budgets of 1 ms,
// excluding scheduling and drain time; early wakes shorten the stretch.  Tests
// may define a smaller value.
#ifndef ROCE_WFE_IDLE_PARKS
#define ROCE_WFE_IDLE_PARKS 8192
#endif
#if defined(__aarch64__) && defined(__linux__)
static inline uint64_t roce_cntvct(void) {
  uint64_t t;
  __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t)::"memory");
  return t;
}
static inline uint64_t roce_cntfrq(void) {
  uint64_t f;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return f;
}
// Same sequence as Linux __cmpwait_case_64, with WFET bounded by an absolute CNTVCT deadline.
static inline void roce_wait_change(volatile uint64_t* p, uint64_t old, uint64_t deadline) {
  uint64_t tmp;
  __asm__ volatile(
      "mov x9, %[dl]\n\t"
      "sevl\n\t"
      "wfe\n\t"
      "ldxr %x[tmp], %[v]\n\t"
      "eor %x[tmp], %x[tmp], %x[old]\n\t"
      "cbnz %x[tmp], 1f\n\t"
      ".inst 0xd5031009\n"  // wfet x9
      "1:"
      : [tmp] "=&r"(tmp), [v] "+Q"(*p)
      : [old] "r"(old), [dl] "r"(deadline)
      : "x9", "memory");
}
static int roce_use_wfe(const roce_ctx_t* c) {
  return roce_wfe_eligible(c, (uint64_t)getauxval(AT_HWCAP2));
}
#endif

#ifdef __linux__
// Restrict the proxy polling thread to high-capacity CPUs within its current
// affinity mask on asymmetric Linux systems (such as ARM big.LITTLE). No-op
// when sysfs cpu_capacity is absent, homogeneous, already restricted to one
// tier, or would collapse below two CPUs.
static void pin_high_capacity_cpus(void) {
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
    return;
  }
  int cpus[CPU_SETSIZE];
  uint32_t caps[CPU_SETSIZE];
  int count = 0;
  uint32_t min_cap = UINT32_MAX;
  uint32_t max_cap = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
    if (!CPU_ISSET(cpu, &allowed)) {
      continue;
    }
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    FILE* f = fopen(path, "r");
    if (f == NULL) {
      return;
    }
    unsigned long val = 0;
    int matched = fscanf(f, "%lu", &val);
    fclose(f);
    if (matched != 1 || val == 0 || val > UINT32_MAX) {
      return;
    }
    cpus[count] = cpu;
    caps[count] = (uint32_t)val;
    if (caps[count] < min_cap) min_cap = caps[count];
    if (caps[count] > max_cap) max_cap = caps[count];
    count++;
  }
  if (count < 2 || min_cap == max_cap) {
    return;
  }
  cpu_set_t next;
  CPU_ZERO(&next);
  int selected = 0;
  for (int i = 0; i < count; i++) {
    if ((uint64_t)caps[i] * 10 >= (uint64_t)max_cap * 9) {
      CPU_SET(cpus[i], &next);
      selected++;
    }
  }
  if (selected < 2) {
    CPU_ZERO(&next);
    selected = 0;
    uint64_t sum = (uint64_t)min_cap + (uint64_t)max_cap;
    for (int i = 0; i < count; i++) {
      if ((uint64_t)caps[i] * 2 > sum) {
        CPU_SET(cpus[i], &next);
        selected++;
      }
    }
  }
  if (selected >= 2 && selected < count) {
    (void)sched_setaffinity(0, sizeof(next), &next);
  }
}
#endif

static void* proxy_main(void* arg) {
  roce_ctx_t* c = (roce_ctx_t*)arg;
#ifdef __linux__
  (void)pthread_setname_np(pthread_self(), "flare-roce");
  pin_high_capacity_cpus();
#endif
  volatile uint8_t* ctrl = c->region + c->ctrl_off;
  // Spin while ops are flowing.  After ROCE_IDLE_SPINS polls without a
  // doorbell, request a short nanosleep between polls (the OS decides the
  // actual delay) so an idle runtime does not hold a core next to the
  // serving process.  The missed-doorbell catch-up below keeps the protocol
  // correct however long the thread is away.
  uint64_t idle = 0;
  const struct timespec nap = {0, 20000};
#if defined(__aarch64__) && defined(__linux__)
  // c->ring and c->hairpin_pacing are fixed before the first roce_start: roce_enable_ring and
  // roce_set_hairpin_peers reject a started context.
  const uint64_t wfe_slice = roce_use_wfe(c) ? roce_cntfrq() / 1000 : 0;  // bounded park: 1 ms
  const int use_wfe = wfe_slice != 0;  // a counter below 1 kHz cannot bound a park: poll
#else
  // Always 0: no WFET here. Calling the helper also keeps clang's -Wunused-function quiet.
  const int use_wfe = roce_wfe_eligible(c, 0);
#endif
  while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
    uint64_t seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_SEQ), __ATOMIC_ACQUIRE);
    // Dormant chunk-ready words remain zero. Signed ready/sequence comparisons
    // cease to distinguish them after INT64_MAX, and wrapping to zero would
    // also collide with the unpoisoned error sentinel. Fail before dispatch.
    if (seq > (uint64_t)INT64_MAX) {
      snprintf(c->err, sizeof(c->err),
               "RoCE sequence space exhausted at %" PRIu64 "; recreate the transport", seq);
      atomic_store(&c->failed, 1);
      return NULL;
    }
    if (seq == c->last_seq) {
      idle++;
      // Park until the long-idle nap; from then on poll and drain like the spinning loop.
      const int parking = use_wfe && idle <= ROCE_WFE_IDLE_PARKS;
      if (c->ring != NULL) {
        int ring2_active = (c->last_kind == KIND_RING2_STEP1 || c->last_kind == KIND_RING2_STEP2);
        if (!ring2_active || (idle & 15u) == 0) {
          if (ring_service(c) != 0) {
            atomic_store(&c->failed, 1);
            return NULL;
          }
        }
        if ((idle & 15u) == 0 && drain_cqs(c) != 0) {
          atomic_store(&c->failed, 1);
          return NULL;
        }
      } else if (parking ? (idle & 7u) == 0 : (idle & 63u) == 0) {
        // A park lasts until a store to the doorbell line, another wake event or the
        // 1 ms deadline, far longer than a poll: drain every 8 parks instead of every
        // 64 polls.
        if (drain_all(c) != 0) {
          atomic_store(&c->failed, 1);
          return NULL;
        }
      }
      // A long idle stretch naps: after the parks, or after ROCE_IDLE_SPINS polls.
      const int napping = !parking && (use_wfe || idle >= ROCE_IDLE_SPINS);
#ifdef ROCE_PROXY_IDLE_HOOK
      ROCE_PROXY_IDLE_HOOK(c, parking, napping, idle);  // test builds only
#endif
#if defined(__aarch64__) && defined(__linux__)
      if (parking) {
        roce_wait_change(ctrl_u64(ctrl, CTRL_SEQ), seq, roce_cntvct() + wfe_slice);
        continue;
      }
#endif
      if (napping) {
        nanosleep(&nap, NULL);
      }
      continue;
    }
    idle = 0;
    // The doorbell holds only the newest sequence.  Our kernel for op N
    // completes on the peers' payloads alone, so op N+1 can ring before
    // this thread has seen op N (it slept, or the scheduler moved it).
    // Peers cannot get further than one op ahead of us, so at most
    // ROCE_SLOTS doorbells are pending and every slot descriptor is intact:
    // post each missed sequence in order using its per-slot record.
    uint64_t pending = seq - c->last_seq;
    if (pending > ROCE_SLOTS) {
      snprintf(c->err, sizeof(c->err), "doorbell skipped %" PRIu64 " ops (last %" PRIu64 ", now %" PRIu64 ")", pending,
               c->last_seq, seq);
      atomic_store(&c->failed, 1);
      return NULL;
    }
    for (uint64_t s = c->last_seq + 1; pending > 0; s++, pending--) {
      uint32_t slot = s & 1u;
      uint32_t nbytes = *(ctrl_u32(ctrl, CTRL_SLOT_NBYTES) + slot);
      uint32_t kind = *(ctrl_u32(ctrl, CTRL_SLOT_KIND) + slot);
      int rc;
      if (kind == KIND_ONESHOT) {
        rc = post_op(c, s, nbytes);
      } else if (kind == KIND_RING2_STEP1) {
        rc = post_ring2_step(c, s, nbytes, 0);
      } else if (kind == KIND_RING2_STEP2) {
        rc = post_ring2_step(c, s, nbytes, 1);
      } else if (kind == KIND_VARLEN) {
        rc = run_varlen_op(c, s, nbytes, *(ctrl_u32(ctrl, CTRL_SLOT_CHUNK_PACKS) + slot),
                           *(ctrl_u32(ctrl, CTRL_SLOT_CHUNKS) + slot));
      } else if (kind_phases(kind) != 0) {
        uint32_t phases = kind_phases(kind);
        // Every rank runs the same op sequence, so all of them post and await the same credits.
        uint32_t credit = credit_phases(c->last_kind, kind);
        rc = credit != 0 ? post_credits(c, s) : 0;
        if (rc == 0) {
          uint32_t chunk_packs = *(ctrl_u32(ctrl, CTRL_SLOT_CHUNK_PACKS) + slot);
          uint32_t chunks = *(ctrl_u32(ctrl, CTRL_SLOT_CHUNKS) + slot);
          rc = kind_1hop(kind)
                   ? run_ring_bidir_op(c, s, nbytes, chunk_packs, chunks, phases, credit)
                   : run_pipe_op(c, s, nbytes, chunk_packs, chunks, phases, credit);
        }
      } else {
        snprintf(c->err, sizeof(c->err), "unknown op kind %u at seq %" PRIu64, kind, s);
        rc = -1;
      }
      if (rc != 0) {
        atomic_store(&c->failed, 1);
        return NULL;
      }
      c->last_seq = s;
      c->last_kind = kind;
    }
  }
  return NULL;
}

int roce_start(roce_ctx_t* c) {
  if (atomic_load(&c->running)) {
    return 0;
  }
  if (!c->started) {
    // A restart continues from the last posted sequence so ops that rang
    // the doorbell while the thread was stopped are still posted.
    volatile uint8_t* ctrl = c->region + c->ctrl_off;
    c->last_seq = __atomic_load_n(ctrl_u64(ctrl, CTRL_SEQ), __ATOMIC_ACQUIRE);
    c->started = 1;
  }
  atomic_store(&c->failed, 0);
  atomic_store(&c->running, 1);
  int rc = pthread_create(&c->thread, NULL, proxy_main, c);
  if (rc != 0) {
    atomic_store(&c->running, 0);
    set_err(c, "pthread_create", rc);
    return -1;
  }
  return 0;
}

void roce_stop(roce_ctx_t* c) {
  if (atomic_exchange(&c->running, 0)) {
    pthread_join(c->thread, NULL);
  }
}

int roce_failed(roce_ctx_t* c) { return atomic_load(&c->failed); }

const char* roce_error(roce_ctx_t* c) { return c->err; }

uint64_t roce_stat(roce_ctx_t* c, int which) {
  switch (which) {
    case 0:
      return c->ops_posted;
    case 1:
      return c->writes_completed;
    case 2:
      return c->last_seq;
    case 3:
      return c->ring_forwarded;
    case 4:
      if (c->ring == NULL) return c->world - 1;
      if (c->world == 2 || (c->ring_open && (c->rank == 0 || c->rank == c->world - 1))) return 1;
      return 2;
    case 5:
      return c->relay_forwarded;
    case 6:
      return (uint64_t)c->relay;
    default:
      return 0;
  }
}

uint64_t roce_hca_stat(roce_ctx_t* c, int hca, int which) {
  if (hca < 0 || hca >= c->n_hca) {
    return -1;
  }
  switch (which) {
    case 0:
      return c->hca[hca].writes_completed;
    case 1:
      return c->hca[hca].bytes_posted;
    default:
      return 0;
  }
}

void roce_destroy(roce_ctx_t* c) {
  if (c == NULL) {
    return;
  }
  roce_stop(c);
  for (int h = 0; h < ROCE_MAX_HCAS; h++) {
    roce_hca_t* hca = &c->hca[h];
    for (int p = 0; p < ROCE_MAX_PEERS; p++) {
      for (int l = 0; l < ROCE_MAX_LANES; l++) {
        if (hca->qp[p][l] != NULL) {
          ibv_destroy_qp(hca->qp[p][l]);
        }
      }
    }
    if (hca->cq != NULL) {
      ibv_destroy_cq(hca->cq);
    }
    if (hca->mr != NULL) {
      ibv_dereg_mr(hca->mr);
    }
    if (c->ring_mr[h] != NULL) ibv_dereg_mr(c->ring_mr[h]);
    if (hca->pd != NULL) {
      ibv_dealloc_pd(hca->pd);
    }
    if (hca->ctx != NULL) {
      ibv_close_device(hca->ctx);
    }
  }
  free(c->ring);
  free(c);
}
