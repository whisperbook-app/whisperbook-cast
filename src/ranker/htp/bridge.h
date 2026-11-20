// The C core of `en-speaker-ranker-v1-htp`: v3's encoder on the Hexagon HTP through QNN, in-process, with the
// residual stream on the CPU in fp32. Ported from whisperbook-speaker-model's bench/htp/wb_htp_ranker.c (phase 2),
// whose arithmetic it keeps: per layer, the attention and MLP branches run as W8A16 graphs on the HTP, and the CPU
// does the embedding lookup, the norms, the residual adds and the (de)quantising between them.
//
// This header is Cast's own API: no QNN type appears in it. The implementation is compiled against QAIRT's headers
// at build time (Cargo feature `htp`); QAIRT's libraries are dlopened at run time from the paths given. Nothing here
// prints, exits or unloads a library; every failure returns a code, and the message is in wb_htp_error().
#ifndef WB_HTP_BRIDGE_H
#define WB_HTP_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    WB_HTP_OK = 0,
    WB_HTP_E_LIBRARY = 1,      // a library could not be loaded, or lacks the expected symbols
    WB_HTP_E_UNSUPPORTED = 2,  // no QNN 2.x interface in the library
    WB_HTP_E_MODEL = 3,        // the manifest, the CPU weights or a context binary are not what the bridge expects
    WB_HTP_E_MEMORY = 4,       // an allocation failed: host memory, rpcmem, or the HTP refused a context
    WB_HTP_E_QNN = 5,          // any other QNN error
    WB_HTP_E_STATE = 6,        // out of order: the scene's bucket is not resident, staging while buckets are resident
    WB_HTP_E_INPUT = 7,        // a token id out of range, or more tokens than the largest bucket
};

typedef struct wb_htp wb_htp;

typedef struct {
    const char *qnn_htp;     // libQnnHtp.so
    const char *qnn_system;  // libQnnSystem.so
    const char *manifest;    // manifest.txt (compress/htp_branches.py export)
    const char *emb;         // emb.f32 [vocab, hidden]
    const char *norms;       // norms.f32 [1 + 2 x layers, hidden]
    int shared_spill;        // 1: the resident contexts form one spill-fill group (phase 2's default)
} wb_htp_config;

typedef struct {
    double embed_ms, htp_ms, cpu_ms;
} wb_htp_times;

// Loads the manifest, maps the CPU weights, opens QNN's HTP backend and device. The message of a failure goes to
// err (errlen bytes), as there is no handle yet.
int wb_htp_open(const wb_htp_config *cfg, wb_htp **out, char *err, size_t errlen);

// The backend's build id (QnnBackend_getBuildId), "" if it has none.
const char *wb_htp_build_id(const wb_htp *h);
// The QNN core API version of the loaded library's interface: major, minor, patch.
void wb_htp_api_version(const wb_htp *h, uint32_t version[3]);
// The HTP architecture QNN reports for this device (73 for v73), 0 if it reports none.
int wb_htp_arch(const wb_htp *h);
// The manifest's hidden size, the floats per token wb_htp_encode writes.
int wb_htp_hidden(const wb_htp *h);
// The smallest bucket of the manifest that holds n tokens, 0 if none does.
int wb_htp_bucket_for(const wb_htp *h, int n);

// Stages bucket T: maps its context binaries (paths in part order) and reads their graphs. Nothing may be resident.
int wb_htp_stage(wb_htp *h, int T, const char *const *paths, int nparts);
// Creates every staged bucket's QNN contexts (one spill-fill group when shared_spill), which become resident.
int wb_htp_create(wb_htp *h);
// 1 when bucket T is resident.
int wb_htp_resident(const wb_htp *h, int T);
// Frees every resident and staged bucket: registered buffers, contexts (the group's first last), rpcmem.
void wb_htp_unload(wb_htp *h);

// The encoder on n tokens (int64 ids, padded to the bucket with the manifest's pad id): writes h[:n], n x hidden
// floats, the residual stream after the last layer (heads.onnx applies the final norm). times may be NULL.
int wb_htp_encode(wb_htp *h, const int64_t *ids, int n, float *out, wb_htp_times *times);

// 1: phase 2's burst vote (DCVS off, maximum voltage corners, maximum RPC polling); 0: releases it.
int wb_htp_vote(wb_htp *h, int burst);

// The last failure's message.
const char *wb_htp_error(const wb_htp *h);

// Unloads, releases the vote, frees the device and backend. QNN's libraries stay loaded: they are never dlclosed.
void wb_htp_close(wb_htp *h);

#ifdef __cplusplus
}
#endif

#endif
