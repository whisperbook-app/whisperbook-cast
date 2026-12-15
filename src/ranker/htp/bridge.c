// The C core of `en-speaker-ranker-v1-htp` (bridge.h has the API and the design).
//
// Ported from whisperbook-speaker-model's bench/htp/wb_htp_ranker.c, the runner that measured phase 2's fix 1 on the
// phone (11.2 ms per line). The arithmetic and the order of the QNN calls are the runner's; what changed:
//   - every die() returns an error code, with the message in the handle; nothing prints or exits;
//   - the runner's globals live in the handle; the manifest and the context binaries are given by path;
//   - QNN's interface is taken by pointer, for any 2.x minor version (the runner copied the compiled headers' version
//     and required at least their minor): this core is built against QAIRT 2.52's headers and runs 2.44's libraries,
//     calling only functions both have, at the offsets QNN keeps across minor versions;
//   - buckets can be unloaded (buffers deregistered, contexts freed, rpcmem freed) and others loaded in their place;
//   - the burst vote can be released;
//   - one CPU thread (no OpenMP): fix 1 was measured with OMP_NUM_THREADS=1, and each row's arithmetic is the same
//     whichever thread computes it;
//   - the HTP architecture is read from QNN's platform info.
//
// Per scene, as the runner:
//   CPU   h = emb_norm(emb[ids]), padded with the pad id to the bucket T
//   per layer i:
//   CPU   x = attn_norm_i(h) (none in layer 0), quantised to the graph input's uint16 encoding
//   HTP   o = attn_i(x, key_bias | local_bias)
//   CPU   h += dequantised o; m = mlp_norm_i(h), quantised
//   HTP   mo = mlp_i(m)          (the split layers: two outputs, the ordinary and the massive channels)
//   CPU   h += dequantised mo
// and h[:n] is returned (heads.onnx, run by the caller, applies the final norm, the pooling and the heads).
#define _GNU_SOURCE
#include <assert.h>  // static_assert, which QAIRT 2.52's QnnHtpPerfInfrastructure.h uses without including it
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <arm_neon.h>

#include "HTP/QnnHtpContext.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "HTP/QnnHtpSystemContext.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "System/QnnSystemInterface.h"

#include "bridge.h"

#define MAXL 32
#define MAXB 4
#define MAXG 64
#define MAXC 8
#define MAXT 16384

typedef struct {  // one shared-memory buffer the DSP maps (rpcmem), used by every graph of a context
    void *data;
    size_t bytes;
    float scale;  // the encoding the buffer's codes are in (bias buffers: refilled when a graph's differs)
    int32_t offset;
    int valid;
} Buf;

enum { BX, BO, BOMAIN, BOMASSIVE, BKB, BLB, NBUF };  // x/m inputs, outputs, split outputs, key and local bias

typedef struct {
    char name[96];
    Qnn_Tensor_t t;
    uint32_t dims[4], rank;
    float scale;
    int32_t offset;
    size_t count;
} IO;

typedef struct {
    char name[96];
    Qnn_GraphHandle_t h;
    uint32_t nin, nout;
    IO in[2], out[2];
} Graph;

typedef struct {  // one context binary: a whole bucket, or a part of it
    char path[512];
    void *bin;
    size_t bin_size;
    Qnn_ContextHandle_t ctx;
    uint32_t ngraphs;
    Graph g[MAXG];
    Buf buf[NBUF];  // this context's own I/O buffers (one registration each: see bind)
    Qnn_MemHandle_t mh[NBUF];
} Ctx;

typedef struct {
    int T, nctx, staged, resident;
    Ctx c[MAXC];
    Graph *attn[MAXL], *mlp[MAXL];
    Ctx *actx[MAXL], *mctx[MAXL];  // the context holding each layer's attention and MLP graph
} Bucket;

typedef struct {  // the manifest (compress/htp_branches.py export)
    int hidden, vocab, layers, pad_id, window, nbuckets, buckets[MAXB], local[MAXL], attn_norm[MAXL];
    int split[MAXL], nmassive, massive[16], main_idx[1024], nmain;
    float eps, mask;
} Manifest;

struct wb_htp {
    Manifest M;
    void *emb_map, *norms_map;
    size_t emb_size, norms_size;
    const float *emb, *norms;
    const QNN_INTERFACE_VER_TYPE *qnn;           // the library's own table, by pointer (see the header comment)
    const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys;
    Qnn_LogHandle_t log;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
    void *(*rpc_alloc)(int, uint32_t, int);
    int (*rpc_to_fd)(void *);
    void (*rpc_free)(void *);
    uint32_t api[3];
    const char *build_id;
    int arch;
    const QnnHtpDevice_Infrastructure_t *infra;  // NULL: no performance infrastructure
    uint32_t power_id;
    int voted;
    int shared_spill;
    Qnn_ContextHandle_t group_first;  // the spill-fill group's first context (freed last)
    uint64_t max_spill_fill;          // the largest spill-fill buffer of any staged graph (bytes)
    Bucket b[MAXB];
    float *h;  // the residual stream, [largest bucket, hidden]
    char err[512];
};

// ---- errors ----

static __thread char qnn_said[256];  // QNN's last error-level log message on this thread

static void qnn_log(const char *fmt, QnnLog_Level_t level, uint64_t ts, va_list args) {
    (void)ts;
    if (level != QNN_LOG_LEVEL_ERROR) return;
    vsnprintf(qnn_said, sizeof qnn_said, fmt, args);
    size_t n = strlen(qnn_said);
    while (n && (qnn_said[n - 1] == '\n' || qnn_said[n - 1] == ' ')) qnn_said[--n] = 0;
}

static int fail(wb_htp *h, int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(h->err, sizeof h->err, fmt, ap);
    va_end(ap);
    return code;
}

#define TRY(x)                \
    do {                      \
        int rc_ = (x);        \
        if (rc_) return rc_;  \
    } while (0)

static int qcheck(wb_htp *h, Qnn_ErrorHandle_t e, const char *what) {
    if (e == QNN_SUCCESS) return WB_HTP_OK;
    unsigned code = (unsigned)QNN_GET_ERROR_CODE(e);
    int rc = code == QNN_COMMON_ERROR_MEM_ALLOC ? WB_HTP_E_MEMORY : WB_HTP_E_QNN;
    rc = fail(h, rc, "%s: QNN error %u%s%s", what, code, qnn_said[0] ? ": " : "", qnn_said);
    qnn_said[0] = 0;
    return rc;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int map_file(wb_htp *h, const char *path, void **p, size_t *size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0) return fail(h, WB_HTP_E_MODEL, "%s: %s", path, strerror(errno));
    if (fstat(fd, &st) || st.st_size <= 0) {
        close(fd);
        return fail(h, WB_HTP_E_MODEL, "%s: empty or unreadable", path);
    }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return fail(h, WB_HTP_E_MEMORY, "%s: mmap: %s", path, strerror(errno));
    *p = m;
    *size = (size_t)st.st_size;
    return WB_HTP_OK;
}

// ---- the manifest ----

static int read_ints(char *s, int *out, int max) {
    int n = 0;
    char *save = NULL;
    for (char *t = strtok_r(s, " \n", &save); t && n < max; t = strtok_r(NULL, " \n", &save)) out[n++] = atoi(t);
    return n;
}

static int load_manifest(wb_htp *h, const char *path) {
    Manifest *M = &h->M;
    char line[1024];
    FILE *f = fopen(path, "r");
    if (!f) return fail(h, WB_HTP_E_MODEL, "%s: %s", path, strerror(errno));
    int split[MAXL], nsplit = 0, version = 0;
    while (fgets(line, sizeof line, f)) {
        char key[32];
        int at = 0;
        if (sscanf(line, "%31s %n", key, &at) != 1) continue;
        char *rest = line + at;
        if (!strcmp(key, "wbhtp")) version = atoi(rest);
        else if (!strcmp(key, "hidden")) M->hidden = atoi(rest);
        else if (!strcmp(key, "vocab")) M->vocab = atoi(rest);
        else if (!strcmp(key, "layers")) M->layers = atoi(rest);
        else if (!strcmp(key, "pad_id")) M->pad_id = atoi(rest);
        else if (!strcmp(key, "eps")) M->eps = strtof(rest, NULL);
        else if (!strcmp(key, "mask")) M->mask = strtof(rest, NULL);
        else if (!strcmp(key, "window")) M->window = atoi(rest);
        else if (!strcmp(key, "buckets")) M->nbuckets = read_ints(rest, M->buckets, MAXB);
        else if (!strcmp(key, "local")) read_ints(rest, M->local, MAXL);
        else if (!strcmp(key, "attn_norm")) read_ints(rest, M->attn_norm, MAXL);
        else if (!strcmp(key, "split")) nsplit = read_ints(rest, split, MAXL);
        else if (!strcmp(key, "massive")) M->nmassive = read_ints(rest, M->massive, 16);
    }
    fclose(f);
    if (version != 1 || M->hidden <= 0 || M->hidden > 1024 || M->hidden % 16 || M->layers <= 0 || M->layers > MAXL ||
        M->nbuckets <= 0 || M->nbuckets > MAXB || M->vocab <= 0 || M->pad_id < 0 || M->pad_id >= M->vocab)
        return fail(h, WB_HTP_E_MODEL, "%s: incomplete manifest", path);
    if (M->buckets[0] <= 0 || M->buckets[0] > MAXT)
        return fail(h, WB_HTP_E_MODEL, "%s: bucket size out of range", path);
    for (int k = 1; k < M->nbuckets; k++)
        if (M->buckets[k] <= M->buckets[k - 1] || M->buckets[k] > MAXT)
            return fail(h, WB_HTP_E_MODEL, "%s: buckets not ascending or out of range", path);
    for (int i = 0; i < nsplit; i++) {
        if (split[i] < 0 || split[i] >= M->layers) return fail(h, WB_HTP_E_MODEL, "%s: split layer out of range", path);
        M->split[split[i]] = 1;
    }
    int is_massive[1024] = {0};
    for (int i = 0; i < M->nmassive; i++) {
        if (M->massive[i] < 0 || M->massive[i] >= M->hidden) return fail(h, WB_HTP_E_MODEL, "%s: massive channel out of range", path);
        is_massive[M->massive[i]] = 1;
    }
    for (int c = 0; c < M->hidden; c++)
        if (!is_massive[c]) M->main_idx[M->nmain++] = c;
    return WB_HTP_OK;
}

// ---- QNN ----

static int open_lib(wb_htp *h, const char *path, void **lib) {
    *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!*lib) return fail(h, WB_HTP_E_LIBRARY, "cannot load %s: %s", path, dlerror());
    return WB_HTP_OK;
}

// The HTP architecture QNN reports for the first hardware device, 0 if it reports none.
static int read_arch(wb_htp *h) {
    if (!h->qnn->deviceGetPlatformInfo || !h->qnn->deviceFreePlatformInfo) return 0;
    const QnnDevice_PlatformInfo_t *pi = NULL;
    if (h->qnn->deviceGetPlatformInfo(h->log, &pi) != QNN_SUCCESS || !pi) return 0;
    int arch = 0;
    if (pi->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1 && pi->v1.numHwDevices > 0 && pi->v1.hwDevices) {
        const QnnDevice_HardwareDeviceInfo_t *d = &pi->v1.hwDevices[0];
        if (d->version == QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1 && d->v1.deviceInfoExtension) {
            const QnnHtpDevice_DeviceInfoExtension_t *x =
                (const QnnHtpDevice_DeviceInfoExtension_t *)d->v1.deviceInfoExtension;
            if (x->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP) arch = (int)x->onChipDevice.arch;
        }
    }
    h->qnn->deviceFreePlatformInfo(h->log, pi);
    return arch;
}

static int open_qnn(wb_htp *h, const wb_htp_config *cfg) {
    void *lib, *sys, *rpc;
    TRY(open_lib(h, cfg->qnn_htp, &lib));
    TRY(open_lib(h, cfg->qnn_system, &sys));
    Qnn_ErrorHandle_t (*providers)(const QnnInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnInterface_t ***, uint32_t *))dlsym(lib, "QnnInterface_getProviders");
    Qnn_ErrorHandle_t (*sys_providers)(const QnnSystemInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnSystemInterface_t ***, uint32_t *))dlsym(sys, "QnnSystemInterface_getProviders");
    if (!providers || !sys_providers) return fail(h, WB_HTP_E_LIBRARY, "QNN libraries without their interface providers");
    const QnnInterface_t **p = NULL;
    const QnnSystemInterface_t **sp = NULL;
    uint32_t n = 0;
    TRY(qcheck(h, providers(&p, &n), "QnnInterface_getProviders"));
    for (uint32_t i = 0; i < n && !h->qnn; i++)
        if (p[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) {
            h->qnn = &p[i]->QNN_INTERFACE_VER_NAME;
            h->api[0] = p[i]->apiVersion.coreApiVersion.major;
            h->api[1] = p[i]->apiVersion.coreApiVersion.minor;
            h->api[2] = p[i]->apiVersion.coreApiVersion.patch;
        }
    if (!h->qnn) return fail(h, WB_HTP_E_UNSUPPORTED, "%s has no QNN %d.x interface", cfg->qnn_htp, QNN_API_VERSION_MAJOR);
    TRY(qcheck(h, sys_providers(&sp, &n), "QnnSystemInterface_getProviders"));
    for (uint32_t i = 0; i < n && !h->qsys; i++)
        if (sp[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR) h->qsys = &sp[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
    if (!h->qsys)
        return fail(h, WB_HTP_E_UNSUPPORTED, "%s has no QNN system %d.x interface", cfg->qnn_system, QNN_SYSTEM_API_VERSION_MAJOR);
    const QNN_INTERFACE_VER_TYPE *q = h->qnn;
    if (!q->backendCreate || !q->deviceCreate || !q->contextCreateFromBinary || !q->graphRetrieve ||
        !q->graphExecute || !q->memRegister || !q->memDeRegister || !q->contextFree || !q->deviceFree ||
        !q->backendFree || !q->deviceGetInfrastructure || !h->qsys->systemContextCreate ||
        !h->qsys->systemContextGetBinaryInfo || !h->qsys->systemContextFree)
        return fail(h, WB_HTP_E_UNSUPPORTED, "the QNN %u.%u interface lacks a function this bridge calls", h->api[0], h->api[1]);
    if (q->logCreate && q->logCreate(qnn_log, QNN_LOG_LEVEL_ERROR, &h->log) != QNN_SUCCESS) h->log = NULL;
    TRY(qcheck(h, q->backendCreate(h->log, NULL, &h->backend), "backendCreate"));
    TRY(qcheck(h, q->deviceCreate(h->log, NULL, &h->device), "deviceCreate"));
    if (!q->backendGetBuildId || q->backendGetBuildId(&h->build_id) != QNN_SUCCESS || !h->build_id) h->build_id = "";
    h->arch = read_arch(h);

    TRY(open_lib(h, "libcdsprpc.so", &rpc));
    h->rpc_alloc = (void *(*)(int, uint32_t, int))dlsym(rpc, "rpcmem_alloc");
    h->rpc_to_fd = (int (*)(void *))dlsym(rpc, "rpcmem_to_fd");
    h->rpc_free = (void (*)(void *))dlsym(rpc, "rpcmem_free");
    if (!h->rpc_alloc || !h->rpc_to_fd || !h->rpc_free)
        return fail(h, WB_HTP_E_LIBRARY, "libcdsprpc.so has no rpcmem_alloc / rpcmem_to_fd / rpcmem_free");

    QnnDevice_Infrastructure_t infra = NULL;
    if (q->deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
        const QnnHtpDevice_Infrastructure_t *htp = (const QnnHtpDevice_Infrastructure_t *)infra;
        if (htp->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF && htp->perfInfra.createPowerConfigId &&
            htp->perfInfra.setPowerConfig && htp->perfInfra.destroyPowerConfigId)
            h->infra = htp;
    }
    return WB_HTP_OK;
}

int wb_htp_vote(wb_htp *h, int burst) {
    if (!burst) {
        if (!h->voted) return WB_HTP_OK;
        h->voted = 0;
        return qcheck(h, h->infra->perfInfra.destroyPowerConfigId(h->power_id), "destroyPowerConfigId");
    }
    if (h->voted) return WB_HTP_OK;
    if (!h->infra) return fail(h, WB_HTP_E_UNSUPPORTED, "the HTP backend offers no performance infrastructure");
    // zimage-phone's burst vote (what qnn-net-run --perf_profile burst sets): DCVS off, performance mode, both voltage
    // corners at their maximum, sleep latency 40 us, RPC control latency 100 us, maximum RPC polling.
    const QnnHtpDevice_PerfInfrastructure_t *perf = &h->infra->perfInfra;
    uint32_t id = 0;
    TRY(qcheck(h, perf->createPowerConfigId(0, 0, &id), "createPowerConfigId"));
    QnnHtpPerfInfrastructure_PowerConfig_t dcvs;
    memset(&dcvs, 0, sizeof dcvs);
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs.dcvsV3Config.contextId = id;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.dcvsEnable = 0;
    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.sleepLatency = 40;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.busVoltageCornerMin = dcvs.dcvsV3Config.busVoltageCornerTarget =
        dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.setCoreParams = 1;
    dcvs.dcvsV3Config.coreVoltageCornerMin = dcvs.dcvsV3Config.coreVoltageCornerTarget =
        dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    QnnHtpPerfInfrastructure_PowerConfig_t lat, poll;
    memset(&lat, 0, sizeof lat);
    memset(&poll, 0, sizeof poll);
    lat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    lat.rpcControlLatencyConfig = 100;
    poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    poll.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;
    const QnnHtpPerfInfrastructure_PowerConfig_t *c1[] = {&dcvs, NULL}, *c2[] = {&lat, &poll, NULL};
    int rc = qcheck(h, perf->setPowerConfig(id, c1), "setPowerConfig (DCVS)");
    if (!rc) rc = qcheck(h, perf->setPowerConfig(id, c2), "setPowerConfig (RPC)");
    if (rc) {
        perf->destroyPowerConfigId(id);
        return rc;
    }
    h->power_id = id;
    h->voted = 1;
    return WB_HTP_OK;
}

// ---- context binaries ----

static int own_tensor(wb_htp *h, IO *io, const Qnn_Tensor_t *src, const char *where) {
    const char *name;
    Qnn_DataType_t dt;
    const Qnn_QuantizeParams_t *q;
    uint32_t rank;
    const uint32_t *dims;
    io->t = *src;
    if (src->version == QNN_TENSOR_VERSION_1) {
        name = src->v1.name, dt = src->v1.dataType, q = &src->v1.quantizeParams, rank = src->v1.rank, dims = src->v1.dimensions;
    } else if (src->version == QNN_TENSOR_VERSION_2) {
        name = src->v2.name, dt = src->v2.dataType, q = &src->v2.quantizeParams, rank = src->v2.rank, dims = src->v2.dimensions;
    } else {
        return fail(h, WB_HTP_E_MODEL, "%s: tensor version %u", where, (unsigned)src->version);
    }
    snprintf(io->name, sizeof io->name, "%s", name ? name : "");
    if (dt != QNN_DATATYPE_UFIXED_POINT_16)
        return fail(h, WB_HTP_E_MODEL, "%s tensor %s: data type 0x%x, expected uint16", where, io->name, dt);
    if (q->encodingDefinition != QNN_DEFINITION_DEFINED || q->quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET)
        return fail(h, WB_HTP_E_MODEL, "%s tensor %s: not a per-tensor scale/offset encoding", where, io->name);
    io->scale = q->scaleOffsetEncoding.scale;
    io->offset = q->scaleOffsetEncoding.offset;
    if (rank > 4) return fail(h, WB_HTP_E_MODEL, "%s tensor %s: rank %u", where, io->name, rank);
    io->rank = rank;
    io->count = 1;
    for (uint32_t d = 0; d < rank; d++) io->dims[d] = dims[d], io->count *= dims[d];
    if (io->t.version == QNN_TENSOR_VERSION_1) {
        io->t.v1.name = io->name;
        io->t.v1.dimensions = io->dims;
    } else {
        io->t.v2.name = io->name;
        io->t.v2.dimensions = io->dims;
        io->t.v2.isDynamicDimensions = NULL;
        io->t.v2.sparseParams = (Qnn_SparseParams_t)QNN_SPARSE_PARAMS_INIT;
    }
    return WB_HTP_OK;
}

// The HTP's per-graph blob info (QnnSystemContext_GraphInfoV3_t.graphBlobInfo): a V1 record first, with the graph's
// spill-fill buffer size.
static void note_blob(wb_htp *h, const void *blob, uint32_t size) {
    if (!blob || size < sizeof(QnnHtpSystemContext_GraphBlobInfo_t)) return;
    const QnnHtpSystemContext_GraphBlobInfo_t *bi = blob;
    if (bi->version == QNN_SYSTEM_CONTEXT_HTP_GRAPH_INFO_BLOB_VERSION_V1 &&
        bi->contextBinaryGraphBlobInfoV1.spillFillBufferSize > h->max_spill_fill)
        h->max_spill_fill = bi->contextBinaryGraphBlobInfoV1.spillFillBufferSize;
}

static int read_graph_info(wb_htp *h, Ctx *c, const char *name, uint32_t nin, const Qnn_Tensor_t *in, uint32_t nout,
                           const Qnn_Tensor_t *out) {
    if (c->ngraphs == MAXG) return fail(h, WB_HTP_E_MODEL, "too many graphs in %s", c->path);
    Graph *g = &c->g[c->ngraphs++];
    snprintf(g->name, sizeof g->name, "%s", name ? name : "");
    if (nin > 2 || nout > 2) return fail(h, WB_HTP_E_MODEL, "graph %s: %u inputs, %u outputs", g->name, nin, nout);
    g->nin = nin, g->nout = nout;
    for (uint32_t i = 0; i < nin; i++) TRY(own_tensor(h, &g->in[i], &in[i], g->name));
    for (uint32_t i = 0; i < nout; i++) TRY(own_tensor(h, &g->out[i], &out[i], g->name));
    return WB_HTP_OK;
}

static IO *io_named(Graph *g, int input, const char *name) {
    IO *v = input ? g->in : g->out;
    uint32_t n = input ? g->nin : g->nout;
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(v[i].name, name)) return &v[i];
    return NULL;
}

static void point(IO *io, Qnn_MemHandle_t mh) {
    if (io->t.version == QNN_TENSOR_VERSION_1) {
        io->t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        io->t.v1.memHandle = mh;
    } else {
        io->t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        io->t.v2.memHandle = mh;
    }
}

// Context c's buffer `kind`, allocated on first use (rpcmem), registered with c for tensors like `like`, and the tensor
// pointed at it. Each buffer is registered with one context only; a bucket split in parts has a set per part.
static int bind(wb_htp *h, Ctx *c, int kind, IO *like) {
    Buf *buf = &c->buf[kind];
    if (!buf->data) {
        buf->bytes = like->count * sizeof(uint16_t);
        buf->data = h->rpc_alloc(25 /* RPCMEM_HEAP_ID_SYSTEM */, 1 /* RPCMEM_DEFAULT_FLAGS */, (int)buf->bytes);
        if (!buf->data) return fail(h, WB_HTP_E_MEMORY, "rpcmem_alloc of %zu bytes failed", buf->bytes);
    }
    if (like->count * sizeof(uint16_t) != buf->bytes)
        return fail(h, WB_HTP_E_MODEL, "%s: tensor %s does not fit its buffer", c->path, like->name);
    if (!c->mh[kind]) {
        Qnn_MemDescriptor_t d = QNN_MEM_DESCRIPTOR_INIT;
        d.memShape.numDim = like->rank;
        d.memShape.dimSize = like->dims;
        d.dataType = QNN_DATATYPE_UFIXED_POINT_16;
        d.memType = QNN_MEM_TYPE_ION;
        d.ionInfo.fd = h->rpc_to_fd(buf->data);
        TRY(qcheck(h, h->qnn->memRegister(c->ctx, &d, 1, &c->mh[kind]), "memRegister"));
    }
    point(like, c->mh[kind]);
    return WB_HTP_OK;
}

static int stage_ctx(wb_htp *h, Ctx *c) {
    const char *path = c->path;
    TRY(map_file(h, path, &c->bin, &c->bin_size));
    QnnSystemContext_Handle_t sys = NULL;
    const QnnSystemContext_BinaryInfo_t *bi = NULL;
    Qnn_ContextBinarySize_t bsz = 0;
    TRY(qcheck(h, h->qsys->systemContextCreate(&sys), "systemContextCreate"));
    int rc = qcheck(h, h->qsys->systemContextGetBinaryInfo(sys, c->bin, c->bin_size, &bi, &bsz), path);
    uint32_t n = 0;
    const QnnSystemContext_GraphInfo_t *gs = NULL;
    if (!rc) {
        if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) n = bi->contextBinaryInfoV1.numGraphs, gs = bi->contextBinaryInfoV1.graphs;
        else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) n = bi->contextBinaryInfoV2.numGraphs, gs = bi->contextBinaryInfoV2.graphs;
        else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) n = bi->contextBinaryInfoV3.numGraphs, gs = bi->contextBinaryInfoV3.graphs;
        else rc = fail(h, WB_HTP_E_MODEL, "%s: binary info version %u", path, (unsigned)bi->version);
    }
    for (uint32_t i = 0; !rc && i < n; i++) {
        const QnnSystemContext_GraphInfo_t *g = &gs[i];
        if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1)
            rc = read_graph_info(h, c, g->graphInfoV1.graphName, g->graphInfoV1.numGraphInputs, g->graphInfoV1.graphInputs,
                                 g->graphInfoV1.numGraphOutputs, g->graphInfoV1.graphOutputs);
        else if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2)
            rc = read_graph_info(h, c, g->graphInfoV2.graphName, g->graphInfoV2.numGraphInputs, g->graphInfoV2.graphInputs,
                                 g->graphInfoV2.numGraphOutputs, g->graphInfoV2.graphOutputs);
        else if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
            rc = read_graph_info(h, c, g->graphInfoV3.graphName, g->graphInfoV3.numGraphInputs, g->graphInfoV3.graphInputs,
                                 g->graphInfoV3.numGraphOutputs, g->graphInfoV3.graphOutputs);
            note_blob(h, g->graphInfoV3.graphBlobInfo, g->graphInfoV3.graphBlobInfoSize);
        } else
            rc = fail(h, WB_HTP_E_MODEL, "%s: graph info version %u", path, (unsigned)g->version);
    }
    h->qsys->systemContextFree(sys);  // the tensors were copied; names and dims point at our own storage
    return rc;
}

static int bucket_index(const wb_htp *h, int T) {
    for (int k = 0; k < h->M.nbuckets; k++)
        if (h->M.buckets[k] == T) return k;
    return -1;
}

int wb_htp_stage(wb_htp *h, int T, const char *const *paths, int nparts) {
    for (int k = 0; k < h->M.nbuckets; k++)
        if (h->b[k].resident) return fail(h, WB_HTP_E_STATE, "bucket %d is resident: unload before staging", h->b[k].T);
    int k = bucket_index(h, T);
    if (k < 0) return fail(h, WB_HTP_E_MODEL, "bucket %d is not in the manifest", T);
    Bucket *b = &h->b[k];
    if (b->staged) return fail(h, WB_HTP_E_STATE, "bucket %d is already staged", T);
    if (nparts < 1 || nparts > MAXC) return fail(h, WB_HTP_E_MODEL, "bucket %d: %d context binaries", T, nparts);
    memset(b, 0, sizeof *b);
    b->T = T;
    b->nctx = nparts;
    b->staged = 1;  // so that a failure below is cleaned up by wb_htp_unload
    for (int j = 0; j < nparts; j++) {
        if (!paths[j] || strlen(paths[j]) >= sizeof b->c[j].path) return fail(h, WB_HTP_E_MODEL, "bucket %d: bad path", T);
        snprintf(b->c[j].path, sizeof b->c[j].path, "%s", paths[j]);
        int rc = stage_ctx(h, &b->c[j]);
        if (rc) {
            char keep[sizeof h->err];
            memcpy(keep, h->err, sizeof keep);
            wb_htp_unload(h);
            memcpy(h->err, keep, sizeof keep);
            return rc;
        }
    }
    return WB_HTP_OK;
}

// The bucket's QNN contexts. With `group` (spill-fill sharing on), every context joins one group whose single
// spill-fill buffer, the largest any staged graph needs, serves all graphs: they run one at a time. Without it, QNN
// gives each graph its own buffer (QnnHtpContext.h, QNN_HTP_CONTEXT_CONFIG_OPTION_REGISTER_MULTI_CONTEXTS).
static int create_bucket(wb_htp *h, Bucket *b, int group) {
    const Manifest *M = &h->M;
    const int T = b->T;
    for (int k = 0; k < b->nctx; k++) {
        Ctx *c = &b->c[k];
        QnnHtpContext_CustomConfig_t cc = QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT;
        cc.option = QNN_HTP_CONTEXT_CONFIG_OPTION_REGISTER_MULTI_CONTEXTS;
        cc.groupRegistration.firstGroupHandle = h->group_first;
        cc.groupRegistration.maxSpillFillBuffer = h->max_spill_fill;
        QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
        cfg.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
        cfg.customConfig = &cc;
        const QnnContext_Config_t *cfgs[] = {&cfg, NULL};
        TRY(qcheck(h, h->qnn->contextCreateFromBinary(h->backend, h->device, group ? cfgs : NULL, c->bin, c->bin_size,
                                                      &c->ctx, NULL),
                   c->path));
        if (group && !h->group_first) h->group_first = c->ctx;
        munmap(c->bin, c->bin_size);  // QNN keeps its own copy of the context
        c->bin = NULL;
        for (uint32_t i = 0; i < c->ngraphs; i++) {
            Graph *g = &c->g[i];
            char kind[8];
            int layer = -1, t = 0;
            TRY(qcheck(h, h->qnn->graphRetrieve(c->ctx, g->name, &g->h), g->name));
            if (sscanf(g->name, "%4[a-z]%d_T%d", kind, &layer, &t) != 3 || t != T || layer < 0 || layer >= M->layers)
                return fail(h, WB_HTP_E_MODEL, "%s: unexpected graph %s", c->path, g->name);
            if (!strcmp(kind, "attn")) b->attn[layer] = g;
            else if (!strcmp(kind, "mlp")) b->mlp[layer] = g;
            else return fail(h, WB_HTP_E_MODEL, "%s: unexpected graph %s", c->path, g->name);
        }
    }
    for (int i = 0; i < M->layers; i++) {
        if (!b->attn[i] || !b->mlp[i]) return fail(h, WB_HTP_E_MODEL, "bucket %d: layer %d is missing a graph", T, i);
        Ctx *ca = NULL, *cm = NULL;  // the contexts holding layer i's graphs
        for (int k = 0; k < b->nctx; k++) {
            if (b->attn[i] >= b->c[k].g && b->attn[i] < b->c[k].g + MAXG) ca = &b->c[k];
            if (b->mlp[i] >= b->c[k].g && b->mlp[i] < b->c[k].g + MAXG) cm = &b->c[k];
        }
        IO *x = io_named(b->attn[i], 1, "x"), *o = io_named(b->attn[i], 0, "o");
        IO *bias = io_named(b->attn[i], 1, M->local[i] ? "local_bias" : "key_bias");
        IO *m = io_named(b->mlp[i], 1, "m"), *mo = io_named(b->mlp[i], 0, "mo");
        IO *mm = io_named(b->mlp[i], 0, "mo_massive");
        if (!x || !o || !bias || !m || !mo || (M->split[i] && !mm))
            return fail(h, WB_HTP_E_MODEL, "bucket %d: layer %d graphs lack the expected inputs or outputs", T, i);
        if (x->count != (size_t)T * M->hidden || m->count != x->count || o->count != x->count)
            return fail(h, WB_HTP_E_MODEL, "bucket %d: layer %d: unexpected shapes", T, i);
        if (M->split[i] && (mo->count != (size_t)T * M->nmain || mm->count != (size_t)T * M->nmassive))
            return fail(h, WB_HTP_E_MODEL, "bucket %d: layer %d: unexpected split shapes", T, i);
        if (!M->split[i] && mo->count != x->count) return fail(h, WB_HTP_E_MODEL, "bucket %d: layer %d: unexpected MLP shape", T, i);
        b->actx[i] = ca, b->mctx[i] = cm;
        TRY(bind(h, ca, BX, x));
        TRY(bind(h, ca, BO, o));
        TRY(bind(h, ca, M->local[i] ? BLB : BKB, bias));
        TRY(bind(h, cm, BX, m));
        if (M->split[i]) {
            TRY(bind(h, cm, BOMAIN, mo));
            TRY(bind(h, cm, BOMASSIVE, mm));
        } else {
            TRY(bind(h, cm, BO, mo));
        }
    }
    return WB_HTP_OK;
}

int wb_htp_create(wb_htp *h) {
    int any = 0;
    for (int k = 0; k < h->M.nbuckets; k++) {
        Bucket *b = &h->b[k];
        if (!b->staged) continue;
        any = 1;
        int rc = create_bucket(h, b, h->shared_spill);
        if (rc) {
            char keep[sizeof h->err];
            memcpy(keep, h->err, sizeof keep);
            wb_htp_unload(h);
            memcpy(h->err, keep, sizeof keep);
            return rc;
        }
        b->staged = 0;
        b->resident = 1;
    }
    return any ? WB_HTP_OK : fail(h, WB_HTP_E_STATE, "no bucket is staged");
}

int wb_htp_resident(const wb_htp *h, int T) {
    int k = bucket_index(h, T);
    return k >= 0 && h->b[k].resident;
}

void wb_htp_unload(wb_htp *h) {
    // Buffers first, then every context but the spill-fill group's first, then that one, then the shared memory.
    for (int k = 0; k < h->M.nbuckets; k++) {
        Bucket *b = &h->b[k];
        for (int j = 0; j < b->nctx; j++)
            for (int t = 0; t < NBUF; t++)
                if (b->c[j].mh[t]) h->qnn->memDeRegister(&b->c[j].mh[t], 1), b->c[j].mh[t] = NULL;
    }
    for (int k = 0; k < h->M.nbuckets; k++) {
        Bucket *b = &h->b[k];
        for (int j = 0; j < b->nctx; j++)
            if (b->c[j].ctx && b->c[j].ctx != h->group_first) h->qnn->contextFree(b->c[j].ctx, NULL), b->c[j].ctx = NULL;
    }
    if (h->group_first) h->qnn->contextFree(h->group_first, NULL), h->group_first = NULL;
    for (int k = 0; k < h->M.nbuckets; k++) {
        Bucket *b = &h->b[k];
        for (int j = 0; j < b->nctx; j++) {
            Ctx *c = &b->c[j];
            for (int t = 0; t < NBUF; t++)
                if (c->buf[t].data) h->rpc_free(c->buf[t].data);
            if (c->bin) munmap(c->bin, c->bin_size);
        }
        memset(b, 0, sizeof *b);
    }
    h->max_spill_fill = 0;
}

// ---- CPU side: NEON, row by row (hidden size a multiple of 16), one thread ----

static inline uint16_t quant(float v, float scale, float off) {
    float q = nearbyintf(v / scale) - off;  // real = scale * (q + offset)
    q = !(q > 0.f) ? 0.f : q;
    return (uint16_t)(q > 65535.f ? 65535.f : q);
}

// Mean and 1/std of one row, two passes in float32 (as torch's LayerNorm).
static inline void row_stats(const float *r, int d, float eps, float *mean, float *rstd) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int c = 0; c < d; c += 16) {
        a0 = vaddq_f32(a0, vld1q_f32(r + c)), a1 = vaddq_f32(a1, vld1q_f32(r + c + 4));
        a2 = vaddq_f32(a2, vld1q_f32(r + c + 8)), a3 = vaddq_f32(a3, vld1q_f32(r + c + 12));
    }
    const float m = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) / d;
    const float32x4_t vm = vdupq_n_f32(m);
    a0 = a1 = a2 = a3 = vdupq_n_f32(0);
    for (int c = 0; c < d; c += 16) {
        float32x4_t z0 = vsubq_f32(vld1q_f32(r + c), vm), z1 = vsubq_f32(vld1q_f32(r + c + 4), vm);
        float32x4_t z2 = vsubq_f32(vld1q_f32(r + c + 8), vm), z3 = vsubq_f32(vld1q_f32(r + c + 12), vm);
        a0 = vfmaq_f32(a0, z0, z0), a1 = vfmaq_f32(a1, z1, z1), a2 = vfmaq_f32(a2, z2, z2), a3 = vfmaq_f32(a3, z3, z3);
    }
    *mean = m;
    *rstd = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) / d + eps);
}

// o = uint16 codes of norm(r) (w NULL: of r itself) in the encoding (scale, offset): round(y / scale) - offset,
// ties to even, saturated to [0, 65535].
static inline void row_quant(const float *r, const float *w, uint16_t *o, int d, float eps, float scale, float off) {
    float mean = 0, rstd = 1;
    if (w) row_stats(r, d, eps, &mean, &rstd);
    const float32x4_t vm = vdupq_n_f32(mean), vr = vdupq_n_f32(rstd), vi = vdupq_n_f32(1.0f / scale),
                      vo = vdupq_n_f32(off);
    for (int c = 0; c < d; c += 8) {
        float32x4_t y0 = vld1q_f32(r + c), y1 = vld1q_f32(r + c + 4);
        if (w) {
            y0 = vmulq_f32(vmulq_f32(vsubq_f32(y0, vm), vr), vld1q_f32(w + c));
            y1 = vmulq_f32(vmulq_f32(vsubq_f32(y1, vm), vr), vld1q_f32(w + c + 4));
        }
        int32x4_t i0 = vcvtnq_s32_f32(vsubq_f32(vmulq_f32(y0, vi), vo));
        int32x4_t i1 = vcvtnq_s32_f32(vsubq_f32(vmulq_f32(y1, vi), vo));
        vst1q_u16(o + c, vcombine_u16(vqmovun_s32(i0), vqmovun_s32(i1)));
    }
}

// r[c] += scale * (q[c] + offset) over a contiguous row of `width` (a multiple of 8).
static inline void row_add(float *r, const uint16_t *q, int width, float scale, float off) {
    const float32x4_t vs = vdupq_n_f32(scale), vo = vdupq_n_f32(off);
    for (int c = 0; c < width; c += 8) {
        uint16x8_t u = vld1q_u16(q + c);
        float32x4_t a = vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u))), vo);
        float32x4_t b = vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u))), vo);
        vst1q_f32(r + c, vfmaq_f32(vld1q_f32(r + c), a, vs));
        vst1q_f32(r + c + 4, vfmaq_f32(vld1q_f32(r + c + 4), b, vs));
    }
}

typedef struct {  // a graph's output to add into the residual stream: codes [T, width], scattered by idx if set
    const uint16_t *q;
    int width;
    const int *idx;
    const IO *io;
} Add;

// The CPU's step between two HTP calls, one pass per row: h += every output in `adds`; then, if `next` is set, the
// next graph's input, norm(h) with weight w (w NULL: h itself), quantised into xq.
static void cpu_step(const Manifest *M, float *h, int T, const Add *adds, int nadds, const float *w, const IO *next,
                     uint16_t *xq) {
    const int d = M->hidden;
    for (int t = 0; t < T; t++) {
        float *r = h + (size_t)t * d;
        for (int k = 0; k < nadds; k++) {
            const Add *a = &adds[k];
            const uint16_t *q = a->q + (size_t)t * a->width;
            const float scale = a->io->scale, off = (float)a->io->offset;
            if (!a->idx) row_add(r, q, a->width, scale, off);
            else for (int j = 0; j < a->width; j++) r[a->idx[j]] += scale * ((float)q[j] + off);
        }
        if (next) row_quant(r, w, xq + (size_t)t * d, d, M->eps, next->scale, (float)next->offset);
    }
}

static void norm_inplace(const Manifest *M, float *h, const float *w, int T) {
    const int d = M->hidden;
    for (int t = 0; t < T; t++) {
        float *r = h + (size_t)t * d, mean, rstd;
        row_stats(r, d, M->eps, &mean, &rstd);
        for (int c = 0; c < d; c++) r[c] = (r[c] - mean) * rstd * w[c];
    }
}

static void fill_bias(const Manifest *M, Buf *buf, const IO *io, int T, int n, int local) {
    if (buf->valid && buf->scale == io->scale && buf->offset == io->offset) return;
    const uint16_t zero = quant(0.f, io->scale, (float)io->offset), mask = quant(M->mask, io->scale, (float)io->offset);
    uint16_t *q = buf->data;
    if (!local) {
        for (int k = 0; k < T; k++) q[k] = k < n ? zero : mask;
    } else {
        for (int i = 0; i < T; i++)
            for (int k = 0; k < T; k++) q[(size_t)i * T + k] = (k < n && abs(i - k) <= M->window) ? zero : mask;
    }
    buf->scale = io->scale, buf->offset = io->offset, buf->valid = 1;
}

// ---- the API ----

int wb_htp_open(const wb_htp_config *cfg, wb_htp **out, char *err, size_t errlen) {
    *out = NULL;
    wb_htp *h = calloc(1, sizeof *h);
    if (!h) {
        if (errlen) snprintf(err, errlen, "out of memory");
        return WB_HTP_E_MEMORY;
    }
    h->shared_spill = cfg->shared_spill;
    int rc = load_manifest(h, cfg->manifest);
    const Manifest *M = &h->M;
    if (!rc) rc = map_file(h, cfg->emb, &h->emb_map, &h->emb_size);
    if (!rc && h->emb_size != (size_t)M->vocab * M->hidden * 4)
        rc = fail(h, WB_HTP_E_MODEL, "%s: %zu bytes, expected %d x %d floats", cfg->emb, h->emb_size, M->vocab, M->hidden);
    if (!rc) rc = map_file(h, cfg->norms, &h->norms_map, &h->norms_size);
    if (!rc && h->norms_size != (size_t)(1 + 2 * M->layers) * M->hidden * 4)
        rc = fail(h, WB_HTP_E_MODEL, "%s: unexpected size", cfg->norms);
    if (!rc) {
        const int max_t = M->buckets[M->nbuckets - 1];
        if (max_t <= 0 || max_t > MAXT) {
            rc = fail(h, WB_HTP_E_MODEL, "bucket size %d out of range", max_t);
        } else {
            h->emb = h->emb_map, h->norms = h->norms_map;
            h->h = malloc((size_t)max_t * (size_t)M->hidden * sizeof(float));
            if (!h->h) rc = fail(h, WB_HTP_E_MEMORY, "out of memory");
        }
    }
    if (!rc) rc = open_qnn(h, cfg);
    if (rc) {
        if (errlen) snprintf(err, errlen, "%s", h->err);
        wb_htp_close(h);
        return rc;
    }
    *out = h;
    return WB_HTP_OK;
}

const char *wb_htp_build_id(const wb_htp *h) { return h->build_id ? h->build_id : ""; }

void wb_htp_api_version(const wb_htp *h, uint32_t version[3]) { memcpy(version, h->api, sizeof h->api); }

int wb_htp_arch(const wb_htp *h) { return h->arch; }

int wb_htp_hidden(const wb_htp *h) { return h->M.hidden; }

int wb_htp_bucket_for(const wb_htp *h, int n) {
    for (int k = 0; k < h->M.nbuckets; k++)
        if (n <= h->M.buckets[k]) return h->M.buckets[k];
    return 0;
}

const char *wb_htp_error(const wb_htp *h) { return h->err; }

int wb_htp_encode(wb_htp *h, const int64_t *ids, int n, float *out, wb_htp_times *times) {
    const Manifest *M = &h->M;
    const int d = M->hidden;
    if (n <= 0) return fail(h, WB_HTP_E_INPUT, "no tokens");
    int k = 0;
    while (k < M->nbuckets - 1 && n > M->buckets[k]) k++;
    if (n > M->buckets[k]) return fail(h, WB_HTP_E_INPUT, "%d tokens, more than the largest bucket", n);
    Bucket *b = &h->b[k];
    if (!b->resident) return fail(h, WB_HTP_E_STATE, "%d tokens need bucket %d, which is not resident", n, M->buckets[k]);
    const int T = b->T;
    float *hs = h->h;
    const float *norms = h->norms;
    double ts = now_ms(), tc = 0, ta = 0, tm = 0;

    for (int t = 0; t < T; t++) {
        int64_t id = t < n ? ids[t] : M->pad_id;
        if (id < 0 || id >= M->vocab) return fail(h, WB_HTP_E_INPUT, "token id %lld out of range", (long long)id);
        memcpy(hs + (size_t)t * d, h->emb + (size_t)id * d, d * sizeof(float));
    }
    norm_inplace(M, hs, norms, T);
    for (int j = 0; j < b->nctx; j++) b->c[j].buf[BKB].valid = b->c[j].buf[BLB].valid = 0;
    double t_embed = now_ms() - ts;

    double c0 = now_ms();  // layer 0's attention input
    cpu_step(M, hs, T, NULL, 0, M->attn_norm[0] ? norms + d : NULL, io_named(b->attn[0], 1, "x"), b->actx[0]->buf[BX].data);
    tc += now_ms() - c0;
    for (int i = 0; i < M->layers; i++) {
        Graph *g = b->attn[i];
        IO *bias = io_named(g, 1, M->local[i] ? "local_bias" : "key_bias"), *o = io_named(g, 0, "o");
        c0 = now_ms();
        fill_bias(M, M->local[i] ? &b->actx[i]->buf[BLB] : &b->actx[i]->buf[BKB], bias, T, n, M->local[i]);
        Qnn_Tensor_t ins[2], outs[2];
        for (uint32_t j = 0; j < g->nin; j++) ins[j] = g->in[j].t;
        outs[0] = o->t;
        double c1 = now_ms();
        TRY(qcheck(h, h->qnn->graphExecute(g->h, ins, g->nin, outs, 1, NULL, NULL), g->name));
        double c2 = now_ms();

        Graph *gm = b->mlp[i];
        IO *m = io_named(gm, 1, "m"), *mo = io_named(gm, 0, "mo"), *mm = io_named(gm, 0, "mo_massive");
        double c3 = now_ms();
        Add add_o = {b->actx[i]->buf[BO].data, d, NULL, o};
        cpu_step(M, hs, T, &add_o, 1, norms + (size_t)(2 + 2 * i) * d, m, b->mctx[i]->buf[BX].data);
        ins[0] = m->t;
        outs[0] = mo->t;
        if (mm) outs[1] = mm->t;
        double c4 = now_ms();
        TRY(qcheck(h, h->qnn->graphExecute(gm->h, ins, 1, outs, mm ? 2 : 1, NULL, NULL), gm->name));
        double c5 = now_ms();

        double c6 = now_ms();
        Buf *mb = b->mctx[i]->buf;
        Add adds[2] = {{mb[BO].data, d, NULL, mo}, {0}};
        if (mm) adds[0] = (Add){mb[BOMAIN].data, M->nmain, M->main_idx, mo}, adds[1] = (Add){mb[BOMASSIVE].data, M->nmassive, M->massive, mm};
        uint16_t *xnext = i + 1 < M->layers ? b->actx[i + 1]->buf[BX].data : NULL;
        const float *wn = i + 1 < M->layers && M->attn_norm[i + 1] ? norms + (size_t)(1 + 2 * (i + 1)) * d : NULL;
        IO *xn = i + 1 < M->layers ? io_named(b->attn[i + 1], 1, "x") : NULL;
        // one pass: add this layer's MLP output, then quantise the next layer's attention input
        cpu_step(M, hs, T, adds, mm ? 2 : 1, wn, xn, xnext);
        double c7 = now_ms();
        tc += (c1 - c0) + (c4 - c3) + (c7 - c6);
        ta += c2 - c1, tm += c5 - c4;
    }
    memcpy(out, hs, (size_t)n * d * sizeof(float));
    if (times) times->embed_ms = t_embed, times->htp_ms = ta + tm, times->cpu_ms = tc;
    return WB_HTP_OK;
}

void wb_htp_close(wb_htp *h) {
    if (!h) return;
    if (h->qnn) {
        wb_htp_unload(h);
        if (h->voted) wb_htp_vote(h, 0);
        if (h->device) h->qnn->deviceFree(h->device);
        if (h->backend) h->qnn->backendFree(h->backend);
        if (h->log && h->qnn->logFree) h->qnn->logFree(h->log);
    }
    if (h->emb_map) munmap(h->emb_map, h->emb_size);
    if (h->norms_map) munmap(h->norms_map, h->norms_size);
    free(h->h);
    free(h);
}
