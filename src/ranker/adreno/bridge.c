// The C core of `en-speaker-ranker-v1-gpu` (bridge.h has the API and the design).
//
// Measured first with QAIRT 2.52's qnn-net-run (whisperbook-speaker-model's bench/gpu/): the same graphs, the GPU
// backend in fp16 with the high performance hint. This core makes the calls qnn-net-run makes for a DLC, in-process:
//   QnnSystemDlc_createFromFile, QnnContext_create (perf hint, kernel repository), QnnSystemDlc_composeGraphs with
//   each graph's precision, QnnGraph_finalize, then QnnGraph_execute per scene with the client's buffers.
// QNN's interfaces are taken by pointer, for any 2.x minor version (the System library needs QnnSystemDlc, System API
// 1.4, QAIRT 2.33), as the HTP bridge does.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <arm_neon.h>

// QnnInterface.h first: it defines QnnCommon.h's UNNAMED, which the GPU headers' anonymous unions need.
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "GPU/QnnGpuContext.h"
#include "GPU/QnnGpuDevice.h"
#include "GPU/QnnGpuGraph.h"

#include "bridge.h"

#define MAXB 4

typedef struct {
    char name[96];
    Qnn_Tensor_t t;
    uint32_t dims[4], rank;
    Qnn_DataType_t type;
    size_t count;
} IO;

typedef struct {
    int T;
    char name[64];
    Qnn_GraphHandle_t g;
    uint32_t nin;
    IO in[2];  // in the graph's order
    int ids, bias;  // which of in[] is input_ids and key_bias
    IO out;
} Graph;

struct wb_gpu {
    const QnnInterface_t *provider;  // the GPU library's own provider: composeGraphs takes it by value
    const QNN_INTERFACE_VER_TYPE *qnn;
    const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys;
    uint32_t api[3], sys_api[3];
    Qnn_LogHandle_t log;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
    const char *build_id;
    char tier[64];
    char kernel_dir[512];
    Qnn_ContextHandle_t ctx;
    int nbuckets, hidden;
    Graph b[MAXB];
    __fp16 *half, *half_bias;  // fp16 staging for a graph whose hidden or key_bias is fp16: [largest bucket x hidden], [largest bucket]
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

static int fail(wb_gpu *h, int code, const char *fmt, ...) {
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

static int qcheck(wb_gpu *h, Qnn_ErrorHandle_t e, const char *what) {
    if (e == QNN_SUCCESS) return WB_GPU_OK;
    unsigned code = (unsigned)QNN_GET_ERROR_CODE(e);
    int rc = code == QNN_COMMON_ERROR_MEM_ALLOC ? WB_GPU_E_MEMORY : WB_GPU_E_QNN;
    rc = fail(h, rc, "%s: QNN error %u%s%s", what, code, qnn_said[0] ? ": " : "", qnn_said);
    qnn_said[0] = 0;
    return rc;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// ---- QNN ----

static int open_lib(wb_gpu *h, const char *path, void **lib) {
    *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!*lib) return fail(h, WB_GPU_E_LIBRARY, "cannot load %s: %s", path, dlerror());
    return WB_GPU_OK;
}

// The Adreno tier the backend reports for its first hardware device, if any.
static void read_tier(wb_gpu *h) {
    h->tier[0] = 0;
    if (!h->qnn->deviceGetPlatformInfo || !h->qnn->deviceFreePlatformInfo) return;
    const QnnDevice_PlatformInfo_t *pi = NULL;
    if (h->qnn->deviceGetPlatformInfo(h->log, &pi) != QNN_SUCCESS || !pi) return;
    if (pi->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1 && pi->v1.numHwDevices > 0 && pi->v1.hwDevices) {
        const QnnDevice_HardwareDeviceInfo_t *d = &pi->v1.hwDevices[0];
        if (d->version == QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1 && d->v1.deviceInfoExtension) {
            const QnnGpuDevice_DeviceInfoExtension_t *x =
                (const QnnGpuDevice_DeviceInfoExtension_t *)d->v1.deviceInfoExtension;
            if (x->option == QNN_GPU_DEVICE_INFO_EXTENSION_V1 && x->deviceInfoV1.adrenoTier)
                snprintf(h->tier, sizeof h->tier, "%s", x->deviceInfoV1.adrenoTier);
        }
    }
    h->qnn->deviceFreePlatformInfo(h->log, pi);
}

static int open_qnn(wb_gpu *h, const wb_gpu_config *cfg) {
    void *lib, *sys;
    TRY(open_lib(h, cfg->qnn_gpu, &lib));
    TRY(open_lib(h, cfg->qnn_system, &sys));
    Qnn_ErrorHandle_t (*providers)(const QnnInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnInterface_t ***, uint32_t *))dlsym(lib, "QnnInterface_getProviders");
    Qnn_ErrorHandle_t (*sys_providers)(const QnnSystemInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnSystemInterface_t ***, uint32_t *))dlsym(sys, "QnnSystemInterface_getProviders");
    if (!providers || !sys_providers) return fail(h, WB_GPU_E_LIBRARY, "QNN libraries without their interface providers");
    const QnnInterface_t **p = NULL;
    const QnnSystemInterface_t **sp = NULL;
    uint32_t n = 0;
    TRY(qcheck(h, providers(&p, &n), "QnnInterface_getProviders"));
    for (uint32_t i = 0; i < n && !h->qnn; i++)
        if (p[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) {
            h->provider = p[i];
            h->qnn = &p[i]->QNN_INTERFACE_VER_NAME;
            h->api[0] = p[i]->apiVersion.coreApiVersion.major;
            h->api[1] = p[i]->apiVersion.coreApiVersion.minor;
            h->api[2] = p[i]->apiVersion.coreApiVersion.patch;
        }
    if (!h->qnn) return fail(h, WB_GPU_E_UNSUPPORTED, "%s has no QNN %d.x interface", cfg->qnn_gpu, QNN_API_VERSION_MAJOR);
    TRY(qcheck(h, sys_providers(&sp, &n), "QnnSystemInterface_getProviders"));
    for (uint32_t i = 0; i < n && !h->qsys; i++)
        if (sp[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR && sp[i]->systemApiVersion.minor >= 4) {
            h->qsys = &sp[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
            h->sys_api[0] = sp[i]->systemApiVersion.major;
            h->sys_api[1] = sp[i]->systemApiVersion.minor;
            h->sys_api[2] = sp[i]->systemApiVersion.patch;
        }
    if (!h->qsys)
        return fail(h, WB_GPU_E_UNSUPPORTED, "%s has no QNN System %d.x interface with QnnSystemDlc (1.4 or later)",
                    cfg->qnn_system, QNN_SYSTEM_API_VERSION_MAJOR);
    const QNN_INTERFACE_VER_TYPE *q = h->qnn;
    if (!q->backendCreate || !q->contextCreate || !q->graphRetrieve || !q->graphFinalize || !q->graphExecute ||
        !q->contextFree || !q->backendFree || !h->qsys->systemDlcCreateFromFile || !h->qsys->systemDlcComposeGraphs ||
        !h->qsys->systemDlcFree)
        return fail(h, WB_GPU_E_UNSUPPORTED, "the QNN %u.%u interface lacks a function this bridge calls", h->api[0], h->api[1]);
    if (q->logCreate && q->logCreate(qnn_log, QNN_LOG_LEVEL_ERROR, &h->log) != QNN_SUCCESS) h->log = NULL;
    TRY(qcheck(h, q->backendCreate(h->log, NULL, &h->backend), "backendCreate"));
    // The GPU backend's device is optional: without one, contexts are created on the default device.
    if (q->deviceCreate && q->deviceCreate(h->log, NULL, &h->device) != QNN_SUCCESS) {
        h->device = NULL;
        qnn_said[0] = 0;
    }
    if (!q->backendGetBuildId || q->backendGetBuildId(&h->build_id) != QNN_SUCCESS || !h->build_id) h->build_id = "";
    read_tier(h);
    return WB_GPU_OK;
}

// ---- the model ----

static int own_tensor(wb_gpu *h, IO *io, const Qnn_Tensor_t *src, const char *where) {
    const char *name;
    uint32_t rank;
    const uint32_t *dims;
    io->t = *src;
    if (src->version == QNN_TENSOR_VERSION_1) {
        name = src->v1.name, io->type = src->v1.dataType, rank = src->v1.rank, dims = src->v1.dimensions;
    } else if (src->version == QNN_TENSOR_VERSION_2) {
        name = src->v2.name, io->type = src->v2.dataType, rank = src->v2.rank, dims = src->v2.dimensions;
    } else {
        return fail(h, WB_GPU_E_MODEL, "%s: tensor version %u", where, (unsigned)src->version);
    }
    snprintf(io->name, sizeof io->name, "%s", name ? name : "");
    if (rank > 4 || (rank && !dims)) return fail(h, WB_GPU_E_MODEL, "%s tensor %s: rank %u", where, io->name, rank);
    io->rank = rank;
    io->count = 1;
    for (uint32_t d = 0; d < rank; d++) io->dims[d] = dims[d], io->count *= dims[d];
    if (io->t.version == QNN_TENSOR_VERSION_1) {
        io->t.v1.name = io->name;
        io->t.v1.dimensions = io->dims;
        io->t.v1.memType = QNN_TENSORMEMTYPE_RAW;
        io->t.v1.clientBuf = (Qnn_ClientBuffer_t)QNN_CLIENT_BUFFER_INIT;
    } else {
        io->t.v2.name = io->name;
        io->t.v2.dimensions = io->dims;
        io->t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        io->t.v2.clientBuf = (Qnn_ClientBuffer_t)QNN_CLIENT_BUFFER_INIT;
        io->t.v2.isDynamicDimensions = NULL;
        io->t.v2.sparseParams = (Qnn_SparseParams_t)QNN_SPARSE_PARAMS_INIT;
    }
    return WB_GPU_OK;
}

static void point(IO *io, Qnn_Tensor_t *t, void *data, size_t bytes) {
    *t = io->t;
    Qnn_ClientBuffer_t b = {data, (uint32_t)bytes};
    if (t->version == QNN_TENSOR_VERSION_1) t->v1.clientBuf = b;
    else t->v2.clientBuf = b;
}

// One composed graph: its bucket from the name, and its two inputs and output checked against the expected shapes.
static int take_graph(wb_gpu *h, const QnnSystemContext_GraphInfo_t *gi, const int *buckets, int nbuckets) {
    if (gi->version != QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1)
        return fail(h, WB_GPU_E_MODEL, "graph info version %u", (unsigned)gi->version);
    const char *name = gi->graphInfoV1.graphName ? gi->graphInfoV1.graphName : "";
    int T = 0, k = -1;
    char tail;
    if (sscanf(name, "encoder_T%d%c", &T, &tail) != 1) return fail(h, WB_GPU_E_MODEL, "unexpected graph %s", name);
    for (int i = 0; i < nbuckets; i++)
        if (buckets[i] == T) k = i;
    if (k < 0) return fail(h, WB_GPU_E_MODEL, "graph %s: bucket %d was not asked for", name, T);
    Graph *g = &h->b[k];
    if (g->T) return fail(h, WB_GPU_E_MODEL, "graph %s appears twice", name);
    g->T = T;
    snprintf(g->name, sizeof g->name, "%s", name);
    if (gi->graphInfoV1.numGraphInputs != 2 || gi->graphInfoV1.numGraphOutputs != 1)
        return fail(h, WB_GPU_E_MODEL, "graph %s: %u inputs, %u outputs", name, gi->graphInfoV1.numGraphInputs,
                    gi->graphInfoV1.numGraphOutputs);
    g->nin = 2;
    g->ids = g->bias = -1;
    for (uint32_t i = 0; i < 2; i++) {
        TRY(own_tensor(h, &g->in[i], &gi->graphInfoV1.graphInputs[i], name));
        if (!strcmp(g->in[i].name, "input_ids")) g->ids = (int)i;
        else if (!strcmp(g->in[i].name, "key_bias")) g->bias = (int)i;
    }
    TRY(own_tensor(h, &g->out, &gi->graphInfoV1.graphOutputs[0], name));
    if (g->ids < 0 || g->bias < 0 || strcmp(g->out.name, "hidden"))
        return fail(h, WB_GPU_E_MODEL, "graph %s: inputs or output not named input_ids, key_bias, hidden", name);
    const IO *ids = &g->in[g->ids], *bias = &g->in[g->bias];
    if (ids->type != QNN_DATATYPE_INT_32 || ids->count != (size_t)T)
        return fail(h, WB_GPU_E_MODEL, "graph %s: input_ids is not int32 x %d", name, T);
    // key_bias and hidden are float32, or float16 in a DLC converted without --preserve_io_datatype (the GPU refuses
    // the float32-to-float16 Convert that flag puts on key_bias); the bridge converts float16 on the CPU.
    if ((bias->type != QNN_DATATYPE_FLOAT_32 && bias->type != QNN_DATATYPE_FLOAT_16) || bias->count != (size_t)T)
        return fail(h, WB_GPU_E_MODEL, "graph %s: key_bias is not float32 or float16 x %d", name, T);
    if ((g->out.type != QNN_DATATYPE_FLOAT_32 && g->out.type != QNN_DATATYPE_FLOAT_16) ||
        g->out.count != (size_t)T * h->hidden)
        return fail(h, WB_GPU_E_MODEL, "graph %s: hidden is not float32 or float16 x %d x %d", name, T, h->hidden);
    return WB_GPU_OK;
}

static void free_graph_infos(QnnSystemContext_GraphInfo_t *gs, uint32_t n) {
    // As QAIRT's sample app: the System library allocates these with malloc and leaves them to the caller.
    if (!gs) return;
    for (uint32_t i = 0; i < n; i++)
        if (gs[i].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
            free((void *)gs[i].graphInfoV1.graphName);
            free(gs[i].graphInfoV1.graphInputs);
            free(gs[i].graphInfoV1.graphOutputs);
        }
    free(gs);
}

static int compose(wb_gpu *h, QnnSystemDlc_Handle_t dlc, const int *buckets, int nbuckets, int precision) {
    QnnGpuGraph_CustomConfig_t gc = QNN_GPU_GRAPH_CUSTOM_CONFIG_INIT;
    gc.precision = precision == WB_GPU_FP32     ? QNN_GPU_PRECISION_FP32
                   : precision == WB_GPU_HYBRID ? QNN_GPU_PRECISION_HYBRID
                   : precision == WB_GPU_STORED ? QNN_GPU_PRECISION_USER_PROVIDED
                                                : QNN_GPU_PRECISION_FP16;
    QnnGraph_Config_t gcfg = QNN_GRAPH_CONFIG_INIT;
    gcfg.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    gcfg.customConfig = &gc;
    const QnnGraph_Config_t *gcfgs[] = {&gcfg, NULL};
    char names[MAXB][64];
    QnnSystemDlc_GraphConfigInfo_t info[MAXB];
    const QnnSystemDlc_GraphConfigInfo_t *infos[MAXB];
    for (int k = 0; k < nbuckets; k++) {
        snprintf(names[k], sizeof names[k], "encoder_T%d", buckets[k]);
        memset(&info[k], 0, sizeof info[k]);
        info[k].version = QNN_SYSTEM_DLC_GRAPH_CONFIG_INFO_VERSION_1;
        info[k].v1.graphName = names[k];
        info[k].v1.graphConfigs = gcfgs;
        info[k].v1.numConfigs = 1;
        infos[k] = &info[k];
    }
    QnnSystemContext_GraphInfo_t *gs = NULL;
    uint32_t n = 0;
    int rc = qcheck(h, h->qsys->systemDlcComposeGraphs(dlc, infos, (uint32_t)nbuckets, h->backend, h->ctx, *h->provider,
                                                        QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, &gs, &n),
                    "QnnSystemDlc_composeGraphs");
    if (!rc && n != (uint32_t)nbuckets)
        rc = fail(h, WB_GPU_E_MODEL, "the DLC holds %u graphs, expected %d", n, nbuckets);
    for (uint32_t i = 0; !rc && i < n; i++) rc = take_graph(h, &gs[i], buckets, nbuckets);
    free_graph_infos(gs, n);
    for (int k = 0; !rc && k < nbuckets; k++) {
        Graph *g = &h->b[k];
        rc = qcheck(h, h->qnn->graphRetrieve(h->ctx, g->name, &g->g), g->name);
        if (!rc) rc = qcheck(h, h->qnn->graphFinalize(g->g, NULL, NULL), g->name);
    }
    return rc;
}

int wb_gpu_load(wb_gpu *h, const char *dlc, const int *buckets, int nbuckets, int hidden, int precision, double *ms) {
    if (h->ctx) return fail(h, WB_GPU_E_STATE, "a model is already loaded");
    if (nbuckets < 1 || nbuckets > MAXB) return fail(h, WB_GPU_E_INPUT, "%d buckets", nbuckets);
    for (int k = 0; k < nbuckets; k++)
        if (buckets[k] <= 0 || buckets[k] > 16384 || (k && buckets[k] <= buckets[k - 1]))
            return fail(h, WB_GPU_E_INPUT, "buckets not ascending or out of range");
    if (hidden <= 0 || hidden > 8192) return fail(h, WB_GPU_E_INPUT, "hidden size %d", hidden);
    if (precision < WB_GPU_FP32 || precision > WB_GPU_STORED)
        return fail(h, WB_GPU_E_INPUT, "precision %d", precision);
    double t0 = now_ms();
    memset(h->b, 0, sizeof h->b);
    h->nbuckets = nbuckets;
    h->hidden = hidden;

    QnnGpuContext_CustomConfig_t perf, repo;
    memset(&perf, 0, sizeof perf);
    memset(&repo, 0, sizeof repo);
    perf.option = QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT;
    perf.perfHint = QNN_GPU_CONTEXT_PERF_HINT_HIGH;
    repo.option = QNN_GPU_CONTEXT_CONFIG_OPTION_KERNEL_REPO_DIR;
    repo.kernelRepoDir = h->kernel_dir;
    QnnContext_Config_t c1 = QNN_CONTEXT_CONFIG_INIT, c2 = QNN_CONTEXT_CONFIG_INIT;
    c1.option = c2.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    c1.customConfig = &perf;
    c2.customConfig = &repo;
    const QnnContext_Config_t *cfgs[] = {&c1, h->kernel_dir[0] ? &c2 : NULL, NULL};
    TRY(qcheck(h, h->qnn->contextCreate(h->backend, h->device, cfgs, &h->ctx), "contextCreate"));

    QnnSystemDlc_Handle_t d = NULL;
    int rc = qcheck(h, h->qsys->systemDlcCreateFromFile(NULL, dlc, &d), dlc);
    if (!rc) rc = compose(h, d, buckets, nbuckets, precision);
    if (d) h->qsys->systemDlcFree(d);  // after finalize: static tensors are read until then
    if (!rc) {
        const size_t most = (size_t)buckets[nbuckets - 1];
        h->half = malloc((most * hidden + most) * sizeof(__fp16));
        if (!h->half) rc = fail(h, WB_GPU_E_MEMORY, "out of memory");
        else h->half_bias = h->half + most * hidden;
    }
    if (rc) {
        char keep[sizeof h->err];
        memcpy(keep, h->err, sizeof keep);
        wb_gpu_unload(h);
        memcpy(h->err, keep, sizeof keep);
        return rc;
    }
    if (ms) *ms = now_ms() - t0;
    return WB_GPU_OK;
}

int wb_gpu_loaded(const wb_gpu *h) { return h->ctx != NULL; }

void wb_gpu_unload(wb_gpu *h) {
    if (h->ctx) h->qnn->contextFree(h->ctx, NULL);
    h->ctx = NULL;
    free(h->half);
    h->half = h->half_bias = NULL;
    memset(h->b, 0, sizeof h->b);
    h->nbuckets = 0;
}

int wb_gpu_bucket_for(const wb_gpu *h, int n) {
    if (!h->ctx) return 0;
    for (int k = 0; k < h->nbuckets; k++)
        if (n <= h->b[k].T) return h->b[k].T;
    return 0;
}

static void to_half(const float *x, __fp16 *y, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1_f16(y + i, vcvt_f16_f32(vld1q_f32(x + i)));
    for (; i < n; i++) y[i] = (__fp16)x[i];
}

static void to_single(const __fp16 *x, float *y, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vcvt_f32_f16(vld1_f16(x + i)));
    for (; i < n; i++) y[i] = (float)x[i];
}

int wb_gpu_execute(wb_gpu *h, int T, const int32_t *ids, const float *bias, float *out, double *ms) {
    if (!h->ctx) return fail(h, WB_GPU_E_STATE, "no model is loaded");
    Graph *g = NULL;
    for (int k = 0; k < h->nbuckets; k++)
        if (h->b[k].T == T) g = &h->b[k];
    if (!g) return fail(h, WB_GPU_E_INPUT, "bucket %d is not loaded", T);
    const size_t n = (size_t)T * h->hidden;
    const int half_bias = g->in[g->bias].type == QNN_DATATYPE_FLOAT_16, half_out = g->out.type == QNN_DATATYPE_FLOAT_16;
    __fp16 *hb = h->half_bias;
    if (half_bias) to_half(bias, hb, T);
    Qnn_Tensor_t ins[2], outs[1];
    point(&g->in[g->ids], &ins[g->ids], (void *)ids, (size_t)T * sizeof(int32_t));
    if (half_bias) point(&g->in[g->bias], &ins[g->bias], hb, (size_t)T * sizeof(__fp16));
    else point(&g->in[g->bias], &ins[g->bias], (void *)bias, (size_t)T * sizeof(float));
    if (half_out) point(&g->out, &outs[0], h->half, n * sizeof(__fp16));
    else point(&g->out, &outs[0], out, n * sizeof(float));
    double t0 = now_ms();
    TRY(qcheck(h, h->qnn->graphExecute(g->g, ins, g->nin, outs, 1, NULL, NULL), g->name));
    if (ms) *ms = now_ms() - t0;
    if (half_out) to_single(h->half, out, n);
    return WB_GPU_OK;
}

// ---- the API ----

int wb_gpu_open(const wb_gpu_config *cfg, wb_gpu **out, char *err, size_t errlen) {
    *out = NULL;
    wb_gpu *h = calloc(1, sizeof *h);
    if (!h) {
        if (errlen) snprintf(err, errlen, "out of memory");
        return WB_GPU_E_MEMORY;
    }
    int rc = WB_GPU_OK;
    if (cfg->kernel_dir && strlen(cfg->kernel_dir) >= sizeof h->kernel_dir)
        rc = fail(h, WB_GPU_E_INPUT, "kernel directory path too long");
    else if (cfg->kernel_dir)
        snprintf(h->kernel_dir, sizeof h->kernel_dir, "%s", cfg->kernel_dir);
    if (!rc) rc = open_qnn(h, cfg);
    if (rc) {
        if (errlen) snprintf(err, errlen, "%s", h->err);
        wb_gpu_close(h);
        return rc;
    }
    *out = h;
    return WB_GPU_OK;
}

const char *wb_gpu_build_id(const wb_gpu *h) { return h->build_id ? h->build_id : ""; }

void wb_gpu_api_version(const wb_gpu *h, uint32_t version[3]) { memcpy(version, h->api, sizeof h->api); }

void wb_gpu_system_api_version(const wb_gpu *h, uint32_t version[3]) { memcpy(version, h->sys_api, sizeof h->sys_api); }

const char *wb_gpu_adreno_tier(const wb_gpu *h) { return h->tier; }

const char *wb_gpu_error(const wb_gpu *h) { return h->err; }

void wb_gpu_close(wb_gpu *h) {
    if (!h) return;
    if (h->qnn) {
        wb_gpu_unload(h);
        if (h->device && h->qnn->deviceFree) h->qnn->deviceFree(h->device);
        if (h->backend) h->qnn->backendFree(h->backend);
        if (h->log && h->qnn->logFree) h->qnn->logFree(h->log);
    }
    free(h);
}
