// The C core of `en-speaker-ranker-v1-gpu`: v3's encoder on the Adreno GPU through QNN's GPU backend, in-process.
//
// The model is one DLC holding one graph per bucket (`encoder_T<T>`: input_ids int32 [1, T], key_bias float32
// [1, 1, 1, T]; output `hidden` float32 [1, T, hidden], the residual stream before the final norm, which heads.onnx
// applies). QNN's System library composes the DLC's graphs into a GPU context at the precision asked (fp16 for this
// profile), and the GPU builds its kernels when the graphs are finalized. With a kernel directory, QNN keeps the built
// kernels there when the context is freed and reads them back the next time.
//
// This header is Cast's own API: no QNN type appears in it. The implementation is compiled against QAIRT's headers at
// build time (Cargo feature `gpu`); QAIRT's libraries are dlopened at run time from the paths given. Nothing here
// prints, exits or unloads a library; every failure returns a code, and the message is in wb_gpu_error().
#ifndef WB_GPU_BRIDGE_H
#define WB_GPU_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    WB_GPU_OK = 0,
    WB_GPU_E_LIBRARY = 1,      // a library could not be loaded, or lacks the expected symbols
    WB_GPU_E_UNSUPPORTED = 2,  // no QNN 2.x interface, a System library without QnnSystemDlc, or no usable GPU
    WB_GPU_E_MODEL = 3,        // the DLC or its graphs are not what the bridge expects
    WB_GPU_E_MEMORY = 4,       // an allocation failed: host memory, or the GPU refused one
    WB_GPU_E_QNN = 5,          // any other QNN error
    WB_GPU_E_STATE = 6,        // out of order: a model is already loaded, or none is
    WB_GPU_E_INPUT = 7,        // a bucket the model does not hold, or buffers of the wrong size
};

// QnnGpu_Precision_t's modes; WB_GPU_STORED computes in the DLC's own data types (QNN_GPU_PRECISION_USER_PROVIDED).
enum { WB_GPU_FP32 = 0, WB_GPU_FP16 = 1, WB_GPU_HYBRID = 2, WB_GPU_STORED = 3 };

typedef struct wb_gpu wb_gpu;

typedef struct {
    const char *qnn_gpu;     // libQnnGpu.so
    const char *qnn_system;  // libQnnSystem.so (QNN System API 1.4 or later, for QnnSystemDlc)
    const char *kernel_dir;  // an existing folder for QNN's GPU kernel repository; NULL: kernels are not kept
} wb_gpu_config;

// Opens QNN's GPU backend (and its device, when the backend offers one). The message of a failure goes to err
// (errlen bytes), as there is no handle yet.
int wb_gpu_open(const wb_gpu_config *cfg, wb_gpu **out, char *err, size_t errlen);

// The backend's build id (QnnBackend_getBuildId), "" if it has none.
const char *wb_gpu_build_id(const wb_gpu *h);
// The QNN core API version of the GPU library's interface, and the System API version of the System library.
void wb_gpu_api_version(const wb_gpu *h, uint32_t version[3]);
void wb_gpu_system_api_version(const wb_gpu *h, uint32_t version[3]);
// The Adreno tier the backend reports for the primary GPU (QnnGpuDevice_DeviceInfoExtensionV1_t), "" if none.
const char *wb_gpu_adreno_tier(const wb_gpu *h);

// Composes every graph of the DLC at `dlc` into one new GPU context at `precision` (WB_GPU_FP16, ...) with QNN's high
// performance hint, and finalizes them, which builds the GPU kernels. The DLC must hold exactly the graphs
// encoder_T<T> for the `nbuckets` buckets given, ascending, each with the expected inputs and output of `hidden`
// floats per token. ms (may be NULL) receives the time spent. Nothing may be loaded.
int wb_gpu_load(wb_gpu *h, const char *dlc, const int *buckets, int nbuckets, int hidden, int precision, double *ms);
// 1 when a model is loaded.
int wb_gpu_loaded(const wb_gpu *h);
// Frees the context (QNN writes the kernel repository then, when a kernel directory was given).
void wb_gpu_unload(wb_gpu *h);

// The smallest loaded bucket holding n tokens, 0 if none does.
int wb_gpu_bucket_for(const wb_gpu *h, int n);

// Runs bucket T's graph: ids, T int32 token ids (padded); bias, T floats (0 on tokens, the mask on padding); writes
// out, T x hidden floats. ms (may be NULL) receives the time of QnnGraph_execute.
int wb_gpu_execute(wb_gpu *h, int T, const int32_t *ids, const float *bias, float *out, double *ms);

// The last failure's message.
const char *wb_gpu_error(const wb_gpu *h);

// Unloads, frees the device and backend. QNN's libraries stay loaded: they are never dlclosed.
void wb_gpu_close(wb_gpu *h);

#ifdef __cplusplus
}
#endif

#endif
