#ifndef WHISPERBOOK_CAST_H
#define WHISPERBOOK_CAST_H
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed NUL-terminated UTF-8 inputs. Allocated NDJSON output; NULL for
 * malformed arguments/JSON or store initialization failure. Semantic failures
 * are typed failed events. The caller must free exactly once with wb_cast_free. */
char *wb_cast_call(const char *store_path, const char *invocation_json);
void wb_cast_free(char *value);
/* Releases the process-warm model after any active call completes. */
void wb_cast_unload_model(void);
/* Fills this process's caches for a coming cast.reconcile and writes nothing.
 * request_json is {"operation_id":"cast.reconcile","payload":{...}}. Allocated
 * JSON answer, {"ok":true,...} or {"ok":false,"error":{...}}, to free with
 * wb_cast_free; NULL only for a NULL or non-UTF-8 argument. */
char *wb_cast_warm(const char *store_path, const char *request_json);
/* Times one of the quick estimate's probes (a one-layer slice of the English
 * speaker ranker) on the CPU or, in a build with the GPU path, the GPU; reads
 * no store and writes nothing. request_json is {"path":"cpu"|"gpu","graph":
 * "<absolute path>","seed":n,...}. Allocated JSON answer, {"ok":true,...} or
 * {"ok":false,"error":{...}}, to free with wb_cast_free; NULL only for a NULL
 * or non-UTF-8 argument. */
char *wb_cast_probe(const char *request_json);
#ifdef __cplusplus
}
#endif
#endif
