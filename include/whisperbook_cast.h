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
#ifdef __cplusplus
}
#endif
#endif
