#ifndef WHISPERBOOK_CAST_H
#define WHISPERBOOK_CAST_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Uniform Contracts v2.0 C ABI (ADR 0023).
 *
 * All string arguments and return values are NUL-terminated UTF-8.
 * Every returned pointer is library-allocated and must be freed exactly once
 * with `wb_cast_free`.
 *
 * `wb_cast_call` and `wb_cast_call_with_events` return a JSON array of
 * Contracts v2.0 Event objects ending with a terminal event (`completed`,
 * `failed`, or `cancelled`), even on pre-execution parse failures or panics.
 */

typedef void (*wb_cast_event_cb)(const char *event_json, void *user_data);
typedef bool (*wb_cast_cancel_cb)(void *user_data);

char *wb_cast_describe(void);

char *wb_cast_call(const char *invocation_json, const char *store_path);

char *wb_cast_call_with_events(
    const char *invocation_json,
    const char *store_path,
    wb_cast_event_cb event_cb,
    wb_cast_cancel_cb cancel_cb,
    void *user_data);

void wb_cast_free(char *value);

/* Releases process-warm models after any active call completes. */
void wb_cast_unload_model(void);

/* Pre-warms process caches for a coming cast.reconcile; writes nothing. */
char *wb_cast_warm(const char *store_path, const char *request_json);

/* Times one hardware calibration probe on CPU or (under feature `gpu`) GPU. */
char *wb_cast_probe(const char *request_json);

#ifdef __cplusplus
}
#endif

#endif
