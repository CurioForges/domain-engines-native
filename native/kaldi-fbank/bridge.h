#ifndef ATELIER_BEATS_FBANK_H
#define ATELIER_BEATS_FBANK_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && defined(ATELIER_FBANK_EXPORT)
#define ATELIER_FBANK_API __declspec(dllexport)
#else
#define ATELIER_FBANK_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct atelier_fbank_result {
    float *data;
    size_t frames;
    size_t bins;
} atelier_fbank_result;
/* Input: 16kHz mono float PCM in original int16 scale. Output: owned native
 * 128-bin log filterbanks; release with atelier_fbank_release. */
ATELIER_FBANK_API int32_t atelier_fbank_extract(const float *samples, size_t count, atelier_fbank_result *result);
ATELIER_FBANK_API void atelier_fbank_release(atelier_fbank_result *result);
#ifdef __cplusplus
}
#endif
#endif
