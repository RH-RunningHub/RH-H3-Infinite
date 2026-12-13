#pragma once
// All functions enqueue work on the caller's CUDA stream and return cudaError_t.
// Fixed geometry; see docs/architecture/h3-decoder-v4.md for layouts/lifetimes.
#ifdef __cplusplus
extern "C" {
#endif
int h3_decode_stitch(const void* tiles, void* out, void* stream);
int h3_decode_temporal_rgb(const void* clip, const void* previous_tail,
                           void* out, int first, int last, void* stream);
// invalid is caller-zeroed device uint32; nonfinite pre-clamp RGB sets bit 0.
int h3_decode_temporal_rgb8(const void* clip, const void* previous_tail,
                            void* out, void* invalid, int first, int last, void* stream);
#ifdef __cplusplus
}
#endif
