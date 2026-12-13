#include "h3_attention.h"

extern "C" int h3_enable_peer(int peer_device) {
    const cudaError_t status = cudaDeviceEnablePeerAccess(peer_device, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return cudaSuccess;
    }
    return status;
}

extern "C" int h3_copy_peer_async(void* destination, int destination_device,
                                  const void* source, int source_device,
                                  size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return cudaSuccess;
    if (!destination || !source) return cudaErrorInvalidValue;
    return cudaMemcpyPeerAsync(destination, destination_device, source, source_device, bytes, stream);
}
