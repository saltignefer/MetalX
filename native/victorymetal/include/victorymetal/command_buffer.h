#ifndef VICTORYMETAL_COMMAND_BUFFER_H
#define VICTORYMETAL_COMMAND_BUFFER_H

#include <stdint.h>

#ifdef __WINE_PE_BUILD
#define VM_COMMAND_API __declspec(dllexport)
#else
#define VM_COMMAND_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 when the owned form was handled, including a refused creation
 * (*owned == 0). Returns 0 when the caller should use the legacy +0 API. */
VM_COMMAND_API int32_t VM_NewCommandBuffer(uint64_t queue, uint64_t *owned);

/* Queries support for native pools around newFence, newSharedEvent,
 * waitUntilCompleted, NSString_alloc_init and setLabel. */
VM_COMMAND_API int32_t VM_NativeSyncPools(void);

#ifdef __cplusplus
}
#endif

#undef VM_COMMAND_API
#endif
