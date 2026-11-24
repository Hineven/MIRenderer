/*
 * Created: 2024/9/4
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MIRENDERER_RUNNABLE_H
#define MIRENDERER_RUNNABLE_H
#include "common.h"
#include "base.h"
#include "refcounted.h"
#include "types.h"
#include "util/queue.h"

MI_NAMESPACE_BEGIN

enum class ThreadType {
    kUnknown = 0,
    // Only 1 RHI thread.
    // It translates RHI commands to the underlying graphics API.
    kRHIThread = 1,
    // Only 1 render thread.
    // It is responsible for single-threaded logic on rendering the scene.
    // Only the render thread can access the RHI layer.
    kRenderThread = 2,
    // There can be 1 or more task graph worker threads.
    kTaskGraphWorkerThread = 3,
    // Specific thread for file I/O operations.
    kFIOThread = 4,
    // Only 1 gameplay thread.
    // Runs the fixed-timestep simulation tick (chunk streaming, sim, meshing
    // dispatch). NEVER touches the RHI layer — all GPU work goes through the
    // render command queue to the render thread. See THREAD_MODEL.md.
    kGameplayThread = 5,
    // Only 1 archive thread per ChunkArchive instance. Owns the SQLite
    // connection and serializes database transactions.
    kArchiveThread = 6,
    Max
};

class ThreadRunnable : public NonCopyable, public NonMovable {
public:
    virtual void Run () = 0;
    virtual ~ThreadRunnable () = default;
};

ThreadType GetCurrentThreadType ();

FORCEINLINE bool IsRHIThread () {
    return GetCurrentThreadType() == ThreadType::kRHIThread;
}
FORCEINLINE bool IsRenderThread () {
    return GetCurrentThreadType() == ThreadType::kRenderThread;
}
FORCEINLINE bool IsTaskGraphWorkerThread () {
    return GetCurrentThreadType() == ThreadType::kTaskGraphWorkerThread;
}
FORCEINLINE bool IsGameplayThread () {
    return GetCurrentThreadType() == ThreadType::kGameplayThread;
}
FORCEINLINE bool IsArchiveThread () {
    return GetCurrentThreadType() == ThreadType::kArchiveThread;
}

void SetCurrentThreadType(ThreadType type);

MI_NAMESPACE_END
#endif //MIRENDERER_RUNNABLE_H
