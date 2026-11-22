/*
 * Created: 2025/5/2
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_BUFFER_HEAP_H
#define MI_BUFFER_HEAP_H

// Allocate buffer segments on a single buffer or a few buffers.
// Reduce fragmentation and number of bindings when invocating shaders. (Bind entire heaps with a few bindings)

#include <core/common.h>
#include <core/util/segment_allocator.h>
#include <rhi/rhi_desc.h>
#include <rhi/rhi_types.h>

#include <renderer/mi_delayed_destruction.h>

MI_NAMESPACE_BEGIN

class RHICommandQueueGraphics;
class RHIBuffer;

// Replace `buffer` with a larger RHI buffer, copying the old contents on the GPU.
// The copy is recorded on `queue`; the old buffer is retired by RHI delayed
// destruction. The new buffer keeps the old name unless `name` is provided and
// inherits the old buffer's queue sharing mode. Returns false when the larger
// buffer could not be created.
// When `growth_checkpoint` is provided and growth commands were recorded, they
// are submitted as one independent submission on `queue` and its checkpoint is
// returned, so the caller can wait for / poll the copy completion. Otherwise
// the commands stay on the queue (submitted with the frame).
bool GrowRHIBufferGPU(TRef<RHIBuffer> & buffer, size_t new_size,
                      RHIBufferUsageFlags usage,
                      RHICommandQueueGraphics & queue,
                      const char * name = nullptr,
                      RHIQueueCheckpoint * growth_checkpoint = nullptr);

// Interface for resource level buffer allocator. The buffer heap is a collection of buffer blocks
// that can allocate buffer spans and free them.
class DeviceBufferHeapInterface : public NonMovable, public NonCopyable, public RefCounted<> {
public:
    friend class DeviceBufferHeapBuffer;
    DeviceBufferHeapInterface (RHIBufferUsageFlags usage, uint32_t alignment) : usage_(usage), allocation_alignment_(alignment) {}
    virtual RHIBufferSpan Allocate (uint32_t size) = 0;
    // Allocate a reference counted buffer.
    TRef<DeviceBufferHeapBuffer> AllocateRefCounted (uint32_t size) ;
    virtual void Free (RHIBufferSpan allocation) = 0;
    FORCEINLINE uint32_t GetAllocationAlignment () const {
        return allocation_alignment_;
    }
    // Return the index of the buffer block that corresponds to the given buffer.
    virtual uint32_t GetBufferBlockIndex (RHIBuffer * buffer) const = 0;
    // Return a block buffer allocated for the buffer heap
    virtual RHIBuffer * GetHeapBufferBlock (uint32_t block_index) const = 0;
    virtual uint32_t GetNumHeapBufferBlocks () const = 0;
    virtual void SetNumBufferBlockLimit (uint32_t num) = 0;
    virtual ~DeviceBufferHeapInterface () = default;

    virtual void SetName (const std::string & name) ;
    FORCEINLINE const std::string & GetName () const {
        return name_;
    }

    // Allocate blocks even if they are unused.
    virtual void PreAllocateBlocks (uint32_t num_blocks) = 0;
protected:
    std::string name_ {};
    RHIBufferUsageFlags usage_;
    uint32_t allocation_alignment_ {};
};


class DeviceUberBufferInterface;
class DeviceUberBufferArrayInterface;

// A sub-allocation in an uber buffer. Release is routed through the optional
// owning DeviceBindlessResourceAllocator
class DeviceUberBufferAllocation : public DelayedDestructionResource {
public:
    friend class DeviceUberBufferInterface;
    friend class DeviceBindlessResourceAllocator;

    // Offset in bytes
    [[nodiscard]] FORCEINLINE size_t GetOffset () const {
        return offset_;
    }
    // Size in bytes
    [[nodiscard]] FORCEINLINE size_t GetSize () const {
        return size_;
    }
    [[nodiscard]] FORCEINLINE DeviceUberBufferInterface * GetUberBuffer () const {
        return uber_buffer_;
    }
    [[nodiscard]] RHIBufferSpan GetRHI () const ;

protected:
    ~DeviceUberBufferAllocation() override;
    void QueueForDestruction() const override;

    // Offset and size of the allocation in the uber buffer.
    size_t offset_ {}, size_ {};
    // The uber buffer interface that this allocation belongs to.
    DeviceUberBufferInterface * uber_buffer_ {};

    // Optional owning allocator used to perform delayed destruction.
    // If null, destruction happens immediately.
    DeviceBindlessResourceAllocator * allocator_ {};
};

struct DeviceUberBufferArrayDesc {
    RHIBufferUsageFlags usage {};
    uint32_t element_size {};
    const char * name {};
    // Stream buffers written from the transfer queue (async streaming) must use
    // kConcurrent when the transfer queue is dedicated; kExclusive otherwise.
    RHIBufferQueueSharingMode queue_sharing {RHIBufferQueueSharingMode::kExclusive};
};

class DeviceUberBufferArrayAllocation : public DelayedDestructionResource {
public:
    friend class DeviceUberBufferArrayInterface;
    friend class DeviceBindlessResourceAllocator;

    [[nodiscard]] FORCEINLINE uint32_t GetElementOffset() const {
        return element_offset_;
    }

    [[nodiscard]] FORCEINLINE uint32_t GetElementCount() const {
        return element_count_;
    }

    [[nodiscard]] RHIBufferSpan GetRHI(uint32_t stream_index) const;

protected:
    ~DeviceUberBufferArrayAllocation() override;
    void QueueForDestruction() const override;

    uint32_t element_offset_ {};
    uint32_t element_count_ {};
    DeviceUberBufferArrayInterface * uber_buffer_array_ {};
    DeviceBindlessResourceAllocator * allocator_ {};
};


// A buffer heap assembled with only one buffer. Used for geometry buffers. May trigger expansion
// when allocating a new buffer segment.
class DeviceUberBufferInterface : public NonMovable, public NonCopyable, public RefCounted<> {
public:
    friend class DeviceUberBufferAllocation;
    friend class DeviceBindlessResourceAllocator;
    DeviceUberBufferInterface (RHIBufferUsageFlags usage, uint32_t alignment, DeviceBindlessResourceAllocator * allocator):
        usage_(usage), allocation_alignment(alignment), allocator_(allocator){}
    // Allocate a buffer segment from the uber buffer.
    // Be aware that the allocation may trigger an expansion of the uber buffer.
    virtual std::pair<size_t, bool> Allocate (uint32_t size, bool allow_expansion = true) = 0;
    std::pair<TRef<DeviceUberBufferAllocation>, bool> AllocateRefCounted (uint32_t size, bool allow_expansion = true) {
        auto result = Allocate(size, allow_expansion);
        // Check both fields: a failure must never be turned into an allocation
        // at offset 0 by an implicit pointer->bool->size_t conversion.
        if (result.second && result.first != SIZE_MAX) {
            return {CreateAllocation(result.first, size), true};
        }
        return {};
    }
    template<typename T>
    TRef<DeviceUberBufferAllocation> AllocateRefCounted(size_t count, bool allow_expansion = true) {
        auto result = AllocateRefCounted((uint32_t)(sizeof(T) * count), allow_expansion);
        return result.first;
    }
    virtual void Free (size_t offset, size_t size) = 0;
    FORCEINLINE void Free (DeviceUberBufferAllocation * allocation) {
        Free(allocation->GetOffset(), allocation->GetSize());
    }
    FORCEINLINE uint32_t GetAllocationAlignment () const {
        return allocation_alignment;
    }
    // Underlying RHI buffer.
    virtual RHIBuffer * GetRHI () const = 0;
    virtual ~DeviceUberBufferInterface () = default;

    virtual void SetName (const std::string & name) ;
    FORCEINLINE const std::string & GetName () const {
        return name_;
    }
    // Get the byte offset of the last byte allocated + 1
    virtual size_t GetAllocationLimitByteOffset () const = 0;

protected:

    // Implementations of the interface can use this to create an allocation.
    TRef<DeviceUberBufferAllocation> CreateAllocation (size_t offset, size_t size);

    // Optional owning allocator to enable delayed destruction for sub-allocations.
    // If null, allocations will free immediately on destruction.
    DeviceBindlessResourceAllocator * allocator_ {};

    std::string name_ {};
    RHIBufferUsageFlags usage_;
    uint32_t allocation_alignment {};
};

// An uber buffer with fixed size elements.
class DeviceUberBufferArrayInterface : public NonMovable, public NonCopyable, public RefCounted<> {
public:
    friend class DeviceUberBufferArrayAllocation;
    friend class DeviceBindlessResourceAllocator;

    DeviceUberBufferArrayInterface(
        std::vector<DeviceUberBufferArrayDesc> descs,
        uint32_t allocation_alignment_elements,
        DeviceBindlessResourceAllocator * allocator
    ): descs_(std::move(descs)), allocation_alignment_elements_(allocation_alignment_elements), allocator_(allocator) {}

    // Return .second == true if successful
    virtual std::pair<uint32_t, bool> Allocate(uint32_t element_count, bool allow_expansion = true) = 0;

    // Return .second == true if successful
    FORCEINLINE std::pair<TRef<DeviceUberBufferArrayAllocation>, bool> AllocateRefCounted(uint32_t element_count, bool allow_expansion = true) {
        auto result = Allocate(element_count, allow_expansion);
        // The success flag is authoritative; never derive success from the
        // offset alone.
        if (result.second && result.first != UINT32_MAX) {
            return {CreateAllocation(result.first, element_count), true};
        }
        return {};
    }

    virtual void Free(uint32_t element_offset, uint32_t element_count) = 0;

    FORCEINLINE void Free(DeviceUberBufferArrayAllocation * allocation) {
        Free(allocation->GetElementOffset(), allocation->GetElementCount());
    }

    [[nodiscard]] FORCEINLINE uint32_t GetNumStreams() const {
        return (uint32_t)descs_.size();
    }

    [[nodiscard]] FORCEINLINE uint32_t GetElementSize(uint32_t stream_index) const {
        mi_check(stream_index < descs_.size(), "Stream index out of range.");
        return descs_[stream_index].element_size;
    }

    [[nodiscard]] FORCEINLINE uint32_t GetAllocationAlignmentElements() const {
        return allocation_alignment_elements_;
    }

    virtual RHIBuffer * GetRHI(uint32_t stream_index) const = 0;
    virtual uint32_t GetAllocationLimitElementOffset() const = 0;

    virtual void SetName(const std::string & name);
    FORCEINLINE const std::string & GetName() const {
        return name_;
    }

    virtual ~DeviceUberBufferArrayInterface() = default;

protected:
    TRef<DeviceUberBufferArrayAllocation> CreateAllocation(uint32_t element_offset, uint32_t element_count);

    std::vector<DeviceUberBufferArrayDesc> descs_;
    uint32_t allocation_alignment_elements_ {1};
    DeviceBindlessResourceAllocator * allocator_ {};
    std::string name_ {};
};

class DeviceBufferHeapBuffer : public NonMovable, public NonCopyable, public RefCounted<> {
protected:
    FORCEINLINE DeviceBufferHeapBuffer () = default;
    RHIBufferSpan buffer {};
    TRef<DeviceBufferHeapInterface> heap {};
    friend class DeviceBufferHeapInterface;
public:
    ~DeviceBufferHeapBuffer();
    FORCEINLINE DeviceBufferHeapInterface * GetHeap () const {return heap.Raw(); }
    FORCEINLINE RHIBufferSpan GetRHI () const {return buffer; }
};

// A very simple buffer heap for grouping up one kind of memory in buffer resource level.
class SimpleDeviceBufferHeap : public DeviceBufferHeapInterface {
protected:
    // Default size of a buffer block in bytes
    uint32_t default_buffer_block_size_ {};
    struct BufferBlock {
        BufferBlock(size_t default_buffer_block_size_, size_t allocation_alignment);
        ~BufferBlock();
        TRef<RHIBuffer> buffer;
        SegmentAllocator segments_;
    };
    std::vector<BufferBlock> buffer_blocks_;
    int FindBufferBlockIndex (RHIBuffer * buffer) const ;

    void AddNewBlock (size_t block_size);

    SimpleDeviceBufferHeap (RHIBufferUsageFlags usage, uint32_t allocation_alignment, uint32_t buffer_block_size = 256 * 1024 * 1024);

public:
    ~SimpleDeviceBufferHeap();

    void SetNumBufferBlockLimit (uint32_t num) override ;

    RHIBuffer * GetHeapBufferBlock (uint32_t block_index) const override;
    uint32_t GetNumHeapBufferBlocks () const override ;

    FORCEINLINE uint32_t GetNumBufferBlockLimit () const {return max_num_buffer_blocks_;}

    RHIBufferSpan Allocate (uint32_t size) override;
    void Free (RHIBufferSpan allocation) override;

    FORCEINLINE static TRef<SimpleDeviceBufferHeap> Create (RHIBufferUsageFlags usage, uint32_t allocation_alignment, uint32_t buffer_block_size = 256 * 1024 * 1024) {
        return {new SimpleDeviceBufferHeap(usage, allocation_alignment, buffer_block_size)};
    }

    uint32_t GetBufferBlockIndex(RHIBuffer *buffer) const override;

    void SetName (const std::string & name) override;

    void PreAllocateBlocks(uint32_t num_blocks) override;

protected:

    // 0 for unlimited
    uint32_t max_num_buffer_blocks_ {};
    // TODO remove this mutex. SimpleDeviceBufferHeap should only be accessed from the render thread.
    std::mutex mutex_;
};

// A very simple uber buffer implementation. It grows by allocating a new RHI
// buffer and GPU-copying the old contents; sub-allocations are served from a
// segment allocator.
class SimpleDeviceUberBuffer : public DeviceUberBufferInterface {
public:
    SimpleDeviceUberBuffer (RHIBufferUsageFlags usage, uint32_t allocation_alignment, size_t initial_size = 256 * 1024 * 1024,
        DeviceBindlessResourceAllocator * allocator = nullptr);
    ~SimpleDeviceUberBuffer() override;

    std::pair<size_t, bool> Allocate (uint32_t size, bool allow_expansion = true) override;
    void Free (size_t offset, size_t size) override;

    RHIBuffer * GetRHI () const override;

    FORCEINLINE static TRef<SimpleDeviceUberBuffer> Create (
        RHIBufferUsageFlags usage, uint32_t allocation_alignment, size_t initial_size = 256 * 1024 * 1024,
        DeviceBindlessResourceAllocator * allocator = nullptr
    ) {
        return {new SimpleDeviceUberBuffer(usage, allocation_alignment, initial_size, allocator)};
    }

    size_t GetAllocationLimitByteOffset() const override;

    void SetName(const std::string &name) override;

protected:
    TRef<RHIBuffer> uber_buffer_;
    SegmentAllocator segments_;
};

class SimpleDeviceUberBufferArray : public DeviceUberBufferArrayInterface {
public:
    SimpleDeviceUberBufferArray(
        std::vector<DeviceUberBufferArrayDesc> descs,
        uint32_t allocation_alignment_elements = 1,
        uint32_t initial_num_elements = 1024,
        DeviceBindlessResourceAllocator * allocator = nullptr
    );
    ~SimpleDeviceUberBufferArray() override;

    std::pair<uint32_t, bool> Allocate(uint32_t element_count, bool allow_expansion = true) override;
    void Free(uint32_t element_offset, uint32_t element_count) override;

    RHIBuffer * GetRHI(uint32_t stream_index) const override;
    uint32_t GetAllocationLimitElementOffset() const override;
    void SetName(const std::string & name) override;

    FORCEINLINE static TRef<SimpleDeviceUberBufferArray> Create(
        std::vector<DeviceUberBufferArrayDesc> descs,
        uint32_t allocation_alignment_elements = 1,
        uint32_t initial_num_elements = 1024,
        DeviceBindlessResourceAllocator * allocator = nullptr
    ) {
        return {new SimpleDeviceUberBufferArray(std::move(descs), allocation_alignment_elements, initial_num_elements, allocator)};
    }

protected:
    struct StreamBuffer {
        DeviceUberBufferArrayDesc desc {};
        TRef<RHIBuffer> buffer;
    };

    // Grow every stream buffer within a single graphics submission. Returns
    // false (leaving the array unchanged) when the owning allocator gates
    // growth during GigaVoxel streaming, or when a new buffer cannot be created.
    bool ResizeBuffers(uint32_t new_num_elements);

    std::vector<StreamBuffer> buffers_;
    SegmentAllocator segments_;
};

// TODO write a better implementation for buffer heaps.
using DefaultDeviceBufferHeap = SimpleDeviceBufferHeap;
using DefaultDeviceUberBuffer = SimpleDeviceUberBuffer;
using DefaultDeviceUberBufferArray = SimpleDeviceUberBufferArray;


MI_NAMESPACE_END

#endif //MI_BUFFER_HEAP_H
