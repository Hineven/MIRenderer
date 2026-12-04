/*
 * Created: 2025/1/7
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef VK_AS_H
#define VK_AS_H

#include "rhi/rhi_as.h"
#include "vk_resource.h"
#include "vk_buffer.h"
#include <vulkan/vulkan.hpp>
#include <vk_mem_alloc.h>

MI_NAMESPACE_BEGIN

// Device-level, stateless build-size query. Used by VulkanRHI.
RHIAccelerationStructureBuildSizesInfo VulkanQueryAccelerationStructureBuildSizes(
    const RHIAccelerationStructureBuildSizesQuery& query);

class VulkanAccelerationStructureSerializationQuery final : public RHIAccelerationStructureSerializationQuery {
public:
    explicit VulkanAccelerationStructureSerializationQuery(uint32_t count);
    ~VulkanAccelerationStructureSerializationQuery() override;
    void * GetAPIHandle() const override { return (void *)query_pool_; }
    vk::QueryPool GetQueryPool() const { return query_pool_; }
private:
    vk::QueryPool query_pool_ {};
};

class VulkanAccelerationStructure : public RHIAccelerationStructure {
public:
    VulkanAccelerationStructure(RHIAccelerationStructureType type, size_t size);
    virtual ~VulkanAccelerationStructure();

    // RHIAccelerationStructure interface
    uint64_t GetDeviceAddress() const override;

    FORCEINLINE  void *GetAPIHandle() const override {
        return (void*)acceleration_structure_;
    }

    // Vulkan specific
    FORCEINLINE vk::AccelerationStructureKHR GetAccelerationStructure() const { return acceleration_structure_; }
    FORCEINLINE vk::Buffer GetBuffer() const { return buffer_; }
    size_t GetSize() const override;

    void SetName (const std::string & name) override;


protected:
    void ResetRHI() ;

private:
    vk::AccelerationStructureKHR acceleration_structure_;
    vk::Buffer buffer_;
    vma::Allocation allocation_;
    size_t size_ = 0;
};

MI_NAMESPACE_END

#endif //VK_AS_H
