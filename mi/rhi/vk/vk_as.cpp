/*
 * Created: 2025/1/7
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "vk_as.h"
#include "vk_conversion.h"
#include "core/infra.h"

MI_NAMESPACE_BEGIN

VulkanAccelerationStructureSerializationQuery::VulkanAccelerationStructureSerializationQuery(uint32_t count)
    : RHIAccelerationStructureSerializationQuery(count) {
    auto device = GetVulkanRHI()->GetDevice();
    query_pool_ = device.createQueryPool({
        {}, vk::QueryType::eAccelerationStructureSerializationSizeKHR, count});
    device.resetQueryPool(query_pool_, 0, count);
}

VulkanAccelerationStructureSerializationQuery::~VulkanAccelerationStructureSerializationQuery() {
    if (query_pool_) GetVulkanRHI()->GetDevice().destroyQueryPool(query_pool_);
}

VulkanAccelerationStructure::VulkanAccelerationStructure(
    RHIAccelerationStructureType type, size_t size)
    : RHIAccelerationStructure(type), allocation_(nullptr) {
    if (size == 0) {
        MI_LOG(MIInfraLogType::kWarning, "Acceleration structure size cannot be zero");
        return;
    }

    auto device = GetVulkanRHI()->GetDevice();
    auto& allocator = GetVulkanRHI()->GetVmaAllocator();

    vk::BufferCreateInfo buffer_info{};
    buffer_info.size = size;
    buffer_info.usage = vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
                        vk::BufferUsageFlagBits::eShaderDeviceAddress;
    buffer_info.sharingMode = vk::SharingMode::eExclusive;

    vma::AllocationCreateInfo alloc_info{};
    alloc_info.usage = vma::MemoryUsage::eAutoPreferDevice;
    alloc_info.flags = vma::AllocationCreateFlagBits::eDedicatedMemory;
    alloc_info.requiredFlags = vk::MemoryPropertyFlagBits::eDeviceLocal;

    auto [allocation_result, buffer_result] = allocator.createBuffer(buffer_info, alloc_info);

    buffer_ = buffer_result;
    allocation_ = allocation_result;

    vk::AccelerationStructureCreateInfoKHR create_info{};
    create_info.buffer = buffer_;
    create_info.size = size;
    create_info.type = (type_ == RHIAccelerationStructureType::kBottomLevel)
        ? vk::AccelerationStructureTypeKHR::eBottomLevel
        : vk::AccelerationStructureTypeKHR::eTopLevel;

    auto as_result = device.createAccelerationStructureKHR(create_info);
    acceleration_structure_ = as_result;
    size_ = size;
}

VulkanAccelerationStructure::~VulkanAccelerationStructure() {
    ResetRHI();
}

size_t VulkanAccelerationStructure::GetSize() const {
    return size_;
}

uint64_t VulkanAccelerationStructure::GetDeviceAddress() const {
    if (!acceleration_structure_) {
        return 0;
    }

    vk::AccelerationStructureDeviceAddressInfoKHR address_info{};
    address_info.accelerationStructure = acceleration_structure_;

    return GetVulkanRHI()->GetDevice().getAccelerationStructureAddressKHR(address_info);
}

RHIAccelerationStructureBuildSizesInfo VulkanQueryAccelerationStructureBuildSizes(
    const RHIAccelerationStructureBuildSizesQuery& query) {

    RHIAccelerationStructureBuildSizesInfo sizes{};

    // Convert RHI build info to Vulkan format
    vk::AccelerationStructureBuildTypeKHR build_type = vk::AccelerationStructureBuildTypeKHR::eDevice;

    std::vector<vk::AccelerationStructureGeometryKHR> geometries;
    std::vector<uint32_t> primitive_counts;

    if (query.type == RHIAccelerationStructureType::kBottomLevel) {
        // Convert geometries for BLAS
        for (const auto& geom : query.geometries) {
            vk::AccelerationStructureGeometryKHR vk_geom{};
            vk_geom.flags = GetVulkanGeometryFlags(geom.flags);

            if (geom.type == RHIASGeometryType::kTriangles) {
                vk_geom.geometryType = vk::GeometryTypeKHR::eTriangles;
                vk_geom.geometry.triangles.vertexData =
                    ((VulkanBuffer*)geom.triangles.vertex_data.buffer)->GetDeviceAddress() + geom.triangles.vertex_data.offset;
                vk_geom.geometry.triangles.vertexStride = geom.triangles.vertex_stride;
                vk_geom.geometry.triangles.vertexFormat = vk::Format::eR32G32B32Sfloat; // Only support float3
                // Vulkan: maxVertex is the HIGHEST vertex index that may be accessed
                // (zero-based), i.e. vertex_count - 1. Passing vertex_count makes the
                // BLAS read one vertex past the geometry's span; harmless when the
                // vertex buffer has tail slack (most StaticMesh paths) but corrupts /
                // OOBs when the span is tight against buffer end or the next chunk
                // (GigaVoxel SizeClassAllocator-packed uber buffer -> intermittent
                // device lost / PTLAS corruption).
                vk_geom.geometry.triangles.maxVertex = geom.triangles.vertex_count > 0
                    ? geom.triangles.vertex_count - 1 : 0;
                auto index_address =
                    ((VulkanBuffer*)geom.triangles.index_data.buffer)->GetDeviceAddress()
                    + geom.triangles.index_data.offset;
                if (geom.triangles.index_data.IsValid()) {
                    vk_geom.geometry.triangles.indexData = vk::DeviceOrHostAddressConstKHR{index_address};
                    vk_geom.geometry.triangles.indexType = vk::IndexType::eUint32; // Only support uint32 indices
                }

                primitive_counts.push_back(geom.triangles.index_count > 0 ?
                    geom.triangles.index_count / 3 : geom.triangles.vertex_count / 3);
            } else if (geom.type == RHIASGeometryType::kAABBs) {
                vk_geom.geometryType = vk::GeometryTypeKHR::eAabbs;
                vk_geom.geometry.aabbs.data =
                    ((VulkanBuffer*)geom.aabbs.aabb_data.buffer)->GetDeviceAddress() + geom.aabbs.aabb_data.offset;
                vk_geom.geometry.aabbs.stride = geom.aabbs.aabb_stride;

                primitive_counts.push_back(geom.aabbs.aabb_count);
            }

            geometries.push_back(vk_geom);
        }
    } else {
        // For TLAS, we have instances
        assert(query.geometries.size() == 0 && "TLAS should not have geometries, use instance data instead");
        primitive_counts.push_back(query.instance_count);
        vk::AccelerationStructureGeometryKHR vk_geom{};
        vk_geom.geometry.instances = vk::AccelerationStructureGeometryInstancesDataKHR{};
        vk_geom.geometryType = vk::GeometryTypeKHR::eInstances;
        // TODO support opaque TLAS ?
        vk_geom.flags = GetVulkanGeometryFlags(RHIASGeometryFlagBits::kNone);
        geometries.push_back(vk_geom);
    }

    // Query build sizes
    vk::AccelerationStructureBuildGeometryInfoKHR vk_build_info{};
    vk_build_info.type = (query.type == RHIAccelerationStructureType::kBottomLevel)
        ? vk::AccelerationStructureTypeKHR::eBottomLevel
        : vk::AccelerationStructureTypeKHR::eTopLevel;
    vk_build_info.flags = GetVulkanBuildAccelerationStructureFlags(query.flags);
    // The query returns both build and update scratch sizes regardless of mode.
    vk_build_info.mode = vk::BuildAccelerationStructureModeKHR::eBuild;
    vk_build_info.geometryCount = static_cast<uint32_t>(geometries.size());
    vk_build_info.pGeometries = geometries.data();

    vk::AccelerationStructureBuildSizesInfoKHR vk_sizes = GetVulkanRHI()->GetDevice()
        .getAccelerationStructureBuildSizesKHR(build_type, vk_build_info, primitive_counts);

    sizes.acceleration_structure_size = vk_sizes.accelerationStructureSize;
    sizes.build_scratch_size = vk_sizes.buildScratchSize;
    sizes.update_scratch_size = vk_sizes.updateScratchSize;

    return sizes;
}

void VulkanAccelerationStructure::ResetRHI() {
    auto device = GetVulkanRHI()->GetDevice();
    auto& allocator = GetVulkanRHI()->GetVmaAllocator();

    if (acceleration_structure_) {
        device.destroyAccelerationStructureKHR(acceleration_structure_);
        acceleration_structure_ = nullptr;
    }

    if (buffer_ && allocation_) {
        allocator.destroyBuffer(buffer_, allocation_);
        buffer_ = nullptr;
        allocation_ = nullptr;
    }

    size_ = 0;
}

void VulkanAccelerationStructure::SetName(const std::string& name) {
    RHIResource::SetName(name);
#if MI_ENABLE_RHI_OBJECT_NAMING
    auto device = GetVulkanRHI()->GetDevice();
    vk::DebugUtilsObjectNameInfoEXT name_info{
        vk::ObjectType::eAccelerationStructureKHR,
        reinterpret_cast<uint64_t>(static_cast<VkAccelerationStructureKHR>(acceleration_structure_)),
        name.c_str()
    };
    device.setDebugUtilsObjectNameEXT(name_info);
#endif
}

MI_NAMESPACE_END
