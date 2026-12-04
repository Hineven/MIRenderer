/*
 * Created: 2025/5/4
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef RHI_AS_H
#define RHI_AS_H

#include <rhi/rhi_resource.h>
#include <rhi/rhi_buffer.h>
#include <rhi/rhi_types.h>
#include <rhi/rhi_as_types.h>
#include <vector>

MI_NAMESPACE_BEGIN

class RHIAccelerationStructureSerializationQuery : public RHIResource {
public:
    explicit RHIAccelerationStructureSerializationQuery(uint32_t count) : count_(count) {}
    uint32_t GetCount() const { return count_; }
private:
    uint32_t count_;
};

class RHIAccelerationStructure : public RHIResource {
public:
    RHIAccelerationStructure(RHIAccelerationStructureType type);
    virtual ~RHIAccelerationStructure();

    RHIAccelerationStructureType GetType() const { return type_; }

    // Get the device address of this acceleration structure (for instance references)
    virtual uint64_t GetDeviceAddress() const = 0;

    // Storage size the object was created with.
    virtual size_t GetSize() const = 0;

protected:
    RHIAccelerationStructureType type_;
};

MI_NAMESPACE_END

#endif //RHI_AS_H
