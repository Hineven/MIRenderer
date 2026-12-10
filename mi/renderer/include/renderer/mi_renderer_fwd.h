/*
 * Created: 2025/4/14
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MI_RENDERER_FWD_H
#define MI_RENDERER_FWD_H

#include <concepts>
#include <glm/glm.hpp>
#include "core/common.h"
MI_NAMESPACE_BEGIN

class Renderable;
class DeviceMaterial;
class Material;
struct Transform;
class Geometry;
class Texture;

class DeviceScene;
class Scene;
class RTInstanceTable;
class RenderableRTInstanceSet;

class BatchedUploadContext;

struct GeometryBufferData;
struct TranslucentViewData;
struct AutoExposureViewData;
struct WorldRadianceCacheData;
struct LightStructureData;
struct DiffuseIndirectLightingData;
struct DenoiserViewData;
struct VolumeGridDirectLightingData;
struct DiffuseDirectLightingData;
struct SunShadowLightingData;
struct CloudLightingData;
// struct VolumeGridIndirectLightingData;
struct DebugCommonShaderParameters;

struct GeometryBufferPersistentData;
struct DiffuseIndirectLightingPersistentData;
struct DenoiserPersistentData;
struct LightStructurePersistentData;
struct HashGridPersistentData;
struct DebugPersistentData;

struct SecondaryHitRayBatch;
struct SpecularIndirectLightingData;
struct SpecularDenoiserData;
struct LiquidReflectionDenoiserData;
struct SpecularDenoiserPersistentData;
struct SunShadowDenoiserData;
struct SunShadowDenoiserPersistentData;

struct RendererViewPersistentData;
struct RendererView;
struct RendererViewCpuProfile;

class DeviceBindlessResourceAllocator;
class DeviceBindlessResourceSlotKeeper;
class DeviceBufferHeapInterface;
class DeviceBufferHeapBuffer;
class DeviceUberBufferAllocation;
class DeviceUberBufferInterface;
class DeviceUberBufferArrayAllocation;
class DeviceUberBufferArrayInterface;

struct ViewCommonShaderParameters;

template<typename T>
concept CRenderable = std::derived_from<T, Renderable>;

enum class VisibilityTraceType {
    kCoarse = 0,
    kCoarseWithExactVolumeScattering = 1,
    kFull = 2
};

class RenderGraphBuilder;

class DeviceStaticMesh;
class StaticMesh;
class StaticMeshInstance;

class DeviceGigaVoxel;
class GigaVoxel;
class GigaVoxelInstance;

class NGXContext;
class DLSSRRContext;

class PartitionAllocator;


MI_NAMESPACE_END
#endif //MI_RENDERER_FWD_H
