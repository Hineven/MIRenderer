/*
 * Created: 2024/7/8
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MIRENDERERDEV_VK_TEXTURE_H
#define MIRENDERERDEV_VK_TEXTURE_H

#include "vk_rhi.h"
#include "rhi/rhi_texture.h"
#include "core/infra.h"

MI_NAMESPACE_BEGIN

class VulkanTexture final : public RHITexture {
public:
    friend class VulkanCommandExecutor;

    FORCEINLINE VulkanTexture(
            RHITextureType type, RHITextureDimensions dimensions, PixelFormatType format,
            RHITextureUsageFlags usage, uint32_t mip_levels = 1, uint32_t array_layers = 1, bool imported = false
    ): VulkanTexture(RHITextureDesc{type, dimensions, mip_levels, array_layers, format, usage}, imported) {}
    VulkanTexture (RHITextureDesc, bool imported = false) ;
    ~VulkanTexture() override;

    FORCEINLINE vk::Image GetImage() const { return vk_image_; }

    FORCEINLINE vk::ImageLayout GetImageLayout () const {return vk_image_layout_;}

    // Manually create a barrier. Usually used for bindless texture atlas, whose access is not
    // maintained by us.
    FORCEINLINE void Barrier (
        vk::CommandBuffer cmd, vk::ImageLayout dst_layout,
        vk::PipelineStageFlags src_stage, vk::PipelineStageFlags dst_stage,
        vk::AccessFlags src_access, vk::AccessFlags dst_access
    ) {
        vk::ImageMemoryBarrier barrier {};
        barrier.image = vk_image_;
        barrier.oldLayout = vk_image_layout_;
        barrier.newLayout = dst_layout;
        barrier.srcAccessMask = src_access;
        barrier.dstAccessMask = dst_access;
        barrier.subresourceRange.aspectMask = vk_aspect_;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = desc_.mip_levels;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = desc_.array_layers;
        cmd.pipelineBarrier(src_stage, dst_stage, {}, nullptr, nullptr, barrier);
        using_stages = dst_stage;
        using_accesses = dst_access;
        vk_image_layout_ = dst_layout;
    }

    // Perform a layout transition if the current layout is *suboptimal* for 'use_layout'. If there's a
    // memory barrier necessary, it will be inserted at the same time.
    // Will not perform a layout transition if the current layout is suboptimal (i.e. general layout)
    FORCEINLINE void UseOptimalLayout (
            vk::CommandBuffer cmd, vk::ImageLayout use_layout,
            vk::PipelineStageFlags use_stage = vk::PipelineStageFlagBits::eAllCommands,
            vk::AccessFlags use_access = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite) {
        // Check for the possibility to omit the barrier
        // R-R with no layout transition, the only case that doesn't need a barrier
        if(!(use_access & vk::AccessFlagBits::eMemoryWrite) && !(using_accesses & vk::AccessFlagBits::eMemoryWrite)) {
            if(vk_image_layout_ == use_layout) {
                // No layout transition needed
                using_accesses |= use_access;
                using_stages   |= use_stage;
                return;
            }
        }
        mi_assert(!(GetFlags() & RHIResourceFlagBits::kImported), "Imported resources can not be transitioned.");
        vk::ImageMemoryBarrier barrier {};
        barrier.image = vk_image_;
        barrier.oldLayout = vk_image_layout_;
        barrier.newLayout = use_layout;
        barrier.srcAccessMask = using_accesses;
        barrier.dstAccessMask = use_access;
        barrier.subresourceRange.aspectMask = vk_aspect_;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = desc_.mip_levels;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = desc_.array_layers;
        cmd.pipelineBarrier(using_stages, use_stage, {}, nullptr, nullptr, barrier);
        using_stages = use_stage;
        using_accesses = use_access;
        vk_image_layout_ = use_layout;
    }

    // Perform a layout transition if the current layout is *incompatible* for 'use_layout'. If there's a
    // memory barrier necessary, it will be inserted at the same time.
    // Will not perform a layout transition if the current layout is suboptimal (i.e. general layout)
    FORCEINLINE void Use (
            vk::CommandBuffer cmd, vk::ImageLayout use_layout,
            vk::PipelineStageFlags use_stage = vk::PipelineStageFlagBits::eAllCommands,
            vk::AccessFlags use_access = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite) {
        if(vk_image_layout_ == vk::ImageLayout::eGeneral) use_layout = vk::ImageLayout::eGeneral;
        UseOptimalLayout(cmd, use_layout, use_stage, use_access);
    }

    FORCEINLINE vk::ImageView GetImageView () {
        // Get the image view used by default for the texture. Always recommended for read-only uses.
        return vk_default_image_view_;
    }

    FORCEINLINE vk::ImageView GetReadWriteImageView () {
        // CubeMap / 2DArray: arrayed 2D view over all layers (RWTexture2DArray access;
        // mip 0 only, storage images require levelCount == 1, VUID-VkDescriptorImageInfo-01979)
        // Other types: Mip0, Layer0. (Including 2D / 3D textures)
        if (GetType() == RHITextureType::kCube || GetType() == RHITextureType::k2DArray) {
            return vk_array_image_view_;
        }
        if (GetArrayLayers() == 1 && GetMipLevels() == 1) return vk_default_image_view_;
        return vk_layer_image_views_[0]; // (mip 0, layer 0)
    }

    FORCEINLINE vk::ImageView GetImageViewForLayer (uint32_t layer, uint32_t mip_level = 0) {
        assert(layer < GetArrayLayers());
        assert(mip_level < GetMipLevels());
        if (GetArrayLayers() == 1 && GetMipLevels() == 1) return vk_default_image_view_;
        return vk_layer_image_views_[layer + mip_level * GetArrayLayers()];
    }

    FORCEINLINE vk::ImageAspectFlags GetImageAspect () {
        return vk_aspect_;
    }

    void * GetAPIHandle() const override ;
    
    void ImportFromHandle (vk::Image image_handle, vk::ImageLayout imported_layout) ;

    void SetName(const std::string& name) override;

    friend class VulkanRHI;
protected:

    void CreateDefaultImageViews () ;

    vk::Image vk_image_ {};

    // This is essentially handled by the VulkanRHI (only)
    vk::ImageLayout vk_image_layout_ {};

    // Default image view that will be used most of the time
    vk::ImageView vk_default_image_view_;
    // An arrayed (e2DArray) texture view specially created for cube / 2DArray
    // textures, for RW access over all layers (see GetReadWriteImageView)
    vk::ImageView vk_array_image_view_;

    std::vector<vk::ImageView> vk_layer_image_views_ {};
    vk::ImageAspectFlags vk_aspect_ {};
    vma::Allocation allocation_ {};

    // Submitted command stages accessing this texture
    vk::PipelineStageFlags using_stages {};
    // Submitted command accesses on this texture
    vk::AccessFlags using_accesses {};
};

MI_NAMESPACE_END

#endif //MIRENDERERDEV_VK_TEXTURE_H
