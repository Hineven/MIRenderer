/*
 * Created: 2026/4/22
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include <cstring>

#include <renderer/mi_renderer_export.h>

#include <rdg/rdg_resource.h>
#include <rhi/rhi.h>
#include <rhi/rhi_buffer.h>
#include <rhi/rhi_texture.h>

MI_NAMESPACE_BEGIN

RendererExports::RendererExports() = default;

RendererExports::~RendererExports() = default;

RDGResource* RendererExports::Get(const std::string& export_id) const {
    auto it = exportable_resources_.find(export_id);
    if (it == exportable_resources_.end()) return nullptr;
    return it->second.Raw();
}

bool RendererExports::RequestExport(const std::string& export_id) const {
    auto it = exportable_resources_.find(export_id);
    if (it == exportable_resources_.end() || !it->second) return false;
    it->second->SetExport();
    return true;
}

void RendererExports::RegisterResource(const std::string& export_id, RDGResource* resource) {
    exportable_resources_[export_id] = resource;
}

bool ReadbackRDGTextureToBytes(
    RDGTexture* rdg_tex,
    PixelFormatType fmt,
    std::vector<std::byte>& out_bytes,
    uint32_t& out_w,
    uint32_t& out_h
) {
    if (!rdg_tex) return false;
    auto tex = rdg_tex->GetRHI();
    if (!tex) return false;
    if (!(tex->GetUsage() & RHITextureUsageFlagBits::kTransferSrc)) {
        MI_WARN("ReadbackRDGTextureToBytes: texture does not have kTransferSrc usage, cannot read back.");
        return false;
    }

    auto& rhi = RHI::Get();
    auto& queue = rhi.GetGraphicsCommandQueue();
    mi_check(tex->GetDepth() == 1,
        "ReadbackRDGTextureToBytes: 3D texture readback is not supported yet "
        "(texture '{}' has depth {}).", rdg_tex->GetName(), tex->GetDepth());

    const uint32_t w = tex->GetWidth();
    const uint32_t h = tex->GetHeight();
    const size_t bpp = GetPixelFormatBytesPerPixel(fmt);
    const size_t byte_size = size_t(w) * size_t(h) * bpp;
    auto readback = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kReadback);

    queue.MemoryBarrier();
    queue.TextureBarrier(tex, RHITextureLayoutType::kTransferSrcOptimal,
        RHIPipelineStageFlagBits::kAll, RHIPipelineStageFlagBits::kAll,
        RHIGPUAccessFlagBits::kNone, RHIGPUAccessFlagBits::kRead);
    queue.CopyTextureToBuffer(tex, readback.Raw());
    rdg_tex->Use(
        RHIPipelineStageFlagBits::kTransfer,
        RHIGPUAccessFlagBits::kTransferRead,
        RHITextureLayoutType::kTransferSrcOptimal
    );
    queue.MemoryBarrier();
    queue.WaitForIdle("Readback RDGTexture");

    out_bytes.resize(byte_size);
    void* ptr = readback->Map();
    if (ptr && byte_size > 0) std::memcpy(out_bytes.data(), ptr, byte_size);
    readback->Unmap();
    out_w = w;
    out_h = h;
    return true;
}

bool ReadbackRDGBufferToBytes(RDGBuffer* rdg_buf, std::vector<std::byte>& out_bytes) {
    if (!rdg_buf) return false;
    auto span = rdg_buf->GetRHI();
    if (!span.IsValid()) return false;

    size_t byte_size = rdg_buf->GetAllocationSize();
    if (byte_size == 0 || byte_size > span.size) byte_size = span.size;
    if (byte_size == 0) return false;

    auto& rhi = RHI::Get();
    auto& queue = rhi.GetGraphicsCommandQueue();
    auto readback = rhi.CreateBuffer(byte_size, RHIBufferUsageFlagBits::kReadback);
    queue.MemoryBarrier();
    queue.CopyBuffer(span, RHIBufferSpan{readback.Raw(), 0, byte_size});
    rdg_buf->Use(RHIPipelineStageFlagBits::kTransfer, RHIGPUAccessFlagBits::kTransferRead);
    queue.MemoryBarrier();
    queue.WaitForIdle("Readback RDGBuffer");

    out_bytes.resize(byte_size);
    void* ptr = readback->Map();
    if (ptr && byte_size > 0) std::memcpy(out_bytes.data(), ptr, byte_size);
    readback->Unmap();
    return true;
}

MI_NAMESPACE_END
