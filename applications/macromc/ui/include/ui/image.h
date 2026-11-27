/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_IMAGE_H
#define MACROMC_UI_IMAGE_H

#include <cstdint>
#include <vector>

namespace macromc::ui {

// An RGBA8 pixel block that the debug UI draws as a texture. The UI thread
// writes the pixels and calls Publish(); the frame submission then carries an
// immutable copy to the render thread, which uploads it.
class UiImage {
public:
    UiImage();
    ~UiImage();
    UiImage(const UiImage&) = delete;
    UiImage& operator=(const UiImage&) = delete;

    // (Re)allocates the block and fills it with black. A size change gives the
    // block a new texture on the render thread.
    void Resize(int width, int height);
    // The pixels changed; the next EndFrame() hands a copy to the renderer.
    void Publish();

    // Row-major, one uint32 per pixel: 0xAABBGGRR.
    uint32_t* Pixels() { return pixels_.data(); }
    const uint32_t* Pixels() const { return pixels_.data(); }
    int GetWidth() const { return width_; }
    int GetHeight() const { return height_; }
    // Identifies the block's texture. Unique for the lifetime of the object.
    uint64_t GetId() const { return id_; }
    // Number of Publish() calls so far.
    uint64_t GetRevision() const { return revision_; }

private:
    uint64_t id_ = 0;
    std::vector<uint32_t> pixels_;
    int width_ = 0;
    int height_ = 0;
    uint64_t revision_ = 0;
};

// Packs sRGB channels into the pixel layout of UiImage.
inline uint32_t PackRgba(int red, int green, int blue, int alpha = 255) {
    return static_cast<uint32_t>(red) | (static_cast<uint32_t>(green) << 8) |
           (static_cast<uint32_t>(blue) << 16) | (static_cast<uint32_t>(alpha) << 24);
}

} // namespace macromc::ui

#endif // MACROMC_UI_IMAGE_H
