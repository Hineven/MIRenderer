/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/image.h"

#include <algorithm>
#include <atomic>

namespace macromc::ui {

namespace {

std::atomic<uint64_t> g_next_image_id {1};

} // namespace

UiImage::UiImage() : id_(g_next_image_id.fetch_add(1)) {}

UiImage::~UiImage() = default;

void UiImage::Resize(int width, int height) {
    width = std::max(width, 1);
    height = std::max(height, 1);
    if (width == width_ && height == height_ && !pixels_.empty()) return;
    width_ = width;
    height_ = height;
    pixels_.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0u);
    // The new block differs from whatever the render thread holds.
    ++revision_;
}

void UiImage::Publish() {
    ++revision_;
}

} // namespace macromc::ui
