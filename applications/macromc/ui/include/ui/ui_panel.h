/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_PANEL_H
#define MACROMC_UI_PANEL_H

#include "ui/ui_node.h"

namespace macromc::ui {

class UiHost;
class UiBuilder;

// A panel describes its UI in Build() and rebuilds only when invalidated.
class UiPanel {
public:
    virtual ~UiPanel() = default;

    // Consume model changes here; call Invalidate() when the view is stale.
    virtual void Tick() {}

    // The builder is only valid for the duration of this call.
    virtual void Build(UiBuilder& builder) = 0;

    void Invalidate() { dirty_ = true; }
    bool IsDirty() const { return dirty_; }
    void ClearDirty() { dirty_ = false; }

    bool IsVisible() const { return visible_; }
    void SetVisible(bool visible) {
        if (visible_ != visible) {
            visible_ = visible;
            if (visible_) dirty_ = true;
        }
    }

    UiHost* GetHost() const { return host_; }
    const UiNode& GetRoot() const { return root_; }

protected:
    UiNode root_;
    bool dirty_ = true;
    bool visible_ = true;

private:
    UiHost* host_ = nullptr;
    friend class UiHost;
};

} // namespace macromc::ui

#endif // MACROMC_UI_PANEL_H
