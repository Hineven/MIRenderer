/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_LAYOUT_H
#define MACROMC_UI_LAYOUT_H

#include <unordered_map>

#include "ui/ui_backend.h"
#include "ui/ui_host.h"
#include "ui/ui_node.h"

namespace macromc::ui {

// Computes absolute rects/clips; text measurement comes from the backend.
void LayoutTree(UiNode& root, IUiBackend& backend, const UiTheme& theme,
                std::unordered_map<UiId, UiWindowState>& windows);

} // namespace macromc::ui

#endif // MACROMC_UI_LAYOUT_H
