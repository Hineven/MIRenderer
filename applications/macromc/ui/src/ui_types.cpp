/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "ui/ui_types.h"

namespace macromc::ui {

UiTheme::UiTheme() {
    colors[static_cast<int>(UiColor::kText)]         = {0.90f, 0.90f, 0.92f, 1.00f};
    colors[static_cast<int>(UiColor::kDim)]          = {0.58f, 0.58f, 0.62f, 1.00f};
    colors[static_cast<int>(UiColor::kWarning)]      = {1.00f, 0.78f, 0.30f, 1.00f};
    colors[static_cast<int>(UiColor::kError)]        = {1.00f, 0.42f, 0.42f, 1.00f};
    colors[static_cast<int>(UiColor::kAccent)]       = {0.42f, 0.80f, 1.00f, 1.00f};
    colors[static_cast<int>(UiColor::kButton)]       = {0.26f, 0.26f, 0.30f, 1.00f};
    colors[static_cast<int>(UiColor::kButtonHover)]  = {0.33f, 0.33f, 0.38f, 1.00f};
    colors[static_cast<int>(UiColor::kButtonActive)] = {0.20f, 0.20f, 0.24f, 1.00f};
    colors[static_cast<int>(UiColor::kPanel)]        = {0.12f, 0.12f, 0.14f, 0.96f};
    colors[static_cast<int>(UiColor::kInput)]        = {0.07f, 0.07f, 0.09f, 1.00f};
    colors[static_cast<int>(UiColor::kBorder)]       = {0.28f, 0.28f, 0.33f, 1.00f};
    colors[static_cast<int>(UiColor::kScrollbar)]    = {0.34f, 0.34f, 0.40f, 1.00f};
    colors[static_cast<int>(UiColor::kWindowBg)]     = {0.10f, 0.10f, 0.12f, 0.96f};
}

} // namespace macromc::ui
