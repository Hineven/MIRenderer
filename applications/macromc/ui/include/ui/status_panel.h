/*
 * Created: 2026/10/31
 * Author:  hineven
 * See LICENSE for licensing.
 */

#ifndef MACROMC_UI_STATUS_PANEL_H
#define MACROMC_UI_STATUS_PANEL_H

#include <functional>
#include <string>

#include "ui/ui_host.h"
#include "ui/ui_panel.h"

namespace macromc::ui {

// One-line status overlay; rebuilt only when the formatted line changes.
class StatusPanel : public UiPanel {
public:
    using Provider = std::function<UiStatus()>;

    void SetProvider(Provider provider);
    void Tick() override;
    void Build(UiBuilder& builder) override;

private:
    Provider provider_;
    std::string text_;
};

} // namespace macromc::ui

#endif // MACROMC_UI_STATUS_PANEL_H
