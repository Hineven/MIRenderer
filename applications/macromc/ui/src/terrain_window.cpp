/*
 * Created: 2026/11/27
 * Author:  hineven
 * See LICENSE for licensing.
 */

// The terrain tab: a map of the macro terrain with a readout under the
// cursor, and teleporting to a point picked on the map.

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

#include "imgui_renderer.h"
#include "terrain_map.h"
#include "ui/debug_ui.h"
#include "widgets.h"

namespace macromc::ui {

namespace {

// Longest side of the map image, in pixels. A larger widget stretches it.
constexpr int kMaxImageSide = 900;
// Narrowest view, in meters.
constexpr double kMinWidthM = 2000.0;
// Height the legend takes under the map.
constexpr float kLegendHeight = 46.0f;
// Height the readout and the teleport controls take under the map.
constexpr float kReadoutHeight = 172.0f;
// Seconds between two drawings of the map while it follows the player, who
// moves it every frame.
constexpr double kFollowRedrawSeconds = 1.0 / 30.0;

// Distance of grid lines in meters, a power of ten times 1, 2 or 5, so that
// they are at least about 70 pixels apart.
double GridSpacing(double meters_per_px) {
    const double rough = meters_per_px * 70.0;
    const double power = std::pow(10.0, std::floor(std::log10(std::max(rough, 1.0))));
    const double fraction = rough / power;
    return (fraction <= 1.0 ? 1.0 : fraction <= 2.0 ? 2.0 : fraction <= 5.0 ? 5.0 : 10.0) * power;
}

// A round length of at most `target_px` pixels, for the scale bar.
double ScaleBarLength(double meters_per_px, double target_px) {
    const double wanted = meters_per_px * target_px;
    const double power = std::pow(10.0, std::floor(std::log10(std::max(wanted, 1.0))));
    for (const double nice : {5.0, 2.0, 1.0}) {
        if (nice * power <= wanted) return nice * power;
    }
    return power;
}

std::string FormatKm(double meters) {
    // A grid line on the origin may come out as negative zero.
    if (meters == 0.0) meters = 0.0;
    if (meters != 0.0 && std::abs(meters) < 1000.0) return std::format("{:g} m", meters);
    return std::format("{:g} km", meters / 1000.0);
}

// Two label and value pairs per row.
void ReadoutTable(const char* id, const std::vector<TerrainMap::SampleValue>& values) {
    if (!ImGui::BeginTable(id, 4)) return;
    const auto cell = [](const TerrainMap::SampleValue& value) {
        ImGui::TableNextColumn();
        ImGui::TextDisabled("%s", value.label);
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(value.value.c_str());
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("%s", value.tooltip);
        }
    };
    for (size_t i = 0; i < values.size(); i += 2) {
        ImGui::TableNextRow();
        cell(values[i]);
        if (i + 1 < values.size()) cell(values[i + 1]);
    }
    ImGui::EndTable();
}

} // namespace

void DebugUi::SetTerrainView(double x, double z, double width_m) {
    TerrainState& terrain = terrain_;
    terrain.follow_player = false;
    terrain.center_x = x;
    terrain.center_z = z;
    terrain.width_m = width_m;
}

bool DebugUi::SetTerrainLayer(std::string_view name) {
    const auto layer = TerrainMap::ParseLayer(name);
    if (!layer) return false;
    terrain_.layer = static_cast<int>(*layer);
    return true;
}

bool DebugUi::TeleportToTerrain(double x, double z, std::optional<float> altitude_m,
                                std::optional<float> pitch_deg) {
    TerrainState& terrain = terrain_;
    if (!terrain.map || !on_teleport) return false;
    const TerrainMap::Sample sample = terrain.map->SampleAt(x, z);
    // Above the ground, or above the water when the point is flooded.
    const double ground = std::max(sample.height_m, sample.water_level_m);
    on_teleport(glm::dvec3(x, ground + altitude_m.value_or(terrain.arrive_altitude_m), z),
                terrain.arrive_face_north ? std::optional<float>(0.0f) : std::nullopt,
                glm::radians(pitch_deg.value_or(terrain.arrive_pitch_deg)));
    return true;
}

void DebugUi::TeleportToTarget() {
    if (!terrain_.has_target) return;
    const double x = terrain_.target_x;
    const double z = terrain_.target_z;
    if (TeleportToTerrain(x, z, std::nullopt, std::nullopt)) terrain_.follow_player = true;
}

void DebugUi::DrawTerrainTab(const DebugSnapshot& snapshot) {
    TerrainState& terrain = terrain_;
    const widgets::Palette& palette = widgets::GetPalette();

    // A new terrain: drop the map of the old one.
    if (snapshot.terrain != terrain.data) {
        terrain.data = snapshot.terrain;
        terrain.map.reset();
        terrain.rendered_valid = false;
        if (terrain.data) terrain.map = std::make_unique<TerrainMap>(terrain.data);
    }
    if (!terrain.map) {
        ImGui::TextDisabled("The macro terrain is being loaded or generated.");
        return;
    }
    const MacroTerrainConfig& config = terrain.data->GetConfig();
    const double domain = config.domain_extent_m;
    const TerrainMap::Layer layer = static_cast<TerrainMap::Layer>(terrain.layer);

    // The controls. The view starts over the whole domain.
    if (terrain.width_m <= 0.0) {
        terrain.width_m = domain;
        terrain.center_x = config.domain_center_x_m;
        terrain.center_z = config.domain_center_z_m;
    }
    ImGui::SetNextItemWidth(190.0f);
    if (ImGui::BeginCombo("##layer", TerrainMap::LayerName(layer))) {
        for (int i = 0; i < TerrainMap::kLayerCount; ++i) {
            const bool selected = i == terrain.layer;
            if (ImGui::Selectable(TerrainMap::LayerName(static_cast<TerrainMap::Layer>(i)),
                                  selected)) {
                terrain.layer = i;
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("What the map colors.");
    }
    ImGui::SameLine();
    ImGui::Checkbox("Follow player", &terrain.follow_player);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Center the map on the player and keep following it.");
    }
    if (ImGui::Button("Whole domain")) {
        terrain.follow_player = false;
        terrain.center_x = config.domain_center_x_m;
        terrain.center_z = config.domain_center_z_m;
        terrain.width_m = domain;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("The whole generated terrain, 500 km wide.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Player")) terrain.follow_player = true;
    ImGui::SameLine();
    if (ImGui::Button("Zoom in")) terrain.width_m = std::max(terrain.width_m / 1.5, kMinWidthM);
    ImGui::SameLine();
    if (ImGui::Button("Zoom out")) terrain.width_m = std::min(terrain.width_m * 1.5, domain * 1.5);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("At most one and a half times the domain.");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s wide", FormatKm(terrain.width_m).c_str());

    terrain.width_m = std::clamp(terrain.width_m, kMinWidthM, domain * 1.5);
    if (terrain.follow_player) {
        terrain.center_x = snapshot.camera.position.x;
        terrain.center_z = snapshot.camera.position.z;
    }

    bool cursor_on_map = false;
    double cursor_x = 0.0;
    double cursor_z = 0.0;

    // The map.
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    ImGui::BeginChild("map", ImVec2(avail.x, std::max(avail.y - kLegendHeight - kReadoutHeight, 96.0f)),
                      ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    {
        const ImVec2 canvas = ImGui::GetContentRegionAvail();
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 canvas_max(origin.x + canvas.x, origin.y + canvas.y);
        const bool laid_out = canvas.x > 1.0f && canvas.y > 1.0f;
        terrain.widget_valid = laid_out;
        terrain.widget_x = origin.x;
        terrain.widget_y = origin.y;
        terrain.widget_w = canvas.x;
        terrain.widget_h = canvas.y;

        // The image is capped in size and stretched over the widget. It is
        // drawn again when the layer, its size, the readiness of the map or
        // the view changed. While the map follows the player, the view moves
        // every frame: it is then redrawn at intervals.
        ImTextureID texture = 0;
        if (laid_out) {
            const float scale =
                std::min(1.0f, static_cast<float>(kMaxImageSide) / std::max(canvas.x, canvas.y));
            terrain.image.Resize(static_cast<int>(canvas.x * scale),
                                 static_cast<int>(canvas.y * scale));
            const bool ready = terrain.map->IsReady();
            bool redraw = !terrain.rendered_valid || terrain.rendered_layer != terrain.layer ||
                          terrain.rendered_image_width != terrain.image.GetWidth() ||
                          terrain.rendered_image_height != terrain.image.GetHeight() ||
                          terrain.rendered_ready != ready ||
                          terrain.rendered_width_m != terrain.width_m;
            if (!redraw && (terrain.rendered_center_x != terrain.center_x ||
                            terrain.rendered_center_z != terrain.center_z)) {
                redraw = !terrain.follow_player || ui_time_ - terrain.last_render_time >= kFollowRedrawSeconds;
            }
            if (redraw) {
                terrain.map->Render(terrain.image, layer, terrain.center_x, terrain.center_z,
                                    terrain.width_m);
                terrain.image.Publish();
                terrain.rendered_valid = true;
                terrain.rendered_layer = terrain.layer;
                terrain.rendered_image_width = terrain.image.GetWidth();
                terrain.rendered_image_height = terrain.image.GetHeight();
                terrain.rendered_center_x = terrain.center_x;
                terrain.rendered_center_z = terrain.center_z;
                terrain.rendered_width_m = terrain.width_m;
                terrain.rendered_ready = ready;
                terrain.last_render_time = ui_time_;
            }
            texture = renderer_->AcquireTexture(terrain.image);
        }
        // The overlays are placed over the image, so they take its view.
        const double center_x = terrain.rendered_valid ? terrain.rendered_center_x : terrain.center_x;
        const double center_z = terrain.rendered_valid ? terrain.rendered_center_z : terrain.center_z;
        const double width_m = terrain.rendered_valid ? terrain.rendered_width_m : terrain.width_m;
        const double meters_per_px = width_m / std::max(static_cast<double>(canvas.x), 1.0);
        // Between world meters and screen pixels of the map.
        const auto world_x = [&](float px) {
            return center_x +
                   (static_cast<double>(px) - origin.x - canvas.x * 0.5) * meters_per_px;
        };
        const auto world_z = [&](float py) {
            return center_z +
                   (static_cast<double>(py) - origin.y - canvas.y * 0.5) * meters_per_px;
        };
        const auto pixel_x = [&](double x) {
            return static_cast<float>(origin.x + canvas.x * 0.5 + (x - center_x) / meters_per_px);
        };
        const auto pixel_y = [&](double z) {
            return static_cast<float>(origin.y + canvas.y * 0.5 + (z - center_z) / meters_per_px);
        };
        const auto pick = [&] {
            terrain.target_x = world_x(ImGui::GetIO().MousePos.x);
            terrain.target_z = world_z(ImGui::GetIO().MousePos.y);
            terrain.has_target = true;
        };

        ImGui::InvisibleButton("map", canvas);
        const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
        ImGuiIO& io = ImGui::GetIO();
        const ImVec2 mouse = io.MousePos;

        // The wheel zooms about the cursor, or about the player while following.
        if (hovered && io.MouseWheel != 0.0f) {
            const double new_width =
                std::clamp(width_m * std::pow(1.25, -static_cast<double>(io.MouseWheel)),
                           kMinWidthM, domain * 1.5);
            if (!terrain.follow_player) {
                const double anchor_x = world_x(mouse.x);
                const double anchor_z = world_z(mouse.y);
                const double ratio = new_width / width_m;
                terrain.center_x = anchor_x + (center_x - anchor_x) * ratio;
                terrain.center_z = anchor_z + (center_z - anchor_z) * ratio;
            }
            terrain.width_m = new_width;
        }
        // The left button: a drag pans, a click picks the target.
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            terrain.dragging = true;
            terrain.moved = false;
            terrain.press_x = mouse.x;
            terrain.press_y = mouse.y;
        }
        if (terrain.dragging) {
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                terrain.dragging = false;
                if (!terrain.moved) pick();
            } else if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                if (!terrain.moved &&
                    std::hypot(mouse.x - terrain.press_x, mouse.y - terrain.press_y) > 4.0f) {
                    // Panning leaves the player.
                    terrain.moved = true;
                    terrain.follow_player = false;
                }
                if (terrain.moved) {
                    terrain.center_x -= static_cast<double>(io.MouseDelta.x) * meters_per_px;
                    terrain.center_z -= static_cast<double>(io.MouseDelta.y) * meters_per_px;
                }
            }
        }
        // A double click teleports as well. Its first click did the picking.
        // The release of the second one must not pick again: the map has
        // moved to the player by then, so the cursor points elsewhere.
        if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            pick();
            TeleportToTarget();
            terrain.dragging = false;
        }

        ImDrawList* draw_list = ImGui::GetWindowDrawList();
        if (laid_out) {
            if (texture) {
                // The outermost texel centers: the linear filter must not
                // wrap around at the edges.
                const ImVec2 uv0(0.5f / static_cast<float>(terrain.image.GetWidth()),
                                 0.5f / static_cast<float>(terrain.image.GetHeight()));
                draw_list->AddImage(texture, origin, canvas_max, uv0,
                                    ImVec2(1.0f - uv0.x, 1.0f - uv0.y));
            } else {
                draw_list->AddRectFilled(origin, canvas_max,
                                         ImGui::GetColorU32(palette.plot_background));
            }
        }
        cursor_on_map = laid_out && hovered;
        if (cursor_on_map) {
            cursor_x = world_x(mouse.x);
            cursor_z = world_z(mouse.y);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_DelayNormal)) {
                ImGui::SetTooltip(
                    "Drag to pan, wheel to zoom about the cursor.\n"
                    "Click picks the teleport target, double click teleports to it.");
            }
        }

        // Overlays over the image.
        const ImU32 grid_color = ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.20f));
        const ImU32 text_color = ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.9f));
        const ImU32 outline_color = ImGui::GetColorU32(ImVec4(0.0f, 0.0f, 0.0f, 0.7f));
        const auto outlined_text = [&](const ImVec2& position, const char* text) {
            draw_list->AddText(ImVec2(position.x + 1.0f, position.y + 1.0f), outline_color, text);
            draw_list->AddText(position, text_color, text);
        };
        draw_list->PushClipRect(origin, canvas_max, true);

        // The grid with coordinates. North is up, so z grows downward. The
        // labels of the horizontal lines sit under the top row, where the
        // vertical lines are labelled, and above the scale bar.
        const double spacing = GridSpacing(meters_per_px);
        const float text_height = ImGui::GetTextLineHeight();
        const float label_y_min = origin.y + text_height + 3.0f;
        const float label_y_max = canvas_max.y - 32.0f - text_height;
        for (double x = std::ceil(world_x(origin.x) / spacing) * spacing;
             x < world_x(canvas_max.x); x += spacing) {
            const float px = pixel_x(x);
            draw_list->AddLine(ImVec2(px, origin.y), ImVec2(px, canvas_max.y), grid_color);
            outlined_text(ImVec2(px + 2.0f, origin.y + 2.0f), FormatKm(x).c_str());
        }
        for (double z = std::ceil(world_z(origin.y) / spacing) * spacing;
             z < world_z(canvas_max.y); z += spacing) {
            const float py = pixel_y(z);
            draw_list->AddLine(ImVec2(origin.x, py), ImVec2(canvas_max.x, py), grid_color);
            outlined_text(ImVec2(origin.x + 3.0f, std::clamp(py + 2.0f, label_y_min, label_y_max)),
                          FormatKm(z).c_str());
        }
        // The domain and the origin.
        const double half = domain * 0.5;
        draw_list->AddRect(
            ImVec2(pixel_x(config.domain_center_x_m - half),
                   pixel_y(config.domain_center_z_m - half)),
            ImVec2(pixel_x(config.domain_center_x_m + half),
                   pixel_y(config.domain_center_z_m + half)),
            ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.6f)));
        draw_list->AddCircle(ImVec2(pixel_x(0.0), pixel_y(0.0)), 3.0f, text_color);
        outlined_text(ImVec2(pixel_x(0.0) + 5.0f, pixel_y(0.0) - 7.0f), "0, 0");

        // The camera bookmarks.
        for (const glm::dvec3& position : snapshot.bookmark_positions) {
            const ImVec2 at(pixel_x(position.x), pixel_y(position.z));
            draw_list->AddQuadFilled(ImVec2(at.x, at.y - 4.0f), ImVec2(at.x + 4.0f, at.y),
                                     ImVec2(at.x, at.y + 4.0f), ImVec2(at.x - 4.0f, at.y),
                                     ImGui::GetColorU32(palette.accent));
        }

        // The player: a wedge along the view direction, in a view cone.
        {
            const ImVec2 at(pixel_x(snapshot.camera.position.x),
                            pixel_y(snapshot.camera.position.z));
            // Forward on the map: x to the right, z downward.
            const float yaw = glm::radians(snapshot.camera.yaw_degrees);
            const ImVec2 forward(std::sin(yaw), -std::cos(yaw));
            const ImVec2 side(-forward.y, forward.x);
            const auto cone = [&](float offset) {
                const float angle = yaw + offset;
                return ImVec2(at.x + std::sin(angle) * 30.0f, at.y - std::cos(angle) * 30.0f);
            };
            draw_list->AddTriangleFilled(at, cone(-0.62f), cone(0.62f),
                                         ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.16f)));
            const ImVec2 tip(at.x + forward.x * 9.0f, at.y + forward.y * 9.0f);
            const ImVec2 left(at.x - forward.x * 5.0f + side.x * 5.0f,
                              at.y - forward.y * 5.0f + side.y * 5.0f);
            const ImVec2 right(at.x - forward.x * 5.0f - side.x * 5.0f,
                               at.y - forward.y * 5.0f - side.y * 5.0f);
            draw_list->AddTriangleFilled(tip, left, right,
                                         ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)));
            draw_list->AddTriangle(tip, left, right, outline_color);
        }

        // The target: a crosshair.
        if (terrain.has_target) {
            const ImVec2 at(pixel_x(terrain.target_x), pixel_y(terrain.target_z));
            const ImU32 warning = ImGui::GetColorU32(palette.warning);
            draw_list->AddLine(ImVec2(at.x - 9.0f, at.y), ImVec2(at.x - 3.0f, at.y), warning, 2.0f);
            draw_list->AddLine(ImVec2(at.x + 3.0f, at.y), ImVec2(at.x + 9.0f, at.y), warning, 2.0f);
            draw_list->AddLine(ImVec2(at.x, at.y - 9.0f), ImVec2(at.x, at.y - 3.0f), warning, 2.0f);
            draw_list->AddLine(ImVec2(at.x, at.y + 3.0f), ImVec2(at.x, at.y + 9.0f), warning, 2.0f);
            draw_list->AddCircle(at, 6.0f, warning);
        }
        draw_list->PopClipRect();

        // Scale bar and compass, over the clipped overlays.
        if (laid_out) {
            const double bar = ScaleBarLength(meters_per_px, 110.0);
            const float bar_px = static_cast<float>(bar / meters_per_px);
            const ImVec2 bar_min(origin.x + 8.0f, canvas_max.y - 14.0f);
            const ImVec2 bar_max(bar_min.x + bar_px, bar_min.y + 4.0f);
            draw_list->AddRectFilled(ImVec2(bar_min.x - 2.0f, bar_min.y - 16.0f),
                                     ImVec2(bar_max.x + 2.0f, bar_max.y + 2.0f), outline_color);
            draw_list->AddRectFilled(bar_min, bar_max, text_color);
            draw_list->AddText(ImVec2(bar_min.x, bar_min.y - 14.0f), text_color,
                               FormatKm(bar).c_str());
            // Under the row of the vertical lines' labels.
            const ImVec2 north(canvas_max.x - 14.0f, origin.y + 28.0f);
            draw_list->AddLine(ImVec2(north.x, north.y + 8.0f), ImVec2(north.x, north.y - 4.0f),
                               text_color, 2.0f);
            draw_list->AddTriangleFilled(ImVec2(north.x, north.y - 10.0f),
                                         ImVec2(north.x - 4.0f, north.y - 3.0f),
                                         ImVec2(north.x + 4.0f, north.y - 3.0f), text_color);
            draw_list->AddText(ImVec2(north.x - 3.0f, north.y + 10.0f), text_color, "N");
        }
        if (laid_out && !terrain.map->IsReady()) {
            outlined_text(ImVec2(origin.x + 6.0f, canvas_max.y - 32.0f),
                          "building the reduced copies of the planes; the map shimmers until then");
        }
    }
    ImGui::EndChild();

    // The legend of the layer.
    if (TerrainMap::HasRamp(layer)) {
        ImDrawList* draw_list = ImGui::GetWindowDrawList();
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float text_height = ImGui::GetTextLineHeight();
        std::string low;
        std::string high;
        terrain.map->RangeText(layer, low, high);
        const float bar_width = std::max(
            ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(low.c_str()).x -
                ImGui::CalcTextSize(high.c_str()).x - 28.0f,
            20.0f);
        for (int i = 0; i < 64; ++i) {
            const float x0 = at.x + 12.0f + bar_width * static_cast<float>(i) / 64.0f;
            draw_list->AddRectFilled(
                ImVec2(x0, at.y + 4.0f),
                ImVec2(x0 + bar_width / 64.0f + 1.0f, at.y + text_height - 1.0f),
                terrain.map->RampColor(layer, i, 64));
        }
        ImGui::TextDisabled("%s", low.c_str());
        ImGui::SameLine(at.x - ImGui::GetWindowPos().x + 12.0f + bar_width + 8.0f);
        ImGui::TextDisabled("%s", high.c_str());
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("%s, from %s to %s.", TerrainMap::LayerName(layer), low.c_str(),
                              high.c_str());
        }
    } else if (TerrainMap::EntryCount(layer) > 0) {
        // The entries wrap at the edge of the window.
        const ImGuiStyle& style = ImGui::GetStyle();
        const float right = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - style.WindowPadding.x -
                            (ImGui::GetScrollMaxY() > 0.0f ? style.ScrollbarSize : 0.0f);
        for (int i = 0; i < TerrainMap::EntryCount(layer); ++i) {
            const char* name = TerrainMap::EntryName(layer, i);
            if (i > 0) {
                const float next = ImGui::GetItemRectMax().x + style.ItemSpacing.x + 11.0f +
                                   ImGui::CalcTextSize(name).x;
                if (next <= right) ImGui::SameLine(0.0f, style.ItemSpacing.x);
            }
            widgets::LegendSwatch(TerrainMap::EntryColor(layer, i), name);
        }
    } else {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled(
            "Shaded elevation. Blue is water, darker is deeper; the rivers follow the drainage area.");
        ImGui::PopTextWrapPos();
    }

    // The readout: under the cursor, else at the target, else at the player.
    ImGui::Separator();
    const char* point = "player";
    ImVec4 point_color = palette.good;
    double point_x = snapshot.camera.position.x;
    double point_z = snapshot.camera.position.z;
    if (terrain.has_target) {
        point = "target";
        point_color = palette.warning;
        point_x = terrain.target_x;
        point_z = terrain.target_z;
    }
    if (cursor_on_map) {
        point = "cursor";
        point_color = palette.accent;
        point_x = cursor_x;
        point_z = cursor_z;
    }
    const TerrainMap::Sample sample = terrain.map->SampleAt(point_x, point_z);
    ImGui::TextColored(point_color, "%s", point);
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::Text("x %.1f   z %.1f", point_x, point_z);
    if (cursor_on_map) {
        ImGui::SameLine(0.0f, 8.0f);
        ImGui::TextDisabled("cell %d, %d", static_cast<int>(std::lround(sample.grid_i)),
                            static_cast<int>(std::lround(sample.grid_j)));
        if (!sample.inside) {
            ImGui::SameLine(0.0f, 8.0f);
            ImGui::TextColored(palette.warning, "outside the domain");
        }
    }
    ReadoutTable("terrain_readout", TerrainMap::SampleValues(sample));

    // How the player arrives at the target.
    ImGui::SetNextItemWidth(88.0f);
    ImGui::InputFloat("altitude", &terrain.arrive_altitude_m, 0.0f, 0.0f, "%.0f");
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Meters above the ground, or above the water, at which the player arrives.");
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(104.0f);
    ImGui::SliderFloat("pitch", &terrain.arrive_pitch_deg, -90.0f, 0.0f, "%.0f deg");
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("View angle the player arrives with. 0 looks to the horizon.");
    }
    ImGui::SameLine();
    ImGui::Checkbox("face north", &terrain.arrive_face_north);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("On: the player looks north, toward -z.\nOff: the view direction stays.");
    }
    ImGui::BeginDisabled(!terrain.has_target);
    ImGui::SameLine();
    const bool teleport = ImGui::Button("Teleport");
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Move the player to the target. Double clicking the map does the same.");
    }
    if (teleport) TeleportToTarget();
}

} // namespace macromc::ui
