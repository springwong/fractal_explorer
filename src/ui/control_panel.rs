use crate::coloring::{ColorScheme, PresetPalettes};
use crate::export::{ExportResolution, VideoSettings};
use crate::fractals::{FractalType, MAX_ITERATIONS, MIN_ITERATIONS};
use egui::{Align2, Color32, FontId, Pos2, Rect, Rounding, Sense, Shape, Stroke, Vec2 as EguiVec2};
use glam::Vec2;

const SWATCH_SIZE: f32 = 48.0;
const SWATCH_GAP: f32 = 8.0;
const COLOR_PANEL_PAD: f32 = 10.0;
const COLOR_PANEL_COLUMNS: usize = 2;
const COLOR_PANEL_HEADER_HEIGHT: f32 = 24.0;

/// Action requested by the control panel
#[derive(Clone, Debug)]
pub enum PanelAction {
    None,
    ResizeCanvas,
    #[cfg(target_arch = "wasm32")]
    ToggleFullscreen,
    Export(ExportResolution),
    OpenPaletteEditor,
    SelectPreset(usize),
    ToggleLinkedMode,
    OpenFractalPicker,
    StartRecording(VideoSettings),
}

/// Persistent state for the video recording UI section
pub struct RecordingState {
    pub target_zoom_exp: f64,  // log10 of target zoom
    pub duration_secs: f64,
    pub fps: u32,
    pub resolution: ExportResolution,
    pub is_recording: bool,
}

impl Default for RecordingState {
    fn default() -> Self {
        Self {
            target_zoom_exp: 6.0, // 1e6
            duration_secs: 5.0,
            fps: 30,
            resolution: ExportResolution::HD1080p,
            is_recording: false,
        }
    }
}

/// Control panel UI state and rendering
pub struct ControlPanel;

impl ControlPanel {
    /// Show the control panel UI
    pub fn show(
        ctx: &egui::Context,
        fractal: &mut FractalType,
        color_scheme: &mut ColorScheme,
        max_iter: &mut u32,
        fps: f32,
        center: glam::DVec2,
        zoom: f64,
        rotation: f64,
        using_f64: bool,
        linked_mode: bool,
        linked_julia_c: Vec2,
        recording_state: &mut RecordingState,
    ) -> PanelAction {
        let mut action = PanelAction::None;

        egui::SidePanel::left("control_panel")
            .default_width(280.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("Fractal Explorer");
                    if ui.button("⟳").on_hover_text("Fix canvas size").clicked() {
                        action = PanelAction::ResizeCanvas;
                    }
                    #[cfg(target_arch = "wasm32")]
                    if draw_fullscreen_icon_button(ui) {
                        action = PanelAction::ToggleFullscreen;
                    }
                });
                ui.separator();

                // FPS display
                ui.horizontal(|ui| {
                    ui.label("FPS:");
                    ui.colored_label(
                        if fps > 55.0 {
                            egui::Color32::GREEN
                        } else if fps > 30.0 {
                            egui::Color32::YELLOW
                        } else {
                            egui::Color32::RED
                        },
                        format!("{:.1}", fps),
                    );
                });

                ui.separator();

                // Linked mode toggle
                ui.heading("Linked View");
                if ui.checkbox(&mut { linked_mode }, "Mandelbrot / Julia Split").changed() {
                    action = PanelAction::ToggleLinkedMode;
                }

                if linked_mode {
                    ui.label(format!("Julia c: ({:.4}, {:.4})", linked_julia_c.x, linked_julia_c.y));
                    ui.small("Hover Mandelbrot to update Julia c");
                    ui.separator();
                }

                // Fractal type selector (disabled in linked mode)
                if !linked_mode {
                    ui.add_space(4.0);
                    if draw_fractal_picker_button(ui, fractal) {
                        action = PanelAction::OpenFractalPicker;
                    }

                    // Parameter c (Julia, Nova)
                    let is_julia = matches!(fractal, FractalType::Julia { .. });
                    if let Some(c) = fractal.c_mut() {
                        ui.separator();
                        ui.label(if is_julia { "Julia Parameters:" } else { "Nova Parameters:" });
                        ui.add(egui::Slider::new(&mut c.x, -2.0..=2.0).text("c (real)"));
                        ui.add(egui::Slider::new(&mut c.y, -2.0..=2.0).text("c (imag)"));
                        if is_julia {
                            ui.label("Tip: Right-click to set c");
                        }
                    }
                }

                ui.separator();

                // Iterations
                ui.heading("Rendering");
                ui.add(
                    egui::Slider::new(max_iter, MIN_ITERATIONS..=MAX_ITERATIONS)
                        .text("Max Iterations")
                        .logarithmic(true),
                );

                ui.separator();

                // Camera info
                ui.heading("Camera");
                ui.label(format!("Center: ({:.6}, {:.6})", center.x, center.y));
                ui.label(format!("Zoom: {:.2e}", zoom));
                ui.label(format!("Rotation: {:.1}", rotation.to_degrees()));
                ui.horizontal(|ui| {
                    ui.label("Precision:");
                    if using_f64 {
                        ui.colored_label(egui::Color32::from_rgb(255, 200, 50), "f64 (perturbation)");
                    } else {
                        ui.colored_label(egui::Color32::GREEN, "f32");
                    }
                });

                ui.separator();

                // Export section
                ui.heading("Export");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Save PNG (1080p)").clicked() {
                        action = PanelAction::Export(ExportResolution::HD1080p);
                    }
                    if ui.button("Save 4K PNG").clicked() {
                        action = PanelAction::Export(ExportResolution::UHD4K);
                    }
                    if ui.button("Save 8K PNG").clicked() {
                        action = PanelAction::Export(ExportResolution::UHD8K);
                    }
                });
                ui.small("Keyboard: P = screenshot");

                ui.separator();

                // Record Video section
                ui.heading("Record Video");
                if recording_state.is_recording {
                    ui.colored_label(egui::Color32::YELLOW, "Recording in progress...");
                    ui.small("App will freeze until done.");
                } else {
                    ui.add(
                        egui::Slider::new(&mut recording_state.target_zoom_exp, 2.0..=12.0)
                            .text("Target Zoom")
                            .custom_formatter(|v, _| format!("1e{:.0}", v))
                    );

                    ui.add(
                        egui::Slider::new(&mut recording_state.duration_secs, 2.0..=60.0)
                            .text("Duration (s)")
                    );

                    egui::ComboBox::from_label("FPS")
                        .selected_text(format!("{}", recording_state.fps))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut recording_state.fps, 30, "30");
                            ui.selectable_value(&mut recording_state.fps, 60, "60");
                        });

                    egui::ComboBox::from_label("Resolution")
                        .selected_text(match recording_state.resolution {
                            ExportResolution::HD1080p => "1080p",
                            ExportResolution::UHD4K => "4K",
                            _ => "1080p",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut recording_state.resolution, ExportResolution::HD1080p, "1080p");
                            ui.selectable_value(&mut recording_state.resolution, ExportResolution::UHD4K, "4K");
                        });

                    if ui.button("Start Recording").clicked() {
                        let settings = VideoSettings {
                            resolution: recording_state.resolution,
                            fps: recording_state.fps,
                            duration_secs: recording_state.duration_secs,
                            target_zoom: 10.0f64.powf(recording_state.target_zoom_exp),
                        };
                        action = PanelAction::StartRecording(settings);
                    }
                    ui.small("Requires ffmpeg installed");
                }

                ui.separator();

                // Keyboard shortcuts
                ui.heading("Keyboard Shortcuts");
                ui.label("Space: Pick a fractal by picture");
                ui.label(format!("1-{}: Switch fractal type", FractalType::ALL.len().min(9)));
                ui.label("C: Cycle color scheme");
                ui.label("R: Reset view");
                ui.label("Q/E: Rotate left/right");
                ui.label("T/G: Zoom in/out");
                ui.label("J/L: Julia/Nova c real -/+");
                ui.label("I/K: Julia/Nova c imag +/-");
                ui.label("P: Save screenshot (1080p)");
                ui.label("L: Toggle linked view");
                ui.label("Esc: Exit");

                ui.separator();

                ui.small("Phase 3 Implementation");
                }); // ScrollArea
            });

        if let Some(color_action) = Self::show_color_panel(ctx, color_scheme) {
            action = color_action;
        }

        action
    }

    /// Returns true if a point in egui logical coordinates lies over any visible UI element
    /// (left control panel, floating right color card, Fractal Picker, Palette Editor, or popups),
    /// and false on the open fractal canvas.
    pub fn is_point_over_ui(ctx: &egui::Context, pos: Pos2) -> bool {
        if !ctx.available_rect().contains(pos) {
            return true;
        }
        if let Some(layer) = ctx.layer_id_at(pos) {
            if layer.order != egui::Order::Background {
                return true;
            }
        }
        false
    }

    /// Right-side vertically centered floating 2x7 color swatch card (13 presets + Edit as the 14th cell).
    /// Scales swatch size and spacing down automatically on smaller or shorter screens.
    fn show_color_panel(ctx: &egui::Context, color_scheme: &ColorScheme) -> Option<PanelAction> {
        let mut action = None;
        let presets = PresetPalettes::all();
        let current_preset = color_scheme.preset_index();
        let custom_name = match color_scheme {
            ColorScheme::Custom(p) => Some(p.name.as_str()),
            ColorScheme::Preset(_) => None,
        };

        let total_cells = presets.len() + 1; // 13 presets + Edit = 14 (2x7)
        let rows = total_cells.div_ceil(COLOR_PANEL_COLUMNS);

        let screen = ctx.screen_rect();
        let scale = color_panel_scale(screen.size(), rows);
        let swatch_size = (SWATCH_SIZE * scale).floor();
        let gap = (SWATCH_GAP * scale).max(4.0).round();
        let pad = (COLOR_PANEL_PAD * scale).max(6.0).round();
        let edge_margin = (12.0 * scale).max(6.0).round();
        let card_rounding = Rounding::same((14.0 * scale).max(8.0));

        let frame = egui::Frame::none()
            .fill(Color32::from_rgba_unmultiplied(24, 24, 30, 220))
            .stroke(Stroke::new(1.2_f32, Color32::from_white_alpha(48)))
            .rounding(card_rounding)
            .inner_margin(egui::Margin::same(pad))
            .shadow(egui::epaint::Shadow {
                offset: EguiVec2::new(0.0, 4.0),
                blur: 14.0,
                spread: 0.0,
                color: Color32::from_black_alpha(120),
            });

        egui::Area::new(egui::Id::new("color_panel"))
            .anchor(Align2::RIGHT_CENTER, EguiVec2::new(-edge_margin, 0.0))
            .order(egui::Order::Middle)
            .fade_in(false)
            .interactable(true)
            .show(ctx, |ui| {
                frame.show(ui, |ui| {
                    let grid_width = COLOR_PANEL_COLUMNS as f32 * swatch_size
                        + (COLOR_PANEL_COLUMNS - 1) as f32 * gap;
                    ui.set_min_width(grid_width);
                    ui.set_max_width(grid_width);
                    ui.spacing_mut().item_spacing = EguiVec2::splat(gap);

                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new("Colors")
                                .size((15.0 * scale).max(11.0))
                                .strong()
                                .color(Color32::from_gray(235)),
                        );
                    });

                    for row in 0..rows {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = EguiVec2::splat(gap);
                            for col in 0..COLOR_PANEL_COLUMNS {
                                let idx = row * COLOR_PANEL_COLUMNS + col;
                                if idx < presets.len() {
                                    let selected = current_preset == Some(idx);
                                    let swatch = PresetPalettes::swatch_colors(idx);
                                    if draw_color_swatch_button(
                                        ui,
                                        &presets[idx].name,
                                        swatch,
                                        swatch_size,
                                        selected,
                                    ) && !selected
                                    {
                                        action = Some(PanelAction::SelectPreset(idx));
                                    }
                                } else if idx == presets.len() {
                                    if draw_edit_palette_button(ui, swatch_size, custom_name) {
                                        action = Some(PanelAction::OpenPaletteEditor);
                                    }
                                }
                            }
                        });
                    }
                });
            });

        action
    }
}

/// Compute scale factor in `[0.55, 1.0]` so the floating 2x7 color card always fits comfortably
/// inside `screen_size` on tablets, phones, and small windows.
fn color_panel_scale(screen_size: EguiVec2, rows: usize) -> f32 {
    let base_w = COLOR_PANEL_COLUMNS as f32 * SWATCH_SIZE
        + (COLOR_PANEL_COLUMNS - 1) as f32 * SWATCH_GAP
        + 2.0 * COLOR_PANEL_PAD;
    let base_h = COLOR_PANEL_HEADER_HEIGHT
        + rows as f32 * SWATCH_SIZE
        + rows.saturating_sub(1) as f32 * SWATCH_GAP
        + 2.0 * COLOR_PANEL_PAD;

    let max_h = (screen_size.y - 24.0).max(160.0);
    let max_w = (screen_size.x * 0.28).max(72.0);
    (max_h / base_h).min(max_w / base_w).clamp(0.55, 1.0)
}

/// Compact vector fullscreen toggle button (four corner brackets) for web/tablet browsers.
#[cfg(target_arch = "wasm32")]
fn draw_fullscreen_icon_button(ui: &mut egui::Ui) -> bool {
    let (rect, response) = ui.allocate_exact_size(EguiVec2::splat(24.0), Sense::click());
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Toggle fullscreen");

    let visuals = ui.style().interact(&response);
    let painter = ui.painter();
    painter.rect(rect, Rounding::same(4.0), visuals.bg_fill, visuals.bg_stroke);

    let r = rect.shrink(5.0);
    let arm = 4.0;
    let stroke = Stroke::new(1.6_f32, visuals.fg_stroke.color);
    // Top-left corner
    painter.line_segment([r.left_top(), r.left_top() + EguiVec2::new(arm, 0.0)], stroke);
    painter.line_segment([r.left_top(), r.left_top() + EguiVec2::new(0.0, arm)], stroke);
    // Top-right corner
    painter.line_segment([r.right_top(), r.right_top() + EguiVec2::new(-arm, 0.0)], stroke);
    painter.line_segment([r.right_top(), r.right_top() + EguiVec2::new(0.0, arm)], stroke);
    // Bottom-left corner
    painter.line_segment([r.left_bottom(), r.left_bottom() + EguiVec2::new(arm, 0.0)], stroke);
    painter.line_segment([r.left_bottom(), r.left_bottom() + EguiVec2::new(0.0, -arm)], stroke);
    // Bottom-right corner
    painter.line_segment([r.right_bottom(), r.right_bottom() + EguiVec2::new(-arm, 0.0)], stroke);
    painter.line_segment([r.right_bottom(), r.right_bottom() + EguiVec2::new(0.0, -arm)], stroke);

    response.clicked()
}

/// Prominent full-width button on the left panel that opens the Fractal Picker modal.
/// Features a colorful Sierpinski-triangle icon (3 colored outer triangles + inverted center triangle).
fn draw_fractal_picker_button(ui: &mut egui::Ui, fractal: &FractalType) -> bool {
    let desired_size = EguiVec2::new(ui.available_width(), 92.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, Sense::click());
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);

    let hovered = response.hovered();
    let pressed = response.is_pointer_button_down_on();
    let painter = ui.painter();

    let rounding = Rounding::same(14.0);
    let fill = if pressed {
        Color32::from_rgb(38, 30, 74)
    } else if hovered {
        Color32::from_rgb(64, 52, 118)
    } else {
        Color32::from_rgb(48, 38, 92)
    };
    let border = if hovered {
        Stroke::new(3.0_f32, Color32::from_rgb(255, 212, 68))
    } else {
        Stroke::new(2.2_f32, Color32::from_rgb(120, 178, 255))
    };

    // Subtle elevation shadow
    painter.rect_filled(
        rect.translate(EguiVec2::new(0.0, 2.5)),
        rounding,
        Color32::from_black_alpha(90),
    );
    painter.rect(rect, rounding, fill, border);

    // Colorful Sierpinski triangle geometric emblem on the left
    let icon_center = Pos2::new(rect.left() + 44.0, rect.center().y);
    paint_sierpinski_icon(painter, icon_center, 58.0);

    // Current fractal name + inviting prompt on the right
    let text_left = rect.left() + 82.0;
    let text_right = rect.right() - 12.0;
    let text_width = (text_right - text_left).max(40.0);

    let title_size = if fractal.name().len() > 14 { 16.0 } else { 18.5 };
    let title_galley = painter.layout(
        fractal.name().to_string(),
        FontId::proportional(title_size),
        Color32::WHITE,
        text_width,
    );
    let subtitle_font = FontId::proportional(13.0);
    let subtitle_height = 16.0;
    let gap = 4.0;
    let block_height = title_galley.size().y + gap + subtitle_height;
    let block_top = rect.center().y - block_height * 0.5;

    painter.galley(Pos2::new(text_left, block_top), title_galley, Color32::WHITE);
    painter.text(
        Pos2::new(text_left, block_top + block_height - subtitle_height * 0.5),
        Align2::LEFT_CENTER,
        "Tap to change",
        subtitle_font,
        Color32::from_rgb(255, 218, 92),
    );

    response.clicked()
}

/// Draw a colorful Sierpinski triangle: 3 bright outer upright triangles framing an inverted center triangle.
fn paint_sierpinski_icon(painter: &egui::Painter, center: Pos2, side: f32) {
    let h = side * (3.0f32.sqrt() * 0.5);
    let top = Pos2::new(center.x, center.y - h * 0.5);
    let bl = Pos2::new(center.x - side * 0.5, center.y + h * 0.5);
    let br = Pos2::new(center.x + side * 0.5, center.y + h * 0.5);

    let ml = Pos2::new((top.x + bl.x) * 0.5, (top.y + bl.y) * 0.5);
    let mr = Pos2::new((top.x + br.x) * 0.5, (top.y + br.y) * 0.5);
    let mb = Pos2::new((bl.x + br.x) * 0.5, (bl.y + br.y) * 0.5);

    // Soft drop shadow behind the triangle
    let shadow_offset = EguiVec2::new(1.5, 2.5);
    painter.add(Shape::convex_polygon(
        vec![top + shadow_offset, br + shadow_offset, bl + shadow_offset],
        Color32::from_black_alpha(120),
        Stroke::NONE,
    ));

    let edge = Stroke::new(1.5_f32, Color32::WHITE);

    // Top upright triangle — vivid coral red
    painter.add(Shape::convex_polygon(
        vec![top, mr, ml],
        Color32::from_rgb(245, 76, 94),
        edge,
    ));
    // Bottom-left upright triangle — bright sky cyan
    painter.add(Shape::convex_polygon(
        vec![ml, mb, bl],
        Color32::from_rgb(46, 192, 248),
        edge,
    ));
    // Bottom-right upright triangle — sunny gold
    painter.add(Shape::convex_polygon(
        vec![mr, br, mb],
        Color32::from_rgb(255, 198, 40),
        edge,
    ));
    // Center inverted triangle — deep violet-indigo cutout with crisp white outline
    painter.add(Shape::convex_polygon(
        vec![ml, mr, mb],
        Color32::from_rgb(26, 20, 56),
        edge,
    ));
}

/// Square diagonal color swatch button showing 2 or 3 representative colors.
fn draw_color_swatch_button(
    ui: &mut egui::Ui,
    name: &str,
    colors: &[[f32; 3]],
    size: f32,
    selected: bool,
) -> bool {
    let (rect, response) = ui.allocate_exact_size(EguiVec2::splat(size), Sense::click());
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(name);

    let hovered = response.hovered();
    let draw_rect = if hovered { rect.expand(1.5) } else { rect };
    let radius = (size * 0.21).clamp(5.0, 10.0);
    let rounding = Rounding::same(radius);
    let painter = ui.painter();

    let to_c32 = |rgb: [f32; 3]| {
        Color32::from_rgb(
            (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
            (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
            (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
        )
    };

    let base_poly = rounded_rect_polygon(draw_rect, radius, 5);
    match colors.len() {
        0 => {
            painter.rect_filled(draw_rect, rounding, Color32::GRAY);
        }
        1 => {
            painter.rect_filled(draw_rect, rounding, to_c32(colors[0]));
        }
        2 => {
            // Layer bottom-right color across full rounded rect, then top-left diagonal half on top
            painter.rect_filled(draw_rect, rounding, to_c32(colors[1]));
            let top_left = clip_polygon_diagonal(&base_poly, draw_rect, 1.0);
            if top_left.len() >= 3 {
                painter.add(Shape::convex_polygon(top_left, to_c32(colors[0]), Stroke::NONE));
            }
        }
        _ => {
            // 3 diagonal bands: bottom-right base, middle band, top-left corner
            painter.rect_filled(draw_rect, rounding, to_c32(colors[2]));
            let mid = clip_polygon_diagonal(&base_poly, draw_rect, 1.28);
            if mid.len() >= 3 {
                painter.add(Shape::convex_polygon(mid, to_c32(colors[1]), Stroke::NONE));
            }
            let top_left = clip_polygon_diagonal(&base_poly, draw_rect, 0.72);
            if top_left.len() >= 3 {
                painter.add(Shape::convex_polygon(top_left, to_c32(colors[0]), Stroke::NONE));
            }
        }
    }

    paint_swatch_border(painter, draw_rect, radius, selected, hovered);

    response.clicked()
}

/// 14th cell in the 2x7 color grid: opens the custom Palette Editor.
fn draw_edit_palette_button(ui: &mut egui::Ui, size: f32, custom_name: Option<&str>) -> bool {
    let is_custom = custom_name.is_some();
    let tooltip = match custom_name {
        Some(name) => format!("Edit Palette (Custom: {name})"),
        None => "Edit Palette...".to_string(),
    };

    let (rect, response) = ui.allocate_exact_size(EguiVec2::splat(size), Sense::click());
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tooltip);

    let hovered = response.hovered();
    let draw_rect = if hovered { rect.expand(1.5) } else { rect };
    let radius = (size * 0.21).clamp(5.0, 10.0);
    let rounding = Rounding::same(radius);
    let painter = ui.painter();

    let bg = if hovered {
        Color32::from_gray(62)
    } else {
        Color32::from_gray(42)
    };
    painter.rect_filled(draw_rect, rounding, bg);

    // Three miniature colorful slider bars (vector-drawn so it never depends on emoji fonts)
    let inset_x = (draw_rect.width() * 0.20).max(5.0);
    let bar_left = draw_rect.left() + inset_x;
    let bar_right = draw_rect.right() - inset_x;
    let line_width = (size / SWATCH_SIZE * 2.0).max(1.4);
    let knob_radius = (size / SWATCH_SIZE * 3.6).max(2.3);
    let rows: [(f32, f32, Color32); 3] = [
        (0.24, 0.30, Color32::from_rgb(245, 78, 94)),
        (0.42, 0.70, Color32::from_rgb(48, 192, 248)),
        (0.60, 0.45, Color32::from_rgb(255, 200, 44)),
    ];
    for (y_frac, knob_frac, color) in rows {
        let y = draw_rect.top() + draw_rect.height() * y_frac;
        painter.line_segment(
            [Pos2::new(bar_left, y), Pos2::new(bar_right, y)],
            Stroke::new(line_width, Color32::from_gray(145)),
        );
        let knob_x = bar_left + (bar_right - bar_left) * knob_frac;
        painter.circle_filled(Pos2::new(knob_x, y), knob_radius, color);
    }

    painter.text(
        Pos2::new(draw_rect.center().x, draw_rect.bottom() - (draw_rect.height() * 0.19)),
        Align2::CENTER_CENTER,
        "Edit",
        FontId::proportional((size * 0.23).max(8.5)),
        Color32::from_gray(235),
    );

    paint_swatch_border(painter, draw_rect, radius, is_custom, hovered);

    response.clicked()
}

/// Selection / hover outline shared by swatch cells and the Edit cell.
fn paint_swatch_border(
    painter: &egui::Painter,
    rect: Rect,
    radius: f32,
    selected: bool,
    hovered: bool,
) {
    let rounding = Rounding::same(radius);
    if selected {
        // Dark inner halo keeps the white ring visible on light swatches (e.g. Ink Wash, Grayscale)
        painter.rect_stroke(
            rect.shrink(1.5),
            Rounding::same((radius - 1.5).max(0.0)),
            Stroke::new(3.0_f32, Color32::from_black_alpha(175)),
        );
        painter.rect_stroke(rect, rounding, Stroke::new(3.0_f32, Color32::WHITE));
    } else if hovered {
        painter.rect_stroke(rect, rounding, Stroke::new(2.2_f32, Color32::from_white_alpha(220)));
    } else {
        painter.rect_stroke(rect, rounding, Stroke::new(1.2_f32, Color32::from_white_alpha(55)));
    }
}

/// Generate a clockwise convex polygon approximating a rounded rectangle.
fn rounded_rect_polygon(rect: Rect, radius: f32, segments_per_corner: usize) -> Vec<Pos2> {
    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5);
    let segs = segments_per_corner.max(1);
    let mut pts = Vec::with_capacity(4 * (segs + 1));

    let corners = [
        (Pos2::new(rect.right() - r, rect.top() + r), -std::f32::consts::FRAC_PI_2, 0.0),
        (Pos2::new(rect.right() - r, rect.bottom() - r), 0.0, std::f32::consts::FRAC_PI_2),
        (Pos2::new(rect.left() + r, rect.bottom() - r), std::f32::consts::FRAC_PI_2, std::f32::consts::PI),
        (Pos2::new(rect.left() + r, rect.top() + r), std::f32::consts::PI, 3.0 * std::f32::consts::FRAC_PI_2),
    ];

    for (center, start_angle, end_angle) in corners {
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            pts.push(Pos2::new(center.x + r * angle.cos(), center.y + r * angle.sin()));
        }
    }

    pts
}

/// Clip a convex polygon to the half-plane `u + v <= max_uv` where `u, v in [0, 1]` over `rect`.
fn clip_polygon_diagonal(poly: &[Pos2], rect: Rect, max_uv: f32) -> Vec<Pos2> {
    if poly.is_empty() || rect.width() <= 0.0 || rect.height() <= 0.0 {
        return Vec::new();
    }
    let eval = |p: Pos2| {
        (p.x - rect.left()) / rect.width() + (p.y - rect.top()) / rect.height() - max_uv
    };

    let mut out = Vec::with_capacity(poly.len() + 2);
    let len = poly.len();
    for i in 0..len {
        let a = poly[i];
        let b = poly[(i + 1) % len];
        let fa = eval(a);
        let fb = eval(b);
        let a_in = fa <= 0.0;
        let b_in = fb <= 0.0;

        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = fa - fb;
            if denom.abs() > 1e-6 {
                let t = fa / denom;
                out.push(Pos2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_swatch_clipping_stays_inside_rect() {
        let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), EguiVec2::splat(SWATCH_SIZE));
        let poly = rounded_rect_polygon(rect, 10.0, 5);
        assert!(poly.len() >= 8);

        for threshold in [0.72_f32, 1.0, 1.28] {
            let clipped = clip_polygon_diagonal(&poly, rect, threshold);
            assert!(clipped.len() >= 3, "threshold {threshold} produced < 3 vertices");
            for p in clipped {
                assert!(p.x >= rect.left() - 1e-4 && p.x <= rect.right() + 1e-4);
                assert!(p.y >= rect.top() - 1e-4 && p.y <= rect.bottom() + 1e-4);
                let uv = (p.x - rect.left()) / rect.width() + (p.y - rect.top()) / rect.height();
                assert!(uv <= threshold + 1e-4);
            }
        }
    }

    #[test]
    fn color_panel_scales_down_on_small_screens() {
        let tablet = color_panel_scale(EguiVec2::new(1280.0, 800.0), 7);
        assert!((tablet - 1.0).abs() < 1e-5, "tablet should stay full size, got {tablet}");

        let short_landscape = color_panel_scale(EguiVec2::new(800.0, 380.0), 7);
        assert!(short_landscape < 0.9 && short_landscape >= 0.55);

        let narrow_phone = color_panel_scale(EguiVec2::new(360.0, 740.0), 7);
        assert!(narrow_phone < 0.9 && narrow_phone >= 0.55);
    }

    #[test]
    fn hit_test_distinguishes_ui_from_open_canvas() {
        let ctx = egui::Context::default();
        let mut fractal = FractalType::Mandelbrot;
        let mut color = ColorScheme::Preset(0);
        let mut max_iter = 256u32;
        let mut rec = RecordingState::default();

        for _ in 0..3 {
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, EguiVec2::new(1280.0, 800.0))),
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                ControlPanel::show(
                    ctx,
                    &mut fractal,
                    &mut color,
                    &mut max_iter,
                    60.0,
                    glam::DVec2::ZERO,
                    1.0,
                    0.0,
                    false,
                    false,
                    Vec2::ZERO,
                    &mut rec,
                );
            });
        }

        // Open fractal canvas points MUST NOT be treated as UI
        assert!(!ControlPanel::is_point_over_ui(&ctx, Pos2::new(640.0, 400.0)), "canvas center");
        assert!(!ControlPanel::is_point_over_ui(&ctx, Pos2::new(1200.0, 40.0)), "above floating color card");
        assert!(!ControlPanel::is_point_over_ui(&ctx, Pos2::new(1200.0, 760.0)), "below floating color card");

        // UI elements MUST be treated as UI
        assert!(ControlPanel::is_point_over_ui(&ctx, Pos2::new(100.0, 400.0)), "left control panel");
        assert!(ControlPanel::is_point_over_ui(&ctx, Pos2::new(1200.0, 400.0)), "right floating color card");

        // Mouse drag on open canvas must NOT be consumed by egui
        let raw_drag = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, EguiVec2::new(1280.0, 800.0))),
            events: vec![
                egui::Event::PointerMoved(Pos2::new(640.0, 400.0)),
                egui::Event::PointerButton {
                    pos: Pos2::new(640.0, 400.0),
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run(raw_drag, |ctx| {
            ControlPanel::show(
                ctx,
                &mut fractal,
                &mut color,
                &mut max_iter,
                60.0,
                glam::DVec2::ZERO,
                1.0,
                0.0,
                false,
                false,
                Vec2::ZERO,
                &mut rec,
            );
        });
        assert!(!ctx.wants_pointer_input(), "egui should not want pointer input on open canvas");
        assert!(!ctx.is_using_pointer(), "egui should not consume drag on open canvas");
    }
}
