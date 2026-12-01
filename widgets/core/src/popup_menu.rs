use crate::{
    animator::{Animator, AnimatorAction, AnimatorImpl, Play},
    makepad_derive_widget::*,
    makepad_draw::*,
    modal::ModalBounds,
    widget::*,
    widget_async::CxSplashVmExt,
    widget_tree::CxWidgetExt,
};

/// A chevron at the end of a menu too tall for its window.
/// The ring round the row or card a right click's menu is about, as a Mac draws one.
#[derive(Script, ScriptHook)]
#[repr(C)]
pub struct DrawMenuRing {
    #[deref]
    draw_super: DrawQuad,
    #[live]
    color: Vec4f,
}

/// Finder's marks for what a right click's menu is about: a rounded backing
/// behind a card's picture, a capsule behind its name.
#[derive(Script, ScriptHook)]
#[repr(C)]
pub struct DrawMenuMark {
    #[deref]
    draw_super: DrawQuad,
    #[live]
    color: Vec4f,
    #[live]
    radius: f32,
}

#[derive(Script, ScriptHook)]
#[repr(C)]
pub struct DrawMenuArrow {
    #[deref]
    draw_super: DrawQuad,
    #[live]
    pub color: Vec4f,
    #[live]
    pub up: f32,
}

/// How close a menu comes to the edges of what bounds it.
const MENU_MARGIN: f64 = 4.0;
/// How far Finder's backing reaches past a card's picture.
const MARK_OUTSET: f64 = 6.0;
/// The band at a menu's end that says more rows lie past it, and scrolls to them.
const ARROW_BAND: f64 = 18.0;
/// How far the rows move each frame while the pointer rests on an arrow.
const ARROW_STEP: f64 = 5.0;

script_mod! {
    use mod.prelude.widgets_internal.*
    use mod.widgets.*

    set_type_default() do #(DrawMenuRing::script_shader(vm)){
        ..mod.draw.DrawQuad
        pixel: fn(){
            let sdf = Sdf2d.viewport(self.pos * self.rect_size)
            sdf.box(1.0, 1.0, self.rect_size.x - 2.0, self.rect_size.y - 2.0, 2.5)
            sdf.stroke(self.color, 2.0)
            return sdf.result
        }
    }

    set_type_default() do #(DrawMenuMark::script_shader(vm)){
        ..mod.draw.DrawQuad
        pixel: fn(){
            let sdf = Sdf2d.viewport(self.pos * self.rect_size)
            sdf.box(0.0, 0.0, self.rect_size.x, self.rect_size.y, min(self.radius, min(self.rect_size.x, self.rect_size.y) * 0.5))
            sdf.fill(self.color)
            return sdf.result
        }
    }

    set_type_default() do #(DrawMenuArrow::script_shader(vm)){
        ..mod.draw.DrawQuad
        pixel: fn(){
            let sdf = Sdf2d.viewport(self.pos * self.rect_size)
            let c = self.rect_size * 0.5
            let tip = 2.5 - self.up * 5.0
            sdf.move_to(c.x - 5.0, c.y - tip)
            sdf.line_to(c.x, c.y + tip)
            sdf.line_to(c.x + 5.0, c.y - tip)
            sdf.stroke(self.color, 1.4)
            return sdf.result
        }
    }

    mod.widgets.PopupMenuItemBase = #(PopupMenuItem::register_widget(vm))
    mod.widgets.PopupMenuBase = #(PopupMenu::script_component(vm))

    mod.widgets.PopupMenuItem = set_type_default() do mod.widgets.PopupMenuItemBase{
        width: Fill
        height: Fit
        align: Align{y: 0.5}
        padding: theme.mspace_1{left: 15.}

        draw_text +: {
            active: instance(0.0)
            hover: instance(0.0)
            disabled: instance(0.0)

            ink_centered: true

            color: theme.color_label_inner
            color_hover: uniform(theme.color_label_inner_hover)
            color_active: uniform(theme.color_label_inner_active)
            color_disabled: uniform(theme.color_label_inner_disabled)

            text_style: theme.font_regular{
                font_size: theme.font_size_p
            }

            get_color: fn() {
                return self.color
                    .mix(self.color_active, self.active)
                    .mix(self.color_hover, self.hover)
                    .mix(self.color_disabled, self.disabled)
            }
        }

        // A section's heading (`PopupMenu::draw_heading`), as a Mac's menus
        // have them: smaller, bold and quiet words.
        draw_heading +: {
            ink_centered: true
            color: theme.color_label_inner_disabled
            text_style: theme.font_bold{
                font_size: 8.25
            }
        }

        draw_bg +: {
            active: instance(0.0)
            hover: instance(0.0)
            disabled: instance(0.0)
            ticked: instance(0.0)
            sub: instance(0.0)

            gradient_border_horizontal: uniform(0.0)
            gradient_fill_horizontal: uniform(0.0)

            color_dither: uniform(1.0)
            border_size: uniform(theme.beveling)
            border_radius: uniform(theme.corner_radius)

            color: uniform(theme.color_u_hidden)
            color_hover: uniform(theme.color_outset_hover)
            color_active: uniform(theme.color_outset_active)
            color_disabled: uniform(theme.color_outset_disabled)

            color_2: uniform(vec4(-1.0, -1.0, -1.0, -1.0))
            color_2_hover: uniform(theme.color_outset_2_hover)
            color_2_active: uniform(theme.color_outset_2_active)
            color_2_disabled: uniform(theme.color_outset_2_disabled)

            border_color: uniform(theme.color_u_hidden)
            border_color_hover: uniform(theme.color_u_hidden)
            border_color_active: uniform(theme.color_u_hidden)
            border_color_disabled: uniform(theme.color_u_hidden)

            border_color_2: uniform(vec4(-1.0, -1.0, -1.0, -1.0))
            border_color_2_hover: uniform(theme.color_u_hidden)
            border_color_2_active: uniform(theme.color_u_hidden)
            border_color_2_disabled: uniform(theme.color_u_hidden)

            mark_color: uniform(theme.color_u_hidden)
            mark_color_active: uniform(theme.color_mark_active)
            mark_color_highlight: uniform(theme.color_mark_active)
            mark_color_disabled: uniform(theme.color_mark_disabled)
            // The tick's size and stroke; a style's sheet can make it a Mac's.
            mark_size: uniform(3.0)
            mark_stroke: uniform(1.0)
            // 1.0 draws a Mac's ✓ in place of the V: a short stroke down, a long one up,
            // about 2 * mark_size across.
            mark_check: uniform(0.0)

            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)

                let border_sz_uv = vec2(
                    self.border_size / self.rect_size.x
                    self.border_size / self.rect_size.y
                )

                let sz_inner_px = vec2(
                    self.rect_size.x - self.border_size * 2.
                    self.rect_size.y - self.border_size * 2.
                )

                let scale_factor_fill = vec2(
                    self.rect_size.x / sz_inner_px.x
                    self.rect_size.y / sz_inner_px.y
                )

                sdf.box(
                    self.border_size
                    self.border_size
                    self.rect_size.x - self.border_size * 2.
                    self.rect_size.y - self.border_size * 2.
                    self.border_radius
                )

                let mut color_fill = self.color
                let mut color_fill_hover = self.color_hover
                let mut color_fill_active = self.color_active
                let mut color_fill_disabled = self.color_disabled

                if self.color_2.x > -0.5 {
                    let dither = Math.random_2d(self.pos.xy) * 0.04 * self.color_dither
                    let gradient_fill = vec2(
                        self.pos.x * scale_factor_fill.x - border_sz_uv.x * 2. + dither
                        self.pos.y * scale_factor_fill.y - border_sz_uv.y * 2. + dither
                    )
                    let dir = if self.gradient_fill_horizontal > 0.5 gradient_fill.x else gradient_fill.y
                    color_fill = mix(self.color, self.color_2, dir)
                    color_fill_hover = mix(self.color_hover, self.color_2_hover, dir)
                    color_fill_active = mix(self.color_active, self.color_2_active, dir)
                    color_fill_disabled = mix(self.color_disabled, self.color_2_disabled, dir)
                }

                let mut color_stroke = self.border_color
                let mut color_stroke_hover = self.border_color_hover
                let mut color_stroke_active = self.border_color_active
                let mut color_stroke_disabled = self.border_color_disabled

                if self.border_color_2.x > -0.5 {
                    let dither = Math.random_2d(self.pos.xy) * 0.04 * self.color_dither
                    let gradient_border = vec2(
                        self.pos.x + dither
                        self.pos.y + dither
                    )
                    let dir = if self.gradient_border_horizontal > 0.5 gradient_border.x else gradient_border.y
                    color_stroke = mix(self.border_color, self.border_color_2, dir)
                    color_stroke_hover = mix(self.border_color_hover, self.border_color_2_hover, dir)
                    color_stroke_active = mix(self.border_color_active, self.border_color_2_active, dir)
                    color_stroke_disabled = mix(self.border_color_disabled, self.border_color_2_disabled, dir)
                }

                let fill = color_fill
                    .mix(color_fill_active, self.active)
                    .mix(color_fill_hover, self.hover)
                    .mix(color_fill_disabled, self.disabled)

                let stroke = color_stroke
                    .mix(color_stroke_active, self.active)
                    .mix(color_stroke_hover, self.hover)
                    .mix(color_stroke_disabled, self.disabled)

                sdf.fill_keep(fill)
                sdf.stroke(stroke, self.border_size)

                // Mark
                let sz = self.mark_size
                if self.mark_check > 0.5 {
                    // The system font's ✓, as a Mac's menus draw it: its ink starts 5
                    // points into the row.
                    let c = vec2(5.0 + 0.9 * sz + 0.5 * self.mark_stroke, 0.5 * self.rect_size.y)
                    sdf.move_to(c.x - 0.9 * sz, c.y - 0.06 * sz)
                    sdf.line_to(c.x - 0.3 * sz, c.y + 0.8 * sz)
                    sdf.line_to(c.x + 0.86 * sz, c.y - 0.9 * sz)
                } else {
                    let dx = sz * 2.0 / 3.0
                    // A larger tick grows to the left, clear of the row's text.
                    let c = vec2(11.0 - sz, 0.5 * self.rect_size.y)
                    sdf.move_to(c.x - sz + dx * 0.5, c.y - sz + dx)
                    sdf.line_to(c.x, c.y + sz)
                    sdf.line_to(c.x + sz, c.y - sz)
                }

                // The highlight's colour where the row is lit: under the pointer or by
                // the keyboard, and when `active` paints a fill and isn't left clear.
                let lit = max(self.hover, self.active * self.color_active.a)
                sdf.stroke(
                    self.mark_color
                        .mix(self.mark_color_active.mix(self.mark_color_highlight, lit), self.ticked)
                        .mix(self.mark_color_disabled, self.disabled)
                    self.mark_stroke)

                // A row with a submenu ends in a chevron, as a Mac's does.
                if self.sub > 0.5 {
                    let h = 0.9 * sz
                    let c = vec2(self.rect_size.x - 11.0, 0.5 * self.rect_size.y)
                    sdf.move_to(c.x - 0.5 * h, c.y - h)
                    sdf.line_to(c.x + 0.5 * h, c.y)
                    sdf.line_to(c.x - 0.5 * h, c.y + h)
                    sdf.stroke(
                        self.mark_color_active.mix(self.mark_color_highlight, lit)
                            .mix(self.mark_color_disabled, self.disabled)
                        self.mark_stroke)
                }

                return sdf.result
            }
        }

        animator: Animator{
            disabled: {
                default: @off
                off: AnimatorState{
                    from: {all: Forward {duration: 0.}}
                    apply: {
                        draw_bg: {disabled: 0.0}
                        draw_text: {disabled: 0.0}
                    }
                }
                on: AnimatorState{
                    from: {all: Forward {duration: 0.2}}
                    apply: {
                        draw_bg: {disabled: 1.0}
                        draw_text: {disabled: 1.0}
                    }
                }
            }
            sub: {
                default: @off
                off: AnimatorState{
                    from: {all: Snap}
                    apply: {draw_bg: {sub: 0.0}}
                }
                on: AnimatorState{
                    from: {all: Snap}
                    apply: {draw_bg: {sub: 1.0}}
                }
            }
            ticked: {
                default: @off
                off: AnimatorState{
                    from: {all: Snap}
                    apply: {draw_bg: {ticked: 0.0}}
                }
                on: AnimatorState{
                    from: {all: Snap}
                    apply: {draw_bg: {ticked: 1.0}}
                }
            }
            hover: {
                default: @off
                off: AnimatorState{
                    from: {all: Snap}
                    apply: {
                        draw_bg: {hover: 0.0}
                        draw_text: {hover: 0.0}
                    }
                }
                on: AnimatorState{
                    cursor: MouseCursor.Hand
                    from: {all: Snap}
                    apply: {
                        draw_bg: {hover: 1.0}
                        draw_text: {hover: 1.0}
                    }
                }
            }

            active: {
                default: @off
                off: AnimatorState{
                    from: {all: Snap}
                    apply: {
                        draw_bg: {active: 0.0}
                        draw_text: {active: 0.0}
                    }
                }
                on: AnimatorState{
                    from: {all: Snap}
                    apply: {
                        draw_bg: {active: 1.0}
                        draw_text: {active: 1.0}
                    }
                }
            }
        }
        indent_width: 10.0
    }

    mod.widgets.PopupMenuItemGradientX = mod.widgets.PopupMenuItem{
        draw_bg +: {
            gradient_border_horizontal: 0.0
            gradient_fill_horizontal: 1.0

            color: theme.color_u_hidden
            color_hover: theme.color_outset_1_hover
            color_active: theme.color_outset_1_active
            color_disabled: theme.color_outset_1_disabled

            color_2: theme.color_u_hidden
            color_2_hover: theme.color_outset_2_hover
            color_2_active: theme.color_outset_2_active
            color_2_disabled: theme.color_outset_2_disabled
        }
    }

    mod.widgets.PopupMenuItemGradientY = mod.widgets.PopupMenuItemGradientX{
        draw_bg +: {
            gradient_border_horizontal: 0.0
            gradient_fill_horizontal: 0.0
        }
    }

    mod.widgets.PopupMenuFlat = set_type_default() do mod.widgets.PopupMenuBase{
        width: 150.
        height: Fit
        flow: Flow.Down
        padding: theme.mspace_1

        menu_item: mod.widgets.PopupMenuItem{}

        draw_separator +: {color: theme.color_bevel}

        draw_arrow +: {color: theme.color_label_inner}
        draw_ring +: {color: theme.color_focus}
        draw_backing +: {color: #x0000001a radius: 8.0}
        draw_capsule +: {color: theme.color_focus radius: 8.0}
        capsule_ink: #xffffff

        draw_bg +: {
            border_size: uniform(theme.beveling)
            gradient_border_horizontal: uniform(0.0)
            gradient_fill_horizontal: uniform(0.0)
            border_radius: uniform(theme.corner_radius)

            color: uniform(theme.color_fg_app)
            color_2: uniform(vec4(-1.0, -1.0, -1.0, -1.0))
            border_color: uniform(theme.color_bevel)
            border_color_2: uniform(vec4(-1.0, -1.0, -1.0, -1.0))
            color_dither: uniform(1.0)

            // A menu floats on a Mac: a sheet that sets `shadow_radius` spreads
            // the quad by it for the shadow (as RoundedShadowView). At 0 this
            // draws exactly the menu's rect, as every other style does.
            shadow_color: uniform(#0000)
            shadow_radius: uniform(0.0)
            shadow_offset: uniform(vec2(0))
            rect_size2: varying(vec2(0))
            rect_size3: varying(vec2(0))
            rect_pos2: varying(vec2(0))
            rect_shift: varying(vec2(0))
            sdf_rect_pos: varying(vec2(0))
            sdf_rect_size: varying(vec2(0))

            vertex: fn() {
                let min_offset = min(self.shadow_offset vec2(0))
                self.rect_size2 = self.rect_size + 2.0*vec2(self.shadow_radius)
                self.rect_size3 = self.rect_size2 + abs(self.shadow_offset)
                self.rect_pos2 = self.rect_pos - vec2(self.shadow_radius) + min_offset
                self.sdf_rect_size = self.rect_size2 - vec2(self.shadow_radius * 2.0 + self.border_size * 2.0)
                self.sdf_rect_pos = -min_offset + vec2(self.border_size + self.shadow_radius)
                self.rect_shift = -min_offset
                return self.clip_and_transform_vertex(self.rect_pos2 self.rect_size3)
            }

            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size3)
                let dither = Math.random_2d(self.pos.xy) * 0.04 * self.color_dither

                let color_2 = if self.color_2.x > -0.5 self.color_2 else self.color
                let border_color_2 = if self.border_color_2.x > -0.5 self.border_color_2 else self.border_color

                let border_sz_uv = vec2(
                    self.border_size / self.rect_size.x
                    self.border_size / self.rect_size.y
                )

                let gradient_border = vec2(
                    self.pos.x + dither
                    self.pos.y + dither
                )

                let gradient_border_dir = if self.gradient_border_horizontal > 0.5 gradient_border.x else gradient_border.y

                let sz_inner_px = vec2(
                    self.rect_size.x - self.border_size * 2.
                    self.rect_size.y - self.border_size * 2.
                )

                let scale_factor_fill = vec2(
                    self.rect_size.x / sz_inner_px.x
                    self.rect_size.y / sz_inner_px.y
                )

                let gradient_fill = vec2(
                    self.pos.x * scale_factor_fill.x - border_sz_uv.x * 2. + dither
                    self.pos.y * scale_factor_fill.y - border_sz_uv.y * 2. + dither
                )

                let gradient_fill_dir = if self.gradient_fill_horizontal > 0.5 gradient_fill.x else gradient_fill.y

                sdf.box(
                    self.sdf_rect_pos.x
                    self.sdf_rect_pos.y
                    self.sdf_rect_size.x
                    self.sdf_rect_size.y
                    // A menu of one or two rows is never a capsule.
                    min(self.border_radius, self.sdf_rect_size.y * 0.125)
                )

                if self.shadow_radius > 0.0 {
                    if sdf.shape > -1.0 {
                        let m = self.shadow_radius
                        let o = self.shadow_offset + self.rect_shift
                        let v = GaussShadow.rounded_box_shadow(vec2(m) + o self.rect_size2+o self.pos * (self.rect_size3+vec2(m)) self.shadow_radius*0.5 self.border_radius*2.0)
                        sdf.clear(self.shadow_color*v)
                    }
                }

                sdf.fill_keep(mix(self.color, color_2, gradient_fill_dir))

                if self.border_size > 0.0 {
                    sdf.stroke(
                        mix(self.border_color, border_color_2, gradient_border_dir)
                        self.border_size
                    )
                }

                return sdf.result
            }
        }
    }

    mod.widgets.PopupMenu = mod.widgets.PopupMenuFlat{
        menu_item: mod.widgets.PopupMenuItem{}
        draw_bg +: {
            border_color: theme.color_bevel_outset_1
            border_color_2: theme.color_bevel_outset_2
        }
    }

    mod.widgets.PopupMenuGradientY = mod.widgets.PopupMenu{
        menu_item: mod.widgets.PopupMenuItemGradientY{}

        draw_bg +: {
            color: theme.color_fg_app
            color_2: theme.color_fg_app * 1.2
        }
    }

    mod.widgets.PopupMenuGradientX = mod.widgets.PopupMenuGradientY{
        menu_item: mod.widgets.PopupMenuItemGradientY{}

        draw_bg +: {
            gradient_border_horizontal: 0.0
            gradient_fill_horizontal: 1.0
        }
    }
}

/// A menu item is a real widget: it has a uid and sits in the widget tree
/// under the dropdown that opened the menu, so the design tweaker can pick it
/// (in 2D and on its own plane in the exploded view) and style its template.
/// The menu still drives it directly — `handle_event_with` for actions,
/// `draw_item` for the label — the widget seams only add identity.
#[derive(Script, ScriptHook, Animator, Widget)]
pub struct PopupMenuItem {
    #[uid]
    uid: WidgetUid,
    #[source]
    source: ScriptObjectRef,
    /// The label the menu hands in before each draw.
    #[rust]
    pub label: String,
    /// Can't be chosen now: greyed, and deaf to the pointer.
    #[rust]
    off: bool,
    /// A section's heading: its words in `draw_heading`.
    #[rust]
    heading: bool,

    #[redraw]
    #[live]
    draw_bg: DrawQuad,
    #[live]
    draw_text: DrawText,
    #[live]
    draw_heading: DrawText,

    #[layout]
    layout: Layout,
    #[apply_default]
    animator: Animator,
    #[walk]
    walk: Walk,

    #[live]
    indent_width: f32,
    #[live]
    icon_walk: Walk,

    #[live]
    opened: f32,
    #[live]
    hover: f32,
    #[live]
    active: f32,
}

#[derive(Script)]
pub struct PopupMenu {
    #[source]
    source: ScriptObjectRef,

    #[live]
    draw_list: DrawList2d,
    #[live]
    menu_item: ScriptValue,

    #[live]
    draw_bg: DrawQuad,
    /// The rule between a context menu's groups.
    #[live]
    draw_separator: DrawColor,
    /// A tall menu's arrows.
    #[live]
    draw_arrow: DrawMenuArrow,
    /// A theme whose right click rings what it is about, and the ring.
    #[live]
    context_ring: bool,
    #[live]
    draw_ring: DrawMenuRing,
    /// Finder's look for what the menu is about, where a card names its name
    /// (`GestureView::menu_ring_name`): the backing behind its picture, the
    /// capsule behind its name, and the name's ink over the capsule.
    #[live]
    draw_backing: DrawMenuMark,
    #[live]
    draw_capsule: DrawMenuMark,
    #[live]
    capsule_ink: Vec4f,
    /// How far past the menu's top left its shadow reaches: a style with a
    /// shadow says, or the menu's root clip cuts it off on those two sides.
    #[live]
    shadow_outset: f64,
    #[layout]
    layout: Layout,
    #[walk]
    walk: Walk,
    #[live]
    items: Vec<String>,
    #[rust]
    first_tap: bool,
    /// Each item is a widget of its own, registered in the widget tree under
    /// `tree_parent` by its item id (the design tweaker picks them).
    #[rust]
    menu_items: ComponentMap<PopupMenuItemId, WidgetRef>,
    /// The widget-tree node the items hang under. The menu itself is not a
    /// tree node (a `DropDown` owns it by value through a global), so the
    /// dropdown hands in its own uid and the items read as `drop_down.<n>`.
    #[rust]
    pub tree_parent: WidgetUid,
    #[rust]
    init_select_item: Option<PopupMenuItemId>,
    /// The current choice, ticked wherever the highlight goes. A menu of
    /// actions has none.
    #[rust]
    pub ticked_item: Option<PopupMenuItemId>,
    /// More ticked rows, for a menu of choices that are each on or off (a
    /// Mac's Repeat days). Whoever draws the menu sets it: one instance is shared.
    #[rust]
    pub ticked_also: Vec<PopupMenuItemId>,
    /// The rows that open a submenu, each drawn with a chevron at its end.
    /// Whoever draws the menu sets it, as `ticked_also`.
    #[rust]
    pub subs: Vec<PopupMenuItemId>,
    /// A submenu's other place, for this draw: its right edge here when its
    /// menu's right has no room (`end_beside`).
    #[rust]
    beside: Option<f64>,
    /// Where the last `end_inside_window` put the menu's top left, from its
    /// `shift_area`'s (`placed_at`).
    #[rust]
    placed_at: Vec2d,

    #[rust]
    count: usize,
    /// The owner's own width, set while it draws: a fixed-width menu grows to it.
    #[rust]
    pub min_width: f64,
    /// How far a menu too tall for its window is scrolled; `None` until its
    /// first draw has placed it.
    #[rust]
    scrolled: Option<f64>,
    /// How much of a menu too tall for its window doesn't fit.
    #[rust]
    overflow: f64,
    /// A pop-up's height once its first draw found it would run past the
    /// window's top with its current row over the button: what would run past
    /// is cut off, behind the menu's arrow, as a Mac's is at the screen's edge.
    #[rust]
    cap: Option<f64>,
    /// Where the rows' own clip stands in the align list, until the menu's
    /// end knows the menu's rect.
    #[rust]
    rows_clip: usize,
    /// Which ends show an arrow: rows lie past them.
    #[rust]
    arrows: (bool, bool),
    /// The arrow the pointer rests on, and the frames that scroll for it.
    #[rust]
    arrow_held: f64,
    #[rust]
    arrow_frame: NextFrame,
}

impl ScriptHook for PopupMenu {
    fn on_after_apply(
        &mut self,
        vm: &mut ScriptVm,
        apply: &Apply,
        scope: &mut Scope,
        _value: ScriptValue,
    ) {
        // Apply menu_item template to existing items
        if !self.menu_item.is_nil() {
            for (_, node) in self.menu_items.iter_mut() {
                let Some(mut node) = node.borrow_mut::<PopupMenuItem>() else {
                    continue;
                };
                node.script_apply(vm, apply, scope, self.menu_item);
            }
        }
        self.draw_list.redraw(vm.cx_mut());
    }
}

pub enum PopupMenuItemAction {
    WasSweeped,
    WasSelected,
    MightBeSelected,
    None,
}

#[derive(Clone, Default)]
pub enum PopupMenuAction {
    WasSweeped(PopupMenuItemId),
    WasSelected(PopupMenuItemId),
    #[default]
    None,
}

#[derive(Clone, Debug, Default, Eq, Hash, Copy, PartialEq, FromLiveId)]
pub struct PopupMenuItemId(pub LiveId);

impl PopupMenuItem {
    /// How wide the item is with `label` whole: the text and the room its
    /// layout and margin keep round it (the tick's, the ends').
    pub fn width_for(&self, cx: &mut Cx, label: &str) -> f64 {
        let laidout = self.draw_text.layout(cx, 0.0, 0.0, None, false, Align::default(), label);
        laidout.size_in_lpxs.width as f64 * self.draw_text.font_scale as f64
            + self.layout.padding.left
            + self.layout.padding.right
            + self.walk.margin.left
            + self.walk.margin.right
    }

    pub fn draw_item(&mut self, cx: &mut Cx2d, label: &str) {
        self.draw_bg.begin(cx, self.walk, self.layout);
        let words = if self.heading { &mut self.draw_heading } else { &mut self.draw_text };
        words.draw_walk(cx, Walk::fit(), Align::default(), label);
        self.draw_bg.end(cx);
    }

    pub fn handle_event_with(
        &mut self,
        cx: &mut Cx,
        event: &Event,
        sweep_area: Area,
        dispatch_action: &mut dyn FnMut(&mut Cx, PopupMenuItemAction),
    ) {
        if self.animator_handle_event(cx, event).must_redraw() {
            self.draw_bg.area().redraw(cx);
        }
        if self.off {
            return;
        }

        match event.hits_with_options(
            cx,
            self.draw_bg.area(),
            HitOptions::new().with_sweep_area(sweep_area),
        ) {
            Hit::FingerHoverIn(_) => {
                self.animator_play(cx, ids!(hover.on));
            }
            Hit::FingerHoverOut(_) => {
                self.animator_play(cx, ids!(hover.off));
            }
            Hit::FingerDown(fe) if fe.is_primary_hit() => {
                dispatch_action(cx, PopupMenuItemAction::WasSweeped);
                self.animator_play(cx, ids!(hover.on));
                self.animator_play(cx, ids!(active.on));
            }
            Hit::FingerUp(se) if se.is_primary_hit() => {
                if !se.is_sweep {
                    dispatch_action(cx, PopupMenuItemAction::WasSelected);
                } else {
                    self.animator_play(cx, ids!(hover.off));
                    self.animator_play(cx, ids!(active.off));
                }
            }
            _ => {}
        }
    }
}

impl Widget for PopupMenuItem {
    fn handle_event(&mut self, _cx: &mut Cx, _event: &Event, _scope: &mut Scope) {
        // Driven by `PopupMenu::handle_event_with`, which needs the menu's
        // sweep area and action sink; nothing to do on the plain seam.
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, _scope: &mut Scope, _walk: Walk) -> DrawStep {
        let label = std::mem::take(&mut self.label);
        self.draw_item(cx, &label);
        self.label = label;
        DrawStep::done()
    }

    fn text(&self) -> String {
        self.label.clone()
    }
}

impl PopupMenu {
    fn item(&mut self, cx: &mut Cx, item_id: PopupMenuItemId) -> WidgetRef {
        let menu_item = self.menu_item;
        // `menu_item` is an object index in the popup's heap. A popup owned by a
        // Splash isolate must install that VM on Cx before the template is applied.
        let Some(vm_id) = cx.script_ref_vm_id(&self.source) else {
            return WidgetRef::empty();
        };
        self.menu_items
            .get_or_insert(cx, item_id, |cx| {
                cx.with_script_vm_id(vm_id, |vm| {
                    WidgetRef::script_from_value(vm, menu_item)
                })
            })
            .clone()
    }

    /// How wide the menu is with every one of `labels` whole on its row.
    pub fn width_for_rows<'a>(&mut self, cx: &mut Cx, labels: impl IntoIterator<Item = &'a str>) -> f64 {
        let item = self.item(cx, LiveId(0).into());
        let Some(item) = item.borrow::<PopupMenuItem>() else {
            return 0.0;
        };
        let widest = labels.into_iter().map(|label| item.width_for(cx, label)).fold(0.0, f64::max);
        widest + self.layout.padding.left + self.layout.padding.right
    }

    /// The ring round what a right click's menu is about, where the theme has one.
    pub fn draw_context_ring(&mut self, cx: &mut Cx2d, rect: Rect) {
        if self.context_ring {
            self.draw_ring.draw_abs(cx, rect);
        }
    }

    /// Finder's marks in place of the ring, where the theme has one: the backing
    /// round `picture`, the capsule at `name`. Drawn before the card, so its
    /// picture and words lie over them; the name's ink for over the capsule.
    pub fn draw_context_marks(&mut self, cx: &mut Cx2d, picture: Rect, name: Rect) -> Option<Vec4f> {
        if !self.context_ring {
            return None;
        }
        let out = dvec2(MARK_OUTSET, MARK_OUTSET);
        self.draw_backing.draw_abs(cx, Rect { pos: picture.pos - out, size: picture.size + out * 2.0 });
        self.draw_capsule.draw_abs(cx, name);
        Some(self.capsule_ink)
    }

    pub fn menu_contains_pos(&self, cx: &mut Cx, pos: Vec2d) -> bool {
        self.draw_bg.area().clipped_rect(cx).contains(pos)
    }

    /// What the menu's frame adds beside its rows, on both sides together.
    pub fn side_padding(&self) -> f64 {
        self.layout.padding.left + self.layout.padding.right
    }

    /// How far a row's words start in from the row's own edge: a Mac's rows keep a
    /// column for the ✓ before them. Read from the first row (made now if the menu
    /// hasn't drawn one yet), so a style's own padding counts.
    pub fn row_words_inset(&mut self, cx: &mut Cx) -> f64 {
        let row = self.item(cx, LiveId(0).into());
        let inset = row.borrow::<PopupMenuItem>().map(|item| item.layout.padding.left).unwrap_or(0.0);
        inset
    }

    /// How far a row's words start in from the menu's edge: its frame's padding and a
    /// row's own. A pop-up hangs its menu by this, so that a row's words lie where the
    /// pop-up asks.
    pub fn words_inset(&mut self, cx: &mut Cx) -> f64 {
        self.layout.padding.left + self.row_words_inset(cx)
    }

    /// The radius a person sees at the menu's corners: its shader's `box` takes half of it.
    fn shown_radius(&self, cx: &mut Cx2d) -> f64 {
        let mut radius = [0.0f32];
        self.draw_bg.draw_vars.get_uniform(cx, live_id!(border_radius), &mut radius);
        radius[0] as f64 * 2.0
    }

    pub fn begin(&mut self, cx: &mut Cx2d) {
        self.draw_list.begin_overlay_reuse(cx);
        cx.draw_lists[self.draw_list.id()].is_menu = true;

        let size = cx.current_pass_size();
        cx.begin_root_turtle_outset(size, dvec2(self.shadow_outset, self.shadow_outset), Layout::flow_down());

        let mut walk = self.walk;
        if let Size::Fixed(width) = walk.width {
            walk.width = Size::Fixed(width.max(self.min_width));
        }
        // Too tall for its window, a menu scrolls, as a long Mac menu does.
        let room = self.bounds(cx).size.y - 2.0 * MENU_MARGIN - self.layout.padding.height();
        walk.max_height = Some(FitBound::Abs(self.cap.map_or(room, |cap| cap.min(room))));
        let mut layout = self.layout;
        layout.scroll.y = self.scrolled.unwrap_or(0.0);
        self.draw_bg.begin(cx, walk, layout);
        // The rows alone stop at the menu's edge: a turtle's own clip takes its
        // quad too, which would cut the shadow off above and below the menu.
        self.rows_clip = cx.push_clip_rect_tracked(Rect::default());
        self.count = 0;
    }

    fn end_rows(&mut self, cx: &mut Cx2d) {
        cx.pop_clip_rect();
        self.draw_bg.end(cx);
        let menu = self.draw_bg.area().rect(cx);
        cx.update_clip_rect_at(self.rows_clip, menu);
    }

    pub fn end(&mut self, cx: &mut Cx2d, shift_area: Area, shift: Vec2d) {
        self.end_rows(cx);

        let size = self.draw_bg.area().rect(cx).size;
        let radius = self.shown_radius(cx);
        crate::web_reader::cover_web_views_overlay(Rect { pos: shift_area.rect(cx).pos + shift, size }, radius);
        cx.end_pass_sized_turtle_with_shift(shift_area, shift);
        self.draw_list.end(cx);
        self.menu_items.retain_visible();
        if let Some(init_select_item) = self.init_select_item.take() {
            self.select_item_state(cx, init_select_item);
        }
    }

    /// `end`, with the menu's top left at `at` from the top left of
    /// `shift_area` (whose window position is `origin`), moved back inside the
    /// window when that would put it past an edge.
    pub fn end_inside_window(&mut self, cx: &mut Cx2d, shift_area: Area, origin: Vec2d, at: Vec2d) {
        self.end_bounded(cx, shift_area, origin, at, true)
    }

    /// `end_inside_window` for a submenu at `at`, its menu's right edge: where
    /// the window has no room there, its right edge goes to `left_edge`, its
    /// menu's left.
    pub fn end_beside(&mut self, cx: &mut Cx2d, shift_area: Area, origin: Vec2d, at: Vec2d, left_edge: f64) {
        self.beside = Some(left_edge);
        self.end_bounded(cx, shift_area, origin, at, true)
    }

    /// Where the menu was drawn last, in the window. In the draw that drew it
    /// the menu has not moved to its place yet: see `placed_at`.
    pub fn menu_rect(&self, cx: &Cx) -> Rect {
        self.draw_bg.area().rect(cx)
    }

    /// Where the last `end_inside_window` put the menu's top left, from the top
    /// left of its `shift_area`. The menu moves there only once the frame is
    /// laid out: until then `menu_rect` and `item_rect` are from the menu's own
    /// top left, and what goes beside it in the same draw adds this.
    pub fn placed_at(&self) -> Vec2d {
        self.placed_at
    }

    /// How far its first row sits under its top.
    pub fn top_padding(&self) -> f64 {
        self.layout.padding.top
    }

    /// `end_inside_window` for a pop-up button: past the right edge it slides
    /// back, where a context menu opens to the left of the pointer.
    pub fn end_slid_inside_window(&mut self, cx: &mut Cx2d, shift_area: Area, origin: Vec2d, at: Vec2d) {
        self.end_bounded(cx, shift_area, origin, at, false)
    }

    /// Where a menu may go. A hosted module's tile: its pass may be a capture of
    /// the tile, drawn in the window's coordinates, so the pass's size says nothing
    /// of where.
    fn bounds(&self, cx: &mut Cx2d) -> Rect {
        cx.global::<ModalBounds>().0.unwrap_or_else(|| Rect {
            pos: dvec2(0.0, 0.0),
            size: cx.current_pass_size(),
        })
    }

    fn end_bounded(&mut self, cx: &mut Cx2d, shift_area: Area, origin: Vec2d, at: Vec2d, flips: bool) {
        // A turtle's used height counts the padding above its rows.
        let rows = cx.turtle().used().y - self.layout.padding.top;
        self.end_rows(cx);
        let size = self.draw_bg.area().rect(cx).size;
        let bounds = self.bounds(cx);
        let (left, top) = (bounds.pos.x + MENU_MARGIN, bounds.pos.y + MENU_MARGIN);
        let (right, bottom) = (bounds.pos.x + bounds.size.x - MENU_MARGIN, bounds.pos.y + bounds.size.y - MENU_MARGIN);
        let mut at = at;
        let over = rows - (size.y - self.layout.padding.height());
        self.overflow = if over > 0.5 { over } else { 0.0 };
        if self.overflow > 0.0 && self.scrolled.is_none() {
            // Opened with its current row far down: that row where it was asked for.
            self.scrolled = Some((top - origin.y - at.y).clamp(0.0, self.overflow));
            // Asked for while it draws: `redraw()` would be dropped, and the menu would wait
            // for the next pointer move to stand where it belongs.
            cx.redraw_area_in_draw(self.draw_bg.area());
        } else if !flips && self.scrolled.is_none() && origin.y + at.y < top - 0.5 {
            // A pop-up whose current row, over its button, would put the menu's top past
            // the window's: the rows above are cut off and come back with the arrow, as a
            // Mac's do at the screen's edge. Sliding the menu down would put another row
            // over the button. A button closer to the top than the arrow is tall keeps its
            // row just under the arrow.
            let lift = (top + ARROW_BAND - origin.y).max(0.0);
            let cut = top - origin.y - at.y - lift;
            if cut > 0.5 && size.y - cut > 3.0 * ARROW_BAND {
                self.cap = Some(size.y - cut);
                self.scrolled = Some(cut);
                cx.redraw_area_in_draw(self.draw_bg.area());
            }
        }
        self.draw_arrows(cx);
        let beside = self.beside.take();
        if origin.x + at.x + size.x > right {
            // A Mac's context menu opens to the left of the pointer there, and a
            // submenu at its menu's left.
            at.x = if let Some(edge) = beside {
                (edge - size.x - origin.x).max(left - origin.x)
            } else if flips {
                (at.x - size.x).max(left - origin.x)
            } else {
                right - size.x - origin.x
            };
        }
        if origin.y + at.y + size.y > bottom {
            at.y = bottom - size.y - origin.y;
        }
        at.y = at.y.max(top - origin.y);
        at.x = at.x.max(left - origin.x);
        self.placed_at = at;
        let radius = self.shown_radius(cx);
        crate::web_reader::cover_web_views_overlay(Rect { pos: origin + at, size }, radius);
        cx.end_pass_sized_turtle_with_shift(shift_area, at);
        self.draw_list.end(cx);
        self.menu_items.retain_visible();
        if let Some(item) = self.init_select_item.take() {
            self.select_item_state(cx, item);
        }
    }

    /// A menu that runs on says so at the end it runs on past, and its rows
    /// stop short of the arrow, as a long Mac menu's do.
    fn draw_arrows(&mut self, cx: &mut Cx2d) {
        let scrolled = self.scrolled.unwrap_or(0.0);
        self.arrows = (self.overflow > 0.0 && scrolled > 0.5, self.overflow > 0.0 && scrolled < self.overflow - 0.5);
        let menu = self.draw_bg.area().rect(cx);
        let (above, below) = (if self.arrows.0 { ARROW_BAND } else { 0.0 }, if self.arrows.1 { ARROW_BAND } else { 0.0 });
        cx.update_clip_rect_at(self.rows_clip, Rect {
            pos: menu.pos + dvec2(0.0, above),
            size: dvec2(menu.size.x, (menu.size.y - above - below).max(0.0)),
        });
        if self.arrows.0 {
            self.draw_arrow.up = 1.0;
            self.draw_arrow.draw_abs(cx, Rect { pos: menu.pos, size: dvec2(menu.size.x, ARROW_BAND) });
        }
        if self.arrows.1 {
            self.draw_arrow.up = 0.0;
            self.draw_arrow.draw_abs(cx, Rect { pos: menu.pos + dvec2(0.0, menu.size.y - ARROW_BAND), size: dvec2(menu.size.x, ARROW_BAND) });
        }
    }

    /// Which way the arrow under the pointer scrolls; none off them.
    fn arrow_under(&self, cx: &mut Cx, pos: Vec2d) -> f64 {
        let menu = self.draw_bg.area().clipped_rect(cx);
        if !menu.contains(pos) {
            return 0.0;
        }
        if self.arrows.0 && pos.y < menu.pos.y + ARROW_BAND {
            -ARROW_STEP
        } else if self.arrows.1 && pos.y >= menu.pos.y + menu.size.y - ARROW_BAND {
            ARROW_STEP
        } else {
            0.0
        }
    }

    pub fn redraw(&mut self, cx: &mut Cx) {
        self.draw_list.redraw(cx);
    }

    /// The rule between two groups of items.
    pub fn draw_separator(&mut self, cx: &mut Cx2d) {
        let walk = Walk {
            width: Size::fill(),
            height: Size::Fixed(1.0),
            margin: Inset { left: 8.0, right: 8.0, top: 4.0, bottom: 4.0 },
            ..Walk::default()
        };
        self.draw_separator.draw_walk(cx, walk);
    }

    /// Marks `which_id` as the item the keyboard is on.
    pub fn highlight_item(&mut self, cx: &mut Cx, which_id: PopupMenuItemId) {
        self.select_item_state(cx, which_id);
        if self.overflow <= 0.0 {
            return;
        }
        let Some(item) = self.menu_items.get(&which_id) else {
            return;
        };
        let row = item.area().rect(cx);
        let menu = self.draw_bg.area().rect(cx);
        let top = menu.pos.y + self.layout.padding.top + ARROW_BAND;
        let bottom = menu.pos.y + menu.size.y - self.layout.padding.bottom - ARROW_BAND;
        if row.pos.y < top {
            self.scroll_by(cx, row.pos.y - top);
        } else if row.pos.y + row.size.y > bottom {
            self.scroll_by(cx, row.pos.y + row.size.y - bottom);
        }
    }

    fn scroll_by(&mut self, cx: &mut Cx, by: f64) {
        let scrolled = (self.scrolled.unwrap_or(0.0) + by).clamp(0.0, self.overflow);
        if self.scrolled != Some(scrolled) {
            self.scrolled = Some(scrolled);
            self.draw_list.redraw(cx);
        }
    }

    pub fn draw_item(&mut self, cx: &mut Cx2d, item_id: PopupMenuItemId, label: &str) {
        self.draw_item_dimmed(cx, item_id, label, false);
    }

    /// Draw a selectable item using the disabled palette. This is visual
    /// metadata only: dimmed entries still receive pointer and keyboard input.
    pub fn draw_item_dimmed(
        &mut self,
        cx: &mut Cx2d,
        item_id: PopupMenuItemId,
        label: &str,
        dimmed: bool,
    ) {
        self.draw_row(cx, item_id, label, dimmed, false);
    }

    /// A section's heading row, as a Mac's menus have since macOS 14: smaller,
    /// bold and quiet words that can't be chosen; the pointer passes it by.
    pub fn draw_heading(&mut self, cx: &mut Cx2d, item_id: PopupMenuItemId, label: &str) {
        self.draw_row(cx, item_id, label, true, true);
        if let Some(mut menu_item) = self.item(cx, item_id).borrow_mut::<PopupMenuItem>() {
            menu_item.off = true;
        }
    }

    fn draw_row(&mut self, cx: &mut Cx2d, item_id: PopupMenuItemId, label: &str, dimmed: bool, heading: bool) {
        self.count += 1;

        let item = self.item(cx, item_id);
        if let Some(mut menu_item) = item.borrow_mut::<PopupMenuItem>() {
            menu_item.label = label.to_string();
            menu_item.off = false;
            menu_item.heading = heading;
            menu_item.animator_cut(
                cx,
                if dimmed {
                    ids!(disabled.on)
                } else {
                    ids!(disabled.off)
                },
            );
            menu_item.animator_cut(
                cx,
                if self.ticked_item == Some(item_id) || self.ticked_also.contains(&item_id) {
                    ids!(ticked.on)
                } else {
                    ids!(ticked.off)
                },
            );
            menu_item.animator_cut(cx, if self.subs.contains(&item_id) { ids!(sub.on) } else { ids!(sub.off) });
        }
        // Re-seat on every draw: one menu instance is shared by every dropdown
        // that uses the same template, so the items belong to whichever
        // dropdown has the menu open right now.
        cx.widget_tree_insert_child(self.tree_parent, item_id.0, item.clone());
        // Through the widget seam, so the item counts as its own nesting level
        // and the design tweaker's plane pick lands on it.
        item.draw_all(cx, &mut Scope::empty());
    }

    /// Draw an item that can't be chosen now, as a Mac's menu greys one: unlike
    /// [`draw_item_dimmed`](Self::draw_item_dimmed), the pointer passes it by.
    pub fn draw_item_off(&mut self, cx: &mut Cx2d, item_id: PopupMenuItemId, label: &str) {
        self.draw_item_dimmed(cx, item_id, label, true);
        if let Some(mut menu_item) = self.item(cx, item_id).borrow_mut::<PopupMenuItem>() {
            menu_item.off = true;
        }
    }

    /// Where an item was drawn last, in the window.
    pub fn item_rect(&self, cx: &Cx, item_id: PopupMenuItemId) -> Option<Rect> {
        self.menu_items.get(&item_id).map(|item| item.area().rect(cx))
    }

    /// The item drawn under `pos`, if the menu is.
    pub fn item_under(&self, cx: &mut Cx, pos: Vec2d) -> Option<PopupMenuItemId> {
        if !self.menu_contains_pos(cx, pos) {
            return None;
        }
        self.menu_items.iter().find(|(_, item)| item.area().rect(cx).contains(pos)).map(|(id, _)| *id)
    }

    /// The items as widgets, for whoever enumerates children (the DropDown).
    pub fn item_refs(&self) -> impl Iterator<Item = (LiveId, WidgetRef)> + '_ {
        self.menu_items
            .iter()
            .map(|(id, item)| (id.0, item.clone()))
    }

    pub fn init_select_item(&mut self, which_id: PopupMenuItemId) {
        self.init_select_item = Some(which_id);
        self.ticked_item = Some(which_id);
        self.ticked_also.clear();
        self.first_tap = true;
        self.scrolled = None;
        self.cap = None;
        self.arrow_held = 0.0;
    }

    /// No row lit: the menu is shared and keeps the row last picked.
    pub fn clear_item_states(&mut self, cx: &mut Cx) {
        self.scrolled = None;
        self.cap = None;
        self.arrow_held = 0.0;
        for (_, item) in &mut *self.menu_items {
            if let Some(mut item) = item.borrow_mut::<PopupMenuItem>() {
                item.animator_cut(cx, ids!(active.off));
                item.animator_cut(cx, ids!(hover.off));
            }
        }
    }

    fn select_item_state(&mut self, cx: &mut Cx, which_id: PopupMenuItemId) {
        for (id, item) in &mut *self.menu_items {
            let Some(mut item) = item.borrow_mut::<PopupMenuItem>() else {
                continue;
            };
            if *id == which_id {
                item.animator_cut(cx, ids!(active.on));
                item.animator_cut(cx, ids!(hover.on));
            } else {
                item.animator_cut(cx, ids!(active.off));
                item.animator_cut(cx, ids!(hover.off));
            }
        }
    }

    pub fn handle_event_with(
        &mut self,
        cx: &mut Cx,
        event: &Event,
        sweep_area: Area,
        dispatch_action: &mut dyn FnMut(&mut Cx, PopupMenuAction),
    ) {
        if let Event::Scroll(e) = event {
            if self.menu_contains_pos(cx, e.abs) && !e.handled_y.get() {
                e.handled_y.set(true);
                if self.overflow > 0.0 {
                    self.scroll_by(cx, e.scroll.y);
                }
            }
        }
        if let Event::MouseMove(e) = event {
            let held = self.arrow_under(cx, e.abs);
            if held != 0.0 && self.arrow_held == 0.0 {
                self.arrow_frame = cx.new_next_frame();
            }
            self.arrow_held = held;
        }
        if self.arrow_frame.is_event(event).is_some() && self.arrow_held != 0.0 {
            let before = self.scrolled;
            self.scroll_by(cx, self.arrow_held);
            if self.scrolled != before {
                self.arrow_frame = cx.new_next_frame();
            } else {
                self.arrow_held = 0.0;
            }
        }
        let mut actions = Vec::new();
        for (item_id, node) in self.menu_items.iter_mut() {
            let Some(mut node) = node.borrow_mut::<PopupMenuItem>() else {
                continue;
            };
            node.handle_event_with(cx, event, sweep_area, &mut |_, e| {
                actions.push((*item_id, e))
            });
        }

        for (node_id, action) in actions {
            match action {
                PopupMenuItemAction::MightBeSelected => {
                    if self.first_tap {
                        self.first_tap = false;
                    } else {
                        self.select_item_state(cx, node_id);
                        dispatch_action(cx, PopupMenuAction::WasSelected(node_id));
                    }
                }
                PopupMenuItemAction::WasSweeped => {
                    self.select_item_state(cx, node_id);
                    dispatch_action(cx, PopupMenuAction::WasSweeped(node_id));
                }
                PopupMenuItemAction::WasSelected => {
                    self.select_item_state(cx, node_id);
                    dispatch_action(cx, PopupMenuAction::WasSelected(node_id));
                }
                _ => (),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popup_item_is_instantiated_in_the_popup_owners_vm() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        cx.with_vm(crate::script_mod);
        let vm_id = cx.alloc_splash_vm();
        let mut popup = cx.with_script_vm_id(vm_id, PopupMenu::script_new_with_default);
        let popup_heap = popup.source.heap_key();

        let item = popup.item(&mut cx, PopupMenuItemId(LiveId(1)));
        let item = item
            .borrow::<PopupMenuItem>()
            .expect("popup template should instantiate a PopupMenuItem");

        assert_eq!(item.source.heap_key(), popup_heap);
    }
}
