//! A right-click menu for a native widget that draws its own rows: the shared
//! `PopupMenu` at the pointer, with what a `GestureView`'s `menu:` and a text
//! field's menu give theirs (the highlight, the keys, a press that closes it).
//! The owner decides when it opens and what its rows are, and acts on a choice.
//!
//! The owner's DSL says `popup_menu: mod.widgets.PopupMenu{}` for a
//! `#[live] popup_menu: ScriptValue`. It offers its events here first, and draws
//! this at the end of its own `draw_walk`.

use crate::{
    drop_down::{PopupMenuGlobal, PopupMenuKey, SUB_MENU_HEAP},
    gesture_view::MenuPressClaim,
    makepad_draw::*,
    popup_menu::{PopupMenu, PopupMenuAction},
    widget::*,
    widget_async::CxSplashVmExt,
};

/// A sheet takes the pointer, so what lay under the pointer as it opened hears no
/// move that would tell it the pointer left, and it stays lit. After the sheet has
/// had a move, this marks it taken if it is over the owner and says to offer it to
/// the tree under the sheet too: nothing there lights, and what was lit goes out.
pub fn pass_move_under_sheet(cx: &Cx, event: &Event, owner: Area) -> bool {
    let Event::MouseMove(moved) = event else {
        return false;
    };
    if cx.fingers.first_mouse_button.is_some() {
        return false;
    }
    if moved.handled.get().is_empty() && owner.clipped_rect(cx).contains(moved.abs) {
        moved.handled.set(owner);
    }
    true
}

/// One row of the menu; its title `"-"` is a rule.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextRow {
    pub title: String,
    /// A row with nothing to act on is grey, and the pointer passes it by.
    pub live: bool,
    /// A choice that is on, ticked: a menu may tick several (a Mac's Repeat days).
    pub ticked: bool,
    /// A Mac's submenu: the row opens these beside it when the pointer rests on
    /// it (or on the Right arrow) and is never chosen itself. They are numbered
    /// after every row of the menu (`sub_index`).
    pub sub: Vec<ContextRow>,
}

impl ContextRow {
    pub fn new(title: &str, live: bool) -> Self {
        Self { title: title.into(), live, ticked: false, sub: Vec::new() }
    }
    pub fn rule() -> Self {
        Self { title: "-".into(), live: false, ticked: false, sub: Vec::new() }
    }
    /// The row, ticked when `on`.
    pub fn ticked(mut self, on: bool) -> Self {
        self.ticked = on;
        self
    }
    /// The row, opening `rows` beside it as its submenu.
    pub fn with_sub(mut self, rows: Vec<ContextRow>) -> Self {
        self.sub = rows;
        self
    }
}

/// The number `ContextMenuEvent::Chosen` gives row `child` of row `parent`'s
/// submenu: after every row of the menu, the submenus' rows in order.
pub fn sub_index(rows: &[ContextRow], parent: usize, child: usize) -> usize {
    rows.len() + rows[..parent].iter().map(|row| row.sub.len()).sum::<usize>() + child
}

/// What an event did to the menu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContextMenuEvent {
    /// It is the owner's, as if there were no menu.
    Ignored,
    /// The menu took it.
    Spent,
    /// The person chose this row: its index in the rows, or `sub_index` for a
    /// submenu's.
    Chosen(usize),
}

#[derive(Clone, Copy)]
struct Placed {
    origin: DVec2,
    at: DVec2,
    keyboard: Option<usize>,
}

/// An open submenu: the row it hangs from, and the keyboard's row in it once
/// the keys went into it.
#[derive(Clone, Copy)]
struct OpenSub {
    parent: usize,
    keyboard: Option<usize>,
}

/// Where the menu's template lives and which area owns it, as the owner has them:
/// `self.view.source`, its `popup_menu`, `self.view.area()`.
#[derive(Clone, Copy)]
pub struct ContextMenuOwner<'a> {
    pub source: &'a ScriptObjectRef,
    pub template: ScriptValue,
    pub area: Area,
}

impl ContextMenuOwner<'_> {
    fn key(&self) -> PopupMenuKey {
        PopupMenuKey { heap: self.source.heap_key(), template: self.template }
    }

    /// The second instance of the template, an open submenu's.
    fn sub_key(&self) -> PopupMenuKey {
        PopupMenuKey { heap: self.source.heap_key() | SUB_MENU_HEAP, template: self.template }
    }
}

/// The next live row from `from` (none: the first or last), `step` 1 or -1.
fn next_live(rows: &[ContextRow], from: Option<usize>, step: isize) -> Option<usize> {
    let count = rows.len() as isize;
    let mut at = from.map_or(if step > 0 { -1 } else { count }, |i| i as isize);
    for _ in 0..count {
        at = (at + step + count) % count;
        if rows[at as usize].live {
            return Some(at as usize);
        }
    }
    None
}

#[derive(Default)]
pub struct ContextMenu {
    placed: Option<Placed>,
    rows: Vec<ContextRow>,
    ticked: Option<usize>,
    closing: bool,
    /// A toolbar's pull-down: past the window's edge it slides back, where a
    /// right click's menu opens to the other side of the pointer.
    slides: bool,
    /// A pop-up button's menu is at least as wide as its button (`at_least`).
    least: f64,
    sub: Option<OpenSub>,
}

impl ContextMenu {
    pub fn is_open(&self) -> bool {
        self.placed.is_some()
    }

    /// Open at the window point `abs`, on the press at `time`.
    pub fn open(&mut self, cx: &mut Cx, owner: ContextMenuOwner, abs: DVec2, time: f64, rows: Vec<ContextRow>) {
        self.open_ticked(cx, owner, abs, time, rows, None)
    }

    /// `open_ticked` for a menu that hangs from a tool in a toolbar.
    pub fn open_pull_down(&mut self, cx: &mut Cx, owner: ContextMenuOwner, abs: DVec2, time: f64, rows: Vec<ContextRow>, ticked: Option<usize>) {
        self.open_ticked(cx, owner, abs, time, rows, ticked);
        self.slides = true;
        // On a Mac it hangs from the control under the pointer, which keeps the
        // control's pointer: to a Mac window's toolbar band the plain arrow means an
        // empty stretch, and after Escape the next press on the tool would move the window.
        if self.is_open() && crate::desktop_style::is_macos(cx) {
            let cursor = crate::desktop_style::control_cursor(cx);
            cx.set_cursor(cursor);
        }
    }

    /// The open menu is at least `width` wide: a pop-up button's, its button's.
    pub fn at_least(&mut self, width: f64) {
        self.least = width;
    }

    /// `open`, with one row ticked: the place something is in now.
    pub fn open_ticked(&mut self, cx: &mut Cx, owner: ContextMenuOwner, abs: DVec2, time: f64, rows: Vec<ContextRow>, ticked: Option<usize>) {
        self.slides = false;
        self.least = 0.0;
        self.sub = None;
        if rows.is_empty() || owner.template.is_nil() {
            return;
        }
        let Some(vm_id) = cx.script_ref_vm_id(owner.source) else {
            return;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let Ok(mut map) = global.map.try_borrow_mut() else {
            return;
        };
        let template = owner.template;
        map.get_or_insert(cx, owner.key(), |cx| {
            cx.with_script_vm_id(vm_id, |vm| PopupMenu::script_from_value(vm, template))
        })
        .clear_item_states(cx);
        drop(map);
        // The views around the owner leave this press to it.
        cx.global::<MenuPressClaim>().time = time;
        let origin = owner.area.rect(cx).pos;
        self.placed = Some(Placed { origin, at: abs - origin, keyboard: None });
        self.rows = rows;
        self.ticked = ticked;
        cx.sweep_take(owner.area);
        cx.set_cursor(MouseCursor::Default);
        owner.area.redraw(cx);
    }

    pub fn close(&mut self, cx: &mut Cx, area: Area) {
        self.sub = None;
        if self.placed.take().is_some() {
            cx.sweep_unlock(area);
            area.redraw(cx);
        }
    }

    /// Row `parent`'s submenu opens beside it, with the keyboard on its first
    /// row when `keys`.
    fn open_sub(&mut self, cx: &mut Cx, owner: ContextMenuOwner, parent: usize, keys: bool) {
        let Some(row) = self.rows.get(parent).filter(|row| row.live && !row.sub.is_empty()) else {
            return;
        };
        let keyboard = if keys { next_live(&row.sub, None, 1) } else { None };
        if self.sub.is_some_and(|sub| sub.parent == parent) && !keys {
            return;
        }
        if !self.sub.is_some_and(|sub| sub.parent == parent) {
            let Some(vm_id) = cx.script_ref_vm_id(owner.source) else {
                return;
            };
            let global = cx.global::<PopupMenuGlobal>().clone();
            let Ok(mut map) = global.map.try_borrow_mut() else {
                return;
            };
            let template = owner.template;
            map.get_or_insert(cx, owner.sub_key(), |cx| {
                cx.with_script_vm_id(vm_id, |vm| PopupMenu::script_from_value(vm, template))
            })
            .clear_item_states(cx);
        }
        self.sub = Some(OpenSub { parent, keyboard });
        if keys {
            if let Some(placed) = &mut self.placed {
                placed.keyboard = Some(parent);
            }
        }
        owner.area.redraw(cx);
    }

    /// An open submenu hears first: its rows lie past the menu's edge. `Some`
    /// when it took the event.
    fn sub_event(&mut self, cx: &mut Cx, event: &Event, owner: ContextMenuOwner) -> Option<ContextMenuEvent> {
        let mut sub = self.sub?;
        let area = owner.area;
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let sub_menu = map.get_mut(&owner.sub_key())?;
        let mut chosen = None;
        sub_menu.handle_event_with(cx, event, area, &mut |_, action| {
            if let PopupMenuAction::WasSelected(id) = action {
                chosen = Some(id.0.0 as usize);
            }
        });
        let pointer = match event {
            Event::MouseDown(e) => Some(e.abs),
            Event::MouseUp(e) => Some(e.abs),
            Event::MouseMove(e) => Some(e.abs),
            _ => None,
        };
        let inside = pointer.is_some_and(|at| sub_menu.menu_contains_pos(cx, at));
        let rows = &self.rows[sub.parent].sub;
        let mut answer = None;
        match event {
            // The pointer takes over from the keys.
            Event::MouseMove(_) if inside => sub.keyboard = None,
            Event::KeyDown(key) if sub.keyboard.is_some() => match key.key_code {
                KeyCode::ArrowDown | KeyCode::ArrowUp => {
                    let step = if key.key_code == KeyCode::ArrowDown { 1 } else { -1 };
                    if let Some(at) = next_live(rows, sub.keyboard, step) {
                        sub.keyboard = Some(at);
                        sub_menu.highlight_item(cx, LiveId(at as u64).into());
                        sub_menu.redraw(cx);
                    }
                    answer = Some(ContextMenuEvent::Spent);
                }
                KeyCode::ReturnKey | KeyCode::NumpadEnter => chosen = sub.keyboard,
                KeyCode::ArrowRight => answer = Some(ContextMenuEvent::Spent),
                KeyCode::ArrowLeft => {
                    self.sub = None;
                    area.redraw(cx);
                    return Some(ContextMenuEvent::Spent);
                }
                _ => {}
            },
            _ => {}
        }
        drop(map);
        self.sub = Some(sub);
        if let Some(child) = chosen.filter(|child| self.rows[sub.parent].sub.get(*child).is_some_and(|row| row.live)) {
            let index = sub_index(&self.rows, sub.parent, child);
            self.close(cx, area);
            return Some(ContextMenuEvent::Chosen(index));
        }
        if answer.is_some() {
            return answer;
        }
        if inside {
            if let Event::MouseDown(e) = event {
                if e.handled.get().is_empty() {
                    e.handled.set(area);
                }
            }
            return Some(ContextMenuEvent::Spent);
        }
        None
    }

    /// While it is open, the pointer and the keys are the menu's.
    pub fn handle_event(&mut self, cx: &mut Cx, event: &Event, owner: ContextMenuOwner) -> ContextMenuEvent {
        let area = owner.area;
        if self.closing && matches!(event, Event::MouseDown(_) | Event::MouseUp(_)) {
            self.closing = false;
            cx.sweep_unlock(area);
            if matches!(event, Event::MouseUp(_)) {
                return ContextMenuEvent::Spent;
            }
        }
        if self.placed.is_none() {
            return ContextMenuEvent::Ignored;
        }
        if let Some(answer) = self.sub_event(cx, event, owner) {
            return answer;
        }
        let Some(mut placed) = self.placed else {
            return ContextMenuEvent::Ignored;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let Some(menu) = map.get_mut(&owner.key()) else {
            drop(map);
            self.close(cx, area);
            return ContextMenuEvent::Ignored;
        };
        let mut chosen = None;
        let mut close = false;
        menu.handle_event_with(cx, event, area, &mut |_, action| {
            if let PopupMenuAction::WasSelected(id) = action {
                chosen = Some(id.0.0 as usize);
            }
        });
        let has_sub = |rows: &[ContextRow], index: usize| rows.get(index).is_some_and(|row| row.live && !row.sub.is_empty());
        // A row with a submenu opens it, and is never chosen itself.
        let mut open_sub = None;
        if let Some(index) = chosen.filter(|index| has_sub(&self.rows, *index)) {
            chosen = None;
            open_sub = Some((index, false));
        }
        let mut leave_sub = false;
        match event {
            Event::MouseMove(e) => match menu.item_under(cx, e.abs).map(|id| id.0.0 as usize) {
                Some(index) if has_sub(&self.rows, index) => open_sub = open_sub.or(Some((index, false))),
                // Another row of the menu: the submenu goes.
                Some(_) => leave_sub = self.sub.is_some(),
                None => {}
            },
            Event::MouseDown(e) if !menu.menu_contains_pos(cx, e.abs) => {
                close = true;
                // A left press only closes the menu. A view can read a press someone
                // handled, so the lock stays until its release.
                if e.button.is_primary() {
                    e.handled.set(area);
                    self.closing = true;
                }
            }
            // A grey row, or a rule: the press is still the menu's.
            Event::MouseDown(e) if e.handled.get().is_empty() => e.handled.set(area),
            Event::KeyDown(key) => match key.key_code {
                KeyCode::Escape => close = true,
                KeyCode::ReturnKey | KeyCode::NumpadEnter => match placed.keyboard {
                    Some(index) if has_sub(&self.rows, index) => open_sub = Some((index, true)),
                    keyboard => {
                        chosen = keyboard;
                        close = chosen.is_none();
                    }
                },
                KeyCode::ArrowRight => {
                    if let Some(index) = placed.keyboard.filter(|index| has_sub(&self.rows, *index)) {
                        open_sub = Some((index, true));
                    }
                }
                KeyCode::ArrowDown | KeyCode::ArrowUp => {
                    let step = if key.key_code == KeyCode::ArrowDown { 1 } else { -1 };
                    if let Some(at) = next_live(&self.rows, placed.keyboard, step) {
                        placed.keyboard = Some(at);
                        menu.highlight_item(cx, LiveId(at as u64).into());
                        menu.redraw(cx);
                    }
                    self.placed = Some(placed);
                    leave_sub = self.sub.is_some();
                }
                _ => {}
            },
            _ => {}
        }
        drop(map);
        if leave_sub {
            self.sub = None;
            area.redraw(cx);
        }
        if let Some((index, keys)) = open_sub {
            self.open_sub(cx, owner, index, keys);
        }
        if let Some(index) = chosen {
            self.close(cx, area);
            return ContextMenuEvent::Chosen(index);
        }
        if close {
            self.close(cx, area);
            if self.closing {
                cx.sweep_take(area);
            }
            // A right press goes on, and opens the menu of what it landed on.
            return if matches!(event, Event::MouseDown(e) if !e.button.is_primary()) {
                ContextMenuEvent::Ignored
            } else {
                ContextMenuEvent::Spent
            };
        }
        if matches!(
            event,
            Event::MouseDown(_) | Event::MouseUp(_) | Event::MouseMove(_) | Event::KeyDown(_) | Event::KeyUp(_) | Event::TextInput(_) | Event::Scroll(_)
        ) {
            ContextMenuEvent::Spent
        } else {
            ContextMenuEvent::Ignored
        }
    }

    /// At the end of the owner's own draw. `uid` is the owner's widget, whose
    /// children the rows read as in the widget tree.
    pub fn draw(&mut self, cx: &mut Cx2d, uid: WidgetUid, owner: ContextMenuOwner) {
        let Some(placed) = self.placed else {
            return;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let Some(menu) = map.get_mut(&owner.key()) else {
            return;
        };
        let macos = crate::desktop_style::is_macos(cx);
        // One menu instance serves everything with the same template.
        menu.tree_parent = uid;
        // 180 points; a Mac's is as wide as its widest row, if that is wider,
        // with room for a submenu's chevron.
        let chevrons = if self.rows.iter().any(|row| !row.sub.is_empty()) { 16.0 } else { 0.0 };
        let rows = if macos {
            menu.width_for_rows(cx, self.rows.iter().filter(|row| row.title != "-").map(|row| row.title.as_str())) + chevrons
        } else {
            0.0
        };
        menu.min_width = rows.ceil().max(180.0).max(self.least);
        menu.ticked_item = self.ticked.map(|i| LiveId(i as u64).into());
        menu.ticked_also = self.rows.iter().enumerate().filter(|(_, row)| row.ticked).map(|(i, _)| LiveId(i as u64).into()).collect();
        menu.subs = self.rows.iter().enumerate().filter(|(_, row)| !row.sub.is_empty()).map(|(i, _)| LiveId(i as u64).into()).collect();
        // The row an open submenu hangs from stays lit, as a Mac's does.
        if let Some(sub) = self.sub {
            menu.highlight_item(cx, LiveId(sub.parent as u64).into());
        }
        menu.begin(cx);
        for (index, row) in self.rows.iter().enumerate() {
            if row.title == "-" {
                menu.draw_separator(cx);
            } else if row.live {
                menu.draw_item(cx, LiveId(index as u64).into(), &row.title);
            } else {
                menu.draw_item_off(cx, LiveId(index as u64).into(), &row.title);
            }
        }
        if self.slides {
            menu.end_slid_inside_window(cx, owner.area, placed.origin, placed.at);
        } else {
            menu.end_inside_window(cx, owner.area, placed.origin, placed.at);
        }
        // The submenu, its first row level with the row it hangs from, at the
        // menu's right edge, or at its left where the window has no room. The
        // menu moves to its place once the frame is laid out: here its rects are
        // still from its own top left, so the submenu goes by where it was put.
        let Some(sub) = self.sub else {
            return;
        };
        let (Some(row), frame) = (menu.item_rect(cx, LiveId(sub.parent as u64).into()), menu.menu_rect(cx)) else {
            return;
        };
        let menu_at = menu.placed_at();
        let Some(sub_menu) = map.get_mut(&owner.sub_key()) else {
            return;
        };
        let rows = &self.rows[sub.parent].sub;
        sub_menu.tree_parent = uid;
        let width = if macos {
            sub_menu.width_for_rows(cx, rows.iter().filter(|row| row.title != "-").map(|row| row.title.as_str()))
        } else {
            0.0
        };
        sub_menu.min_width = width.ceil().max(120.0);
        sub_menu.ticked_item = None;
        sub_menu.ticked_also = rows.iter().enumerate().filter(|(_, row)| row.ticked).map(|(i, _)| LiveId(i as u64).into()).collect();
        sub_menu.subs.clear();
        if let Some(at) = sub.keyboard {
            sub_menu.highlight_item(cx, LiveId(at as u64).into());
        }
        sub_menu.begin(cx);
        for (index, row) in rows.iter().enumerate() {
            if row.title == "-" {
                sub_menu.draw_separator(cx);
            } else if row.live {
                sub_menu.draw_item(cx, LiveId(index as u64).into(), &row.title);
            } else {
                sub_menu.draw_item_off(cx, LiveId(index as u64).into(), &row.title);
            }
        }
        let at = menu_at + dvec2(frame.size.x - 3.0, row.pos.y - frame.pos.y - sub_menu.top_padding());
        sub_menu.end_beside(cx, owner.area, placed.origin, at, placed.origin.x + menu_at.x + 3.0);
    }
}
