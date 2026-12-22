//! Gestures for script apps: a View whose taps, long presses, swipes, drags
//! and pinches call the app's script, and a bottom sheet that rests at three
//! heights and follows the finger between them.
//!
//! Recognition stays native. A pinch or a drag is dozens of touch updates a
//! second; handing each to script would spend an installed app's instruction
//! budget on arithmetic and stutter on an old phone. `GestureView` calls the
//! script once per recognized gesture, and for the continuous ones (a drag, a
//! pinch) at most once a frame and only when the value moved. `SheetView`
//! needs no script at all while it moves; it tells the app where it came to
//! rest.
//!
//! Neither widget grants anything: they are vocabulary, like a Button, and
//! every isolate has them.
//!
//! ```text
//! GestureView{
//!     on_tap: |x, y| open_at(x, y)                     // `|x, y, cmd, shift|` for the keys held
//!     on_double_tap: |x, y| toggle_zoom()
//!     on_long_press: |x, y| show_menu(x, y)
//!     on_swipe: |dx, dy| if dx < 0 { next() } else { previous() }
//!     on_pan: |dx, dy, phase| drag(dx, dy, phase)      // phase 0 begin, 1 move, 2 end
//!     menu: ["Open", "-", "Delete"]                    // what a right click offers
//!     // a row may open a submenu beside it: {title: "Add to" menu: albums off: [here]};
//!     // a row of it is chosen as `on_menu(row, x, y, "Add to")`
//!     on_menu: |title| if title == "Delete" { remove() } else { open() }
//!     menu_urls: ["", "", page]                        // items that open a page
//!     menu_off: ["Delete"]                             // items shown greyed: not for now
//!     menu_current: "Paris"                            // a pop-up: `ui.<id>.open_menu()` lays the
//!                                                      // menu over the view, this row ticked and over it
//!     menu_ring: "frame"                               // the part a right click's ring goes round
//!     menu_ring_name: "name"                           // a card's name: Finder's marks in place of the
//!                                                      // ring, where the theme rings (see the field)
//!     on_pinch: |scale, x, y, phase| zoom(scale, phase) // scale relative to the pinch start
//!     on_key: |key, cmd, shift| moved(key)              // while it holds the keyboard: a press on it
//!                                                      // gives it, and `ui.<id>.focus()`. `key` by name:
//!                                                      // "ArrowLeft", "Escape", "Space", "ReturnKey", "KeyA"
//!     Image{...}
//! }
//! SheetView{ on_detent: |detent| sheet_moved(detent)  ...children }  // 0 peek, 1 half, 2 full
//! ```
//! Coordinates are relative to the view's top left.
use crate::{
    drop_down::{PopupMenuGlobal, PopupMenuKey, SUB_MENU_HEAP},
    label::Label,
    makepad_derive_widget::*,
    makepad_draw::*,
    makepad_script::ScriptFnRef,
    popup_menu::{PopupMenu, PopupMenuAction},
    view::View,
    widget::*,
    widget_async::{CxSplashVmExt, CxWidgetToScriptCallExt, ScriptAsyncResult},
};
use crate::makepad_draw::makepad_platform::event::{DigitId, TouchState, TouchUpdateEvent};

script_mod! {
    use mod.prelude.widgets_internal.*
    use mod.widgets.*

    mod.widgets.GestureViewBase = #(GestureView::register_widget(vm))
    mod.widgets.GestureView = set_type_default() do mod.widgets.GestureViewBase{
        width: Fill
        height: Fit
        popup_menu: mod.widgets.PopupMenu{}
    }

    mod.widgets.SheetViewBase = #(SheetView::register_widget(vm))
    mod.widgets.SheetView = set_type_default() do mod.widgets.SheetViewBase{
        width: Fill
        height: Fill
        flow: Down
    }
}

/// Movement under this is still a tap: a finger is never perfectly still.
const TAP_SLOP: f64 = 10.0;
/// A second tap this soon after the first, this close to it, is a double tap.
const DOUBLE_TAP_SECONDS: f64 = 0.3;
const DOUBLE_TAP_DISTANCE: f64 = 24.0;
/// A release this fast after this much travel along one axis is a swipe.
const SWIPE_DISTANCE: f64 = 60.0;
const SWIPE_SECONDS: f64 = 0.45;
/// A pinch reports again once its scale has moved this much.
const PINCH_STEP: f64 = 0.02;

/// A swipe's direction, when the travel was one: the dominant axis carries
/// at least 1.5 times the other, and far enough, fast enough.
fn swipe(dx: f64, dy: f64, seconds: f64) -> Option<(f64, f64)> {
    if seconds > SWIPE_SECONDS {
        return None;
    }
    if dx.abs() >= SWIPE_DISTANCE && dx.abs() >= dy.abs() * 1.5 {
        return Some((dx, 0.0));
    }
    if dy.abs() >= SWIPE_DISTANCE && dy.abs() >= dx.abs() * 1.5 {
        return Some((0.0, dy));
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct Contact {
    uid: u64,
    pos: DVec2,
}

/// Two fingers down: the spread they started at.
#[derive(Clone, Copy, Debug)]
struct Spread {
    first: u64,
    second: u64,
    distance: f64,
}

/// What one touch update did to a pinch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum PinchStep {
    #[default]
    Nothing,
    Began(DVec2),
    Moved(f64, DVec2),
    Ended,
}

/// Follows the fingers that started inside the view and reports a pinch.
#[derive(Clone, Debug, Default)]
pub(crate) struct PinchTracker {
    contacts: Vec<Contact>,
    spread: Option<Spread>,
}

impl PinchTracker {
    pub(crate) fn update(&mut self, event: &TouchUpdateEvent, bounds: Rect) -> PinchStep {
        for touch in &event.touches {
            match touch.state {
                TouchState::Start => {
                    if bounds.contains(touch.abs) && !self.contacts.iter().any(|c| c.uid == touch.uid) {
                        self.contacts.push(Contact { uid: touch.uid, pos: touch.abs });
                    }
                }
                TouchState::Stop | TouchState::Cancel => self.contacts.retain(|c| c.uid != touch.uid),
                TouchState::Move | TouchState::Stable => {
                    if let Some(contact) = self.contacts.iter_mut().find(|c| c.uid == touch.uid) {
                        contact.pos = touch.abs;
                    }
                }
            }
        }
        let contact = |uid: u64| self.contacts.iter().find(|c| c.uid == uid).copied();
        match self.spread {
            None if self.contacts.len() >= 2 => {
                let (first, second) = (self.contacts[0], self.contacts[1]);
                self.spread = Some(Spread {
                    first: first.uid,
                    second: second.uid,
                    // A zero spread would make every later ratio infinite.
                    distance: first.pos.distance(&second.pos).max(1.0),
                });
                PinchStep::Began((first.pos + second.pos) * 0.5)
            }
            Some(spread) => match (contact(spread.first), contact(spread.second)) {
                (Some(first), Some(second)) => PinchStep::Moved(
                    first.pos.distance(&second.pos) / spread.distance,
                    (first.pos + second.pos) * 0.5,
                ),
                _ => {
                    self.spread = None;
                    PinchStep::Ended
                }
            },
            None => PinchStep::Nothing,
        }
    }

    pub(crate) fn pinching(&self) -> bool {
        self.spread.is_some()
    }

    /// Whether any finger that started a pinch is still down: its release
    /// must not read as a tap.
    fn holding(&self) -> bool {
        !self.contacts.is_empty()
    }
}

/// One finger followed from the raw touch stream (see GestureView's
/// handle_event): where and when it went down, and what it has become.
#[derive(Clone, Copy, Debug)]
struct TouchPress {
    uid: u64,
    start: DVec2,
    time: f64,
    panning: bool,
    /// Spent on a long press: its release is no tap.
    spent: bool,
    last_sent: DVec2,
}

/// An open context menu: where it was asked for, and the item the keyboard is on.
#[derive(Clone, Copy, Debug)]
struct OpenMenu {
    /// The view's top left in the window when it opened.
    origin: DVec2,
    /// The pointer, from that top left.
    at: DVec2,
    /// `open_menu()` on a pop-up: over the view rather than at `at`.
    over_view: bool,
    /// Opened by a right click: the menu is about this view, and shows it.
    ring: bool,
    keyboard: Option<usize>,
    /// The submenu open beside a row.
    sub: Option<OpenSub>,
}

/// An open submenu: the row it hangs from, and the keyboard's row in it once
/// the keys went into it.
#[derive(Clone, Copy, Debug)]
struct OpenSub {
    parent: usize,
    keyboard: Option<usize>,
}

/// A row of a context menu: its title (`"-"` for a rule), and the rows of the
/// submenu it opens beside it, if any. A script writes a row as its title, or
/// as `{title: "Add to" menu: ["Family" "-" "Trips"] off: ["Trips"]}`.
#[derive(Clone, Debug, Default, PartialEq, Script)]
pub struct GestureMenuRow {
    #[live]
    pub title: String,
    /// The submenu's rows, `"-"` for a rule. A row with them opens them and is
    /// never chosen itself.
    #[live]
    pub menu: Vec<String>,
    /// The submenu's rows that can't be chosen now, by title: shown greyed.
    #[live]
    pub off: Vec<String>,
}

impl ScriptHook for GestureMenuRow {
    fn on_type_check(_heap: &ScriptHeap, value: ScriptValue) -> bool {
        value.is_string_like() || value.is_object()
    }

    fn on_custom_apply(&mut self, vm: &mut ScriptVm, apply: &Apply, _scope: &mut Scope, value: ScriptValue) -> bool {
        // A re-walk that carries no change keeps the row, as a String field does.
        if apply.preserves_runtime_state() {
            return value.is_string_like();
        }
        // Each apply is the whole row: nothing of what the row was before stays.
        *self = Self::default();
        if value.is_string_like() {
            vm.bx.heap.cast_to_string(value, &mut self.title);
            return true;
        }
        false
    }
}

impl GestureMenuRow {
    /// Whether row `index` of its submenu can be chosen: not a rule, not greyed.
    fn sub_live(&self, index: usize) -> bool {
        self.menu.get(index).is_some_and(|title| title != "-" && !self.off.contains(title))
    }
}

/// The next of `count` rows after `from` (none: from the first or the last) that
/// `live` says can be chosen, going down or up, round the ends.
fn next_live(count: usize, from: Option<usize>, down: bool, live: impl Fn(usize) -> bool) -> Option<usize> {
    let count = count as isize;
    let mut at = from.map_or(if down { -1 } else { count }, |i| i as isize);
    for _ in 0..count {
        at = (at + if down { 1 } else { -1 } + count) % count;
        if live(at as usize) {
            return Some(at as usize);
        }
    }
    None
}

/// A right click rings a row or a card. A view taller than this is a page, and its menu
/// is about the page.
const MENU_RING_TALLEST: f64 = 320.0;

/// A menu row at the menu's 13 points.
const POPUP_ROW_HEIGHT: f64 = 24.0;

/// The press a view inside this one already opened its menu for: the views
/// around it must not open theirs on top.
#[derive(Default)]
pub struct MenuPressClaim {
    pub time: f64,
}

/// A view's menu is up, for a host that reads a key before any widget hears it.
#[derive(Default)]
struct ViewMenuUp(bool);

/// Whether a view's menu is up: its Escape closes that menu, and nothing else.
pub fn view_menu_up(cx: &mut Cx) -> bool {
    cx.global::<ViewMenuUp>().0
}

/// That no menu is up, from a host whose key reached none.
pub fn forget_view_menu(cx: &mut Cx) {
    cx.global::<ViewMenuUp>().0 = false;
}

#[derive(Script, ScriptHook, Widget)]
pub struct GestureView {
    #[deref]
    view: View,
    #[live]
    on_tap: ScriptFnRef,
    #[live]
    on_double_tap: ScriptFnRef,
    #[live]
    on_long_press: ScriptFnRef,
    #[live]
    on_swipe: ScriptFnRef,
    #[live]
    on_pan: ScriptFnRef,
    #[live]
    on_pinch: ScriptFnRef,
    /// Keys, while this view holds the keyboard: `|key, cmd, shift|`.
    #[live]
    on_key: ScriptFnRef,
    /// `focus()`, for the next turn: it asks from inside a script call, and the
    /// view may not have been drawn yet.
    #[rust]
    key_wanted: bool,
    /// A left press closed the menu: the press stays spent until its release.
    #[rust]
    closing_press: bool,
    /// A context menu: what a right click or Control-click on this view
    /// offers, in order, `"-"` for a rule between groups. A row may open a
    /// submenu beside it (`GestureMenuRow`). Without one, a right click is a
    /// long press.
    #[live]
    menu: Vec<GestureMenuRow>,
    /// Items that go straight to a page, by position in `menu`, `""` for the
    /// rest. A menu's choice is a click, so this is a link's own path out; a
    /// script has no way to open a page by itself.
    #[live]
    menu_urls: Vec<String>,
    /// Items that can't be chosen now, by title: shown greyed and passed by,
    /// as a Mac's menu shows Paste with nothing to paste.
    #[live]
    menu_off: Vec<String>,
    /// A pop-up's current choice, by title: it is ticked, and `open_menu()`
    /// lays the menu over this view with that row over it, as a Mac does.
    #[live]
    menu_current: String,
    /// The part of the view a right click's ring goes round, by name (a card's
    /// picture, so the ring never crosses its words); `""` rings the whole view.
    #[live]
    menu_ring: String,
    /// A card's name, by its label's id: a right click marks what its menu is
    /// about as Finder does, where the theme rings it. A rounded backing goes
    /// behind the part `menu_ring` names, an accent capsule behind the name, whose
    /// words turn white, and no ring. The label should hug its words (`width:
    /// Fit`, with the capsule's room in its padding): the capsule is its rect.
    #[live]
    menu_ring_name: String,
    /// Finder's marks went under the card in this draw: the name's own ink,
    /// back once the card has drawn, and no ring.
    #[rust]
    mark_state: DrawStateWrap<()>,
    #[rust]
    name_ink: Option<Vec4f>,
    #[rust]
    marked: bool,
    /// Where the view, the part `menu_ring` names and the name stood as last
    /// drawn: the marks go under the card before it draws, when this frame's
    /// rects aren't made yet.
    #[rust]
    marks_at: Option<(Rect, Rect, Rect)>,
    /// How far in from the view's left edge its own words start (a pop-up face's
    /// padding): `open_menu()` lays the current row's words there.
    #[live]
    menu_words_at: f64,
    /// `open_menu(titles, current, x, y)`: where in the view, for the next turn.
    #[rust]
    menu_wanted_at: Option<DVec2>,
    /// `open_menu()`, for the next turn: it asks from inside a script call.
    #[rust]
    menu_wanted: bool,
    #[rust]
    menu_wanted_over: bool,
    /// Where the context menu opened, from the view's top left.
    #[rust]
    menu_at: DVec2,
    /// Called with the title of the context menu's chosen item, and where the
    /// view was right-clicked: `|title|` or `|title, x, y|`. A submenu's row
    /// also gives the title of the row it hangs from: `|title, x, y, parent|`.
    #[live]
    on_menu: ScriptFnRef,
    /// The context menu's look.
    #[live]
    popup_menu: ScriptValue,

    /// The open context menu.
    #[rust]
    menu_open: Option<OpenMenu>,
    /// This press is ours: no child had already captured it.
    #[rust]
    live: bool,
    /// The press moved past the tap slop: a drag, not a tap.
    #[rust]
    panning: bool,
    /// Last drag deltas sent, so a still finger sends nothing.
    #[rust]
    pan_sent: DVec2,
    #[rust]
    last_tap: Option<(f64, DVec2)>,
    #[rust]
    pinch: PinchTracker,
    #[rust]
    touch: Option<TouchPress>,
    #[rust]
    pinch_sent: f64,
    /// A pinch happened during this press: the fingers' release is not a
    /// tap, a swipe or the end of a drag.
    #[rust]
    pinched: bool,
}

impl GestureView {
    fn call(&self, cx: &mut Cx, script_fn: &ScriptFnRef, args: &[ScriptValue]) {
        if script_fn.as_object() == ScriptObject::ZERO {
            return;
        }
        cx.widget_to_script_call(self.widget_uid(), NIL, self.view.source.clone(), script_fn.clone(), args);
    }

    fn local(&self, cx: &Cx, abs: DVec2) -> DVec2 {
        abs - self.view.area().rect(cx).pos
    }

    fn popup_menu_key(&self) -> PopupMenuKey {
        PopupMenuKey {
            heap: self.view.source.heap_key(),
            template: self.popup_menu,
        }
    }

    /// The second instance of the template, an open submenu's.
    fn sub_menu_key(&self) -> PopupMenuKey {
        PopupMenuKey {
            heap: self.view.source.heap_key() | SUB_MENU_HEAP,
            template: self.popup_menu,
        }
    }

    /// Whether row `index` opens a submenu: it has rows of its own and isn't greyed.
    fn has_sub(&self, index: usize) -> bool {
        self.menu.get(index).is_some_and(|row| !row.menu.is_empty() && !self.menu_off.contains(&row.title))
    }

    /// Whether row `index` can be chosen: not a rule, not greyed.
    fn row_live(&self, index: usize) -> bool {
        self.menu.get(index).is_some_and(|row| row.title != "-" && !self.menu_off.contains(&row.title))
    }

    /// A right click or Control-click, at `abs`: the view's context menu, or
    /// else its long press. A view inside this one that answered keeps it.
    fn only_menu(&self) -> bool {
        !self.menu.is_empty()
            && [&self.on_tap, &self.on_double_tap, &self.on_long_press, &self.on_swipe, &self.on_pan, &self.on_pinch, &self.on_key]
                .iter()
                .all(|handler| handler.as_object() == ScriptObject::ZERO)
    }

    fn secondary_press(&mut self, cx: &mut Cx, abs: DVec2, time: f64) {
        if cx.global::<MenuPressClaim>().time == time {
            return;
        }
        if self.menu.is_empty() || self.popup_menu.is_nil() {
            if self.on_long_press.as_object() != ScriptObject::ZERO {
                cx.global::<MenuPressClaim>().time = time;
                let at = self.local(cx, abs);
                self.call(cx, &self.on_long_press.clone(), &[at.x.into(), at.y.into()]);
            }
            return;
        }
        cx.global::<MenuPressClaim>().time = time;
        self.open_menu_at(cx, abs);
        if let Some(open) = self.menu_open.as_mut() {
            open.ring = true;
        }
    }

    fn open_menu_at(&mut self, cx: &mut Cx, abs: DVec2) {
        let Some(vm_id) = cx.script_ref_vm_id(&self.view.source) else {
            return;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let Ok(mut map) = global.map.try_borrow_mut() else {
            return;
        };
        let template = self.popup_menu;
        map.get_or_insert(cx, self.popup_menu_key(), |cx| {
            cx.with_script_vm_id(vm_id, |vm| PopupMenu::script_from_value(vm, template))
        })
        .clear_item_states(cx);
        drop(map);
        let origin = self.view.area().rect(cx).pos;
        self.menu_at = abs - origin;
        cx.global::<ViewMenuUp>().0 = true;
        self.menu_open = Some(OpenMenu { origin, at: abs - origin, over_view: self.menu_wanted_over, ring: false, keyboard: None, sub: None });
        cx.set_key_focus(self.view.area());
        cx.sweep_take(self.view.area());
        self.view.redraw(cx);
    }

    fn close_menu(&mut self, cx: &mut Cx) {
        if self.menu_open.take().is_some() {
            cx.global::<ViewMenuUp>().0 = false;
            cx.sweep_unlock(self.view.area());
            // Unless another view's menu took it on the press that closed this one.
            if cx.next_key_focus() == self.view.area() {
                cx.revert_key_focus();
            }
            self.view.redraw(cx);
        }
    }

    /// While the context menu is open, everything is for it. True when the
    /// event is spent.
    fn handle_menu_event(&mut self, cx: &mut Cx, event: &Event) -> bool {
        // An open submenu hears first: its rows lie past the menu's edge.
        if let Some(heard) = self.sub_menu_event(cx, event) {
            if let Some((parent, child)) = heard {
                self.close_menu(cx);
                self.choose_sub_row(cx, parent, child);
            }
            return true;
        }
        let Some(mut open) = self.menu_open else {
            return false;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let Some(menu) = map.get_mut(&self.popup_menu_key()) else {
            drop(map);
            self.close_menu(cx);
            return false;
        };
        // The keyboard went elsewhere, on a press this view never heard: one on
        // the host's own surfaces or in another window. It stays where it went.
        if matches!(event, Event::KeyFocus(focus) if focus.prev == self.view.area()) {
            drop(map);
            self.menu_open = None;
            cx.global::<ViewMenuUp>().0 = false;
            cx.sweep_unlock(self.view.area());
            self.view.redraw(cx);
            return false;
        }
        let mut chosen = None;
        let mut close = false;
        menu.handle_event_with(cx, event, self.view.area(), &mut |_, action| {
            if let PopupMenuAction::WasSelected(id) = action {
                chosen = Some(id.0.0 as usize);
            }
        });
        // A row with a submenu opens it, and is never chosen itself.
        let mut open_sub = None;
        if let Some(index) = chosen.filter(|index| self.has_sub(*index)) {
            chosen = None;
            open_sub = Some((index, false));
        }
        let mut leave_sub = false;
        match event {
            // The pointer on a row opens its submenu; on another row, the submenu goes.
            Event::MouseMove(e) if self.menu.iter().any(|row| !row.menu.is_empty()) => {
                match menu.item_under(cx, e.abs).map(|id| id.0.0 as usize) {
                    Some(index) if self.has_sub(index) => open_sub = open_sub.or(Some((index, false))),
                    Some(_) => leave_sub = open.sub.is_some(),
                    None => {}
                }
            }
            Event::MouseDown(e) if !menu.menu_contains_pos(cx, e.abs) => {
                close = true;
                // A left press only closes the menu, as on a Mac. A view can read
                // a press someone handled, so the lock stays until its release.
                if e.button.is_primary() {
                    e.handled.set(self.view.area());
                    self.closing_press = true;
                }
            }
            Event::KeyDown(key) => match key.key_code {
                KeyCode::Escape => close = true,
                KeyCode::ReturnKey => match open.keyboard {
                    Some(index) if self.has_sub(index) => open_sub = Some((index, true)),
                    keyboard => {
                        chosen = keyboard;
                        close = chosen.is_none();
                    }
                },
                KeyCode::ArrowRight => {
                    if let Some(index) = open.keyboard.filter(|index| self.has_sub(*index)) {
                        open_sub = Some((index, true));
                    }
                }
                KeyCode::ArrowDown | KeyCode::ArrowUp => {
                    open.keyboard = next_live(self.menu.len(), open.keyboard, key.key_code == KeyCode::ArrowDown, |index| self.row_live(index));
                    if let Some(at) = open.keyboard {
                        menu.highlight_item(cx, LiveId(at as u64).into());
                        menu.redraw(cx);
                    }
                    leave_sub = open.sub.is_some();
                    self.menu_open = Some(open);
                }
                _ => {}
            },
            _ => {}
        }
        drop(map);
        if leave_sub {
            open.sub = None;
            self.menu_open = Some(open);
            self.view.redraw(cx);
        }
        if let Some((index, keys)) = open_sub {
            self.open_sub(cx, index, keys);
        }
        if let Some(index) = chosen {
            self.close_menu(cx);
            if let Some(url) = self.menu_urls.get(index).filter(|url| !url.is_empty()) {
                crate::link_label::open_external(cx, self.view.source.heap_key(), url, OpenUrlInPlace::No);
                return true;
            }
            if let Some(title) = self.menu.get(index).map(|row| row.title.clone()) {
                self.call_on_menu(cx, &title, None);
            }
            return true;
        }
        if close {
            self.close_menu(cx);
            if self.closing_press {
                cx.sweep_take(self.view.area());
            }
            // A right press goes on, and opens the menu of what it landed on.
            return !matches!(event, Event::MouseDown(e) if !e.button.is_primary());
        }
        // The press that closes it, the keys it reads: nothing under it hears them.
        matches!(event, Event::MouseDown(_) | Event::MouseUp(_) | Event::KeyDown(_))
    }

    /// An open submenu hears first: its rows lie past the menu's edge. `Some`
    /// when it took the event, with the row chosen in it if one was: its
    /// parent's index and its own.
    fn sub_menu_event(&mut self, cx: &mut Cx, event: &Event) -> Option<Option<(usize, usize)>> {
        let mut open = self.menu_open?;
        let mut sub = open.sub?;
        if !self.has_sub(sub.parent) {
            // Its row changed under it.
            open.sub = None;
            self.menu_open = Some(open);
            return None;
        }
        let area = self.view.area();
        let sub_key = self.sub_menu_key();
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let sub_menu = map.get_mut(&sub_key)?;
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
        let row = &self.menu[sub.parent];
        let mut spent = false;
        match event {
            // The pointer takes over from the keys.
            Event::MouseMove(_) if inside => sub.keyboard = None,
            Event::KeyDown(key) if sub.keyboard.is_some() => match key.key_code {
                KeyCode::ArrowDown | KeyCode::ArrowUp => {
                    let down = key.key_code == KeyCode::ArrowDown;
                    if let Some(at) = next_live(row.menu.len(), sub.keyboard, down, |index| row.sub_live(index)) {
                        sub.keyboard = Some(at);
                        sub_menu.highlight_item(cx, LiveId(at as u64).into());
                        sub_menu.redraw(cx);
                    }
                    spent = true;
                }
                KeyCode::ReturnKey | KeyCode::NumpadEnter => chosen = sub.keyboard,
                KeyCode::ArrowRight => spent = true,
                // Back to the menu, on the row the submenu hung from.
                KeyCode::ArrowLeft => {
                    open.sub = None;
                    self.menu_open = Some(open);
                    self.view.redraw(cx);
                    return Some(None);
                }
                _ => {}
            },
            _ => {}
        }
        let chosen = chosen.filter(|child| row.sub_live(*child));
        drop(map);
        open.sub = Some(sub);
        self.menu_open = Some(open);
        if let Some(child) = chosen {
            return Some(Some((sub.parent, child)));
        }
        if spent {
            return Some(None);
        }
        if inside {
            if let Event::MouseDown(e) = event {
                if e.handled.get().is_empty() {
                    e.handled.set(area);
                }
            }
            return Some(None);
        }
        None
    }

    /// Row `parent`'s submenu opens beside it, with the keyboard on its first
    /// row when `keys`.
    fn open_sub(&mut self, cx: &mut Cx, parent: usize, keys: bool) {
        let Some(mut open) = self.menu_open else {
            return;
        };
        if !self.has_sub(parent) {
            return;
        }
        let row = &self.menu[parent];
        let keyboard = if keys { next_live(row.menu.len(), None, true, |index| row.sub_live(index)) } else { None };
        let same = open.sub.is_some_and(|sub| sub.parent == parent);
        if same && !keys {
            return;
        }
        if !same {
            let Some(vm_id) = cx.script_ref_vm_id(&self.view.source) else {
                return;
            };
            let global = cx.global::<PopupMenuGlobal>().clone();
            let Ok(mut map) = global.map.try_borrow_mut() else {
                return;
            };
            let template = self.popup_menu;
            map.get_or_insert(cx, self.sub_menu_key(), |cx| {
                cx.with_script_vm_id(vm_id, |vm| PopupMenu::script_from_value(vm, template))
            })
            .clear_item_states(cx);
        }
        open.sub = Some(OpenSub { parent, keyboard });
        if keys {
            open.keyboard = Some(parent);
        }
        self.menu_open = Some(open);
        self.view.redraw(cx);
    }

    /// Row `child` of row `parent`'s submenu was chosen.
    fn choose_sub_row(&self, cx: &mut Cx, parent: usize, child: usize) {
        let Some(row) = self.menu.get(parent) else {
            return;
        };
        let Some(title) = row.menu.get(child).cloned() else {
            return;
        };
        let parent = row.title.clone();
        self.call_on_menu(cx, &title, Some(&parent));
    }

    /// `on_menu` with the chosen row's title and where the view was
    /// right-clicked, and for a submenu's row the title of the row it hangs from.
    fn call_on_menu(&self, cx: &mut Cx, title: &str, parent: Option<&str>) {
        let handler = self.on_menu.clone();
        if handler.as_object() == ScriptObject::ZERO {
            return;
        }
        let Some(vm_id) = cx.script_ref_vm_id(&self.view.source) else {
            return;
        };
        let (title, parent) = cx.with_script_vm_id(vm_id, |vm| {
            let title = ScriptValue::from(vm.bx.heap.new_string_from_str(title));
            let parent = parent.map(|parent| ScriptValue::from(vm.bx.heap.new_string_from_str(parent)));
            (title, parent)
        });
        let at = self.menu_at;
        let mut args = vec![title, at.x.into(), at.y.into()];
        args.extend(parent);
        self.call(cx, &handler, &args);
    }

    /// What a right click's ring goes round: the part `menu_ring` names, once it has
    /// drawn, else the whole view.
    fn ring_rect(&self, cx: &Cx, view: Rect) -> Rect {
        if self.menu_ring.is_empty() {
            return view;
        }
        let part = self.view.child_by_path(&[LiveId::from_str(&self.menu_ring)]).area().rect(cx);
        if part.size.x > 0.0 && part.size.y > 0.0 {
            part
        } else {
            view
        }
    }

    /// Finder's marks for a right click's card, before the card draws so its
    /// picture and words lie over them; the name's words turn white until it has.
    fn draw_marks(&mut self, cx: &mut Cx2d) -> bool {
        if self.menu_ring_name.is_empty() || !self.menu_open.is_some_and(|open| open.ring) {
            return false;
        }
        let Some((view, picture, at)) = self.marks_at else {
            return false;
        };
        if view.size.y > MENU_RING_TALLEST {
            return false;
        }
        let name = self.view.child_by_path(&[LiveId::from_str(&self.menu_ring_name)]);
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let Some(menu) = map.get_mut(&self.popup_menu_key()) else {
            return false;
        };
        let Some(ink) = menu.draw_context_marks(cx, picture, at) else {
            return false;
        };
        drop(map);
        if let Some(mut label) = name.borrow_mut::<Label>() {
            self.name_ink = Some(label.draw_text.color);
            label.draw_text.color = ink;
        }
        true
    }

    /// Keep where the card's parts stand now it has drawn, for the next frame's
    /// marks; when they moved under an open menu, that frame comes at once.
    fn keep_marks_at(&mut self, cx: &mut Cx2d) {
        if self.menu_ring_name.is_empty() {
            return;
        }
        let view = self.view.area().rect(cx);
        let name = self.view.child_by_path(&[LiveId::from_str(&self.menu_ring_name)]).area().rect(cx);
        let now = (view.size.y > 0.0 && name.size.x > 0.0 && name.size.y > 0.0).then(|| (view, self.ring_rect(cx, view), name));
        if now != self.marks_at {
            self.marks_at = now;
            if self.menu_open.is_some_and(|open| open.ring) {
                self.view.redraw(cx);
            }
        }
    }

    fn name_ink_back(&mut self) {
        let Some(ink) = self.name_ink.take() else {
            return;
        };
        if let Some(mut label) = self.view.child_by_path(&[LiveId::from_str(&self.menu_ring_name)]).borrow_mut::<Label>() {
            label.draw_text.color = ink;
        }
    }

    fn draw_menu(&mut self, cx: &mut Cx2d) {
        let Some(open) = self.menu_open else {
            return;
        };
        let global = cx.global::<PopupMenuGlobal>().clone();
        let mut map = global.map.borrow_mut();
        let Some(menu) = map.get_mut(&self.popup_menu_key()) else {
            return;
        };
        // One menu instance serves everything with the same template, so claim
        // its items for this view while they draw.
        menu.tree_parent = self.widget_uid();
        // As wide as its longest title, at the menu's 13 points, with room for a
        // submenu's chevron.
        let longest = self.menu.iter().map(|row| row.title.chars().count()).max().unwrap_or(0);
        let chevrons = if self.menu.iter().any(|row| !row.menu.is_empty()) { 16.0 } else { 0.0 };
        menu.min_width = longest as f64 * 7.0 + 44.0 + chevrons;
        let current = self.menu.iter().position(|row| row.title == self.menu_current);
        menu.ticked_item = current.map(|index| LiveId(index as u64).into());
        menu.ticked_also.clear();
        menu.subs = self.menu.iter().enumerate().filter(|(_, row)| !row.menu.is_empty()).map(|(index, _)| LiveId(index as u64).into()).collect();
        // The row an open submenu hangs from stays lit, as a Mac's does.
        if let Some(sub) = open.sub {
            menu.highlight_item(cx, LiveId(sub.parent as u64).into());
        }
        let view = self.view.area().rect(cx);
        if open.ring && view.size.y <= MENU_RING_TALLEST && !self.marked {
            menu.draw_context_ring(cx, self.ring_rect(cx, view));
        }
        // How far a row's words start in from the menu's edge (a Mac's rows keep a
        // column for the ✓): over the view, the menu hangs left by it.
        let words = menu.words_inset(cx);
        if current.is_some() {
            menu.min_width = menu.min_width.max(view.size.x + words - self.menu_words_at);
        }
        menu.begin(cx);
        let mut current_y = None;
        for (index, row) in self.menu.iter().enumerate() {
            let title = &row.title;
            if title == "-" {
                menu.draw_separator(cx);
            } else {
                if Some(index) == current {
                    current_y = Some(cx.turtle().pos().y);
                }
                if self.menu_off.contains(title) {
                    menu.draw_item_off(cx, LiveId(index as u64).into(), title);
                } else {
                    menu.draw_item(cx, LiveId(index as u64).into(), title);
                }
            }
        }
        let at = match current_y {
            // The current row over the view, its words over the view's words.
            Some(y) if open.over_view => dvec2(self.menu_words_at - words, (view.size.y - POPUP_ROW_HEIGHT) / 2.0 - y),
            _ => open.at,
        };
        // Asked for by its view, a menu stays by it; at the pointer it may open to the left.
        if open.over_view {
            menu.end_slid_inside_window(cx, self.view.area(), open.origin, at);
        } else {
            menu.end_inside_window(cx, self.view.area(), open.origin, at);
        }
        // The submenu, its first row level with the row it hangs from, at the
        // menu's right edge, or at its left where the window has no room. The
        // menu moves to its place once the frame is laid out: here its rects are
        // still from its own top left, so the submenu goes by where it was put.
        let Some(sub) = open.sub else {
            return;
        };
        let Some(row) = self.menu.get(sub.parent).filter(|row| !row.menu.is_empty()) else {
            return;
        };
        let (Some(item), frame) = (menu.item_rect(cx, LiveId(sub.parent as u64).into()), menu.menu_rect(cx)) else {
            return;
        };
        let menu_at = menu.placed_at();
        let Some(sub_menu) = map.get_mut(&self.sub_menu_key()) else {
            return;
        };
        sub_menu.tree_parent = self.widget_uid();
        let width = sub_menu.width_for_rows(cx, row.menu.iter().filter(|title| *title != "-").map(|title| title.as_str()));
        sub_menu.min_width = width.ceil().max(120.0);
        sub_menu.ticked_item = None;
        sub_menu.ticked_also.clear();
        sub_menu.subs.clear();
        if let Some(at) = sub.keyboard {
            sub_menu.highlight_item(cx, LiveId(at as u64).into());
        }
        sub_menu.begin(cx);
        for (index, title) in row.menu.iter().enumerate() {
            if title == "-" {
                sub_menu.draw_separator(cx);
            } else if row.off.contains(title) {
                sub_menu.draw_item_off(cx, LiveId(index as u64).into(), title);
            } else {
                sub_menu.draw_item(cx, LiveId(index as u64).into(), title);
            }
        }
        let at = menu_at + dvec2(frame.size.x - 3.0, item.pos.y - frame.pos.y - sub_menu.top_padding());
        sub_menu.end_beside(cx, self.view.area(), open.origin, at, open.origin.x + menu_at.x + 3.0);
    }

    fn handle_touches(&mut self, cx: &mut Cx, event: &TouchUpdateEvent) {
        let area = self.view.area();
        let bounds = area.clipped_rect(cx);
        for t in &event.touches {
            match t.state {
                TouchState::Start => {
                    if self.touch.is_some() || !bounds.contains(t.abs) {
                        continue;
                    }
                    let claimed = t.handled.get();
                    if !claimed.is_empty() && claimed != area && is_inside(cx, claimed, area) {
                        continue;
                    }
                    if !self.pinch.holding() || self.pinch.contacts.len() <= 1 {
                        self.pinched = false;
                    }
                    self.touch = Some(TouchPress { uid: t.uid, start: t.abs, time: t.time, panning: false, spent: false, last_sent: DVec2::default() });
                }
                TouchState::Move | TouchState::Stable => {
                    let Some(mut press) = self.touch.filter(|p| p.uid == t.uid) else { continue };
                    if self.pinch.pinching() || self.pinched {
                        continue;
                    }
                    let delta = t.abs - press.start;
                    if !press.panning && delta.length() > TAP_SLOP {
                        press.panning = true;
                        self.call(cx, &self.on_pan.clone(), &[0.0.into(), 0.0.into(), 0.0.into()]);
                    }
                    if press.panning && (delta - press.last_sent).length() >= 1.0 {
                        press.last_sent = delta;
                        self.call(cx, &self.on_pan.clone(), &[delta.x.into(), delta.y.into(), 1.0.into()]);
                    }
                    self.touch = Some(press);
                }
                TouchState::Stop => {
                    let Some(press) = self.touch.filter(|p| p.uid == t.uid) else { continue };
                    self.touch = None;
                    if self.pinched {
                        continue;
                    }
                    let delta = t.abs - press.start;
                    if press.panning {
                        self.call(cx, &self.on_pan.clone(), &[delta.x.into(), delta.y.into(), 2.0.into()]);
                        if let Some((dx, dy)) = swipe(delta.x, delta.y, t.time - press.time) {
                            self.call(cx, &self.on_swipe.clone(), &[dx.into(), dy.into()]);
                        }
                    } else if !press.spent && delta.length() <= TAP_SLOP && bounds.contains(t.abs) {
                        self.tap(cx, t.abs, t.time, KeyModifiers::default());
                    }
                }
                // The OS took the touch away (a system gesture, an incoming call): a
                // pan that started ends where it was, and nothing is a tap or a swipe.
                TouchState::Cancel => {
                    let Some(press) = self.touch.filter(|p| p.uid == t.uid) else { continue };
                    self.touch = None;
                    if press.panning && !self.pinched {
                        let delta = press.last_sent;
                        self.call(cx, &self.on_pan.clone(), &[delta.x.into(), delta.y.into(), 2.0.into()]);
                    }
                }
            }
        }
    }

    fn tap(&mut self, cx: &mut Cx, abs: DVec2, time: f64, modifiers: KeyModifiers) {
        let at = self.local(cx, abs);
        self.call(cx, &self.on_tap.clone(), &[at.x.into(), at.y.into(), modifiers.is_primary().into(), modifiers.shift.into()]);
        let double = self
            .last_tap
            .is_some_and(|(t, pos)| time - t <= DOUBLE_TAP_SECONDS && pos.distance(&abs) <= DOUBLE_TAP_DISTANCE);
        if double {
            self.last_tap = None;
            self.call(cx, &self.on_double_tap.clone(), &[at.x.into(), at.y.into()]);
        } else {
            self.last_tap = Some((time, abs));
        }
    }
}

/// Whether `inner` is a widget drawn inside `outer` (not `outer`'s own
/// rect, and not one around it).
fn is_inside(cx: &Cx, inner: Area, outer: Area) -> bool {
    let (rect, own) = (inner.rect(cx), outer.rect(cx));
    rect.is_inside_of(own) && rect.size != own.size
}

impl Widget for GestureView {
    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        if self.mark_state.begin(cx, ()) {
            self.marked = self.draw_marks(cx);
        }
        let step = self.view.draw_walk(cx, scope, walk);
        if !step.is_step() {
            self.mark_state.end();
            self.name_ink_back();
            self.keep_marks_at(cx);
            self.draw_menu(cx);
        }
        step
    }

    /// `open_menu()`: the menu below the view, a toolbar button's pull-down.
    fn script_call(&mut self, vm: &mut ScriptVm, method: LiveId, args: ScriptValue) -> ScriptAsyncResult {
        if method == live_id!(open_menu) {
            // `open_menu()`, or with rows known only now: `open_menu(titles, current)`.
            // `open_menu(titles, current, x, y)` opens at that point of the view, as a
            // right click does, and a fifth argument is the rows' `menu_urls`.
            self.menu_wanted_at = None;
            if let Some(args) = args.as_object() {
                if let Some(titles) = vm.bx.heap.vec_value_if_exist(args, 0) {
                    self.menu = Vec::<GestureMenuRow>::script_from_value(vm, titles);
                }
                if let Some(current) = vm.bx.heap.vec_value_if_exist(args, 1) {
                    if let Some(current) = vm.bx.heap.cast_to_owned_string(current, "a menu's current row") {
                        self.menu_current = current;
                    }
                }
                let x = vm.bx.heap.vec_value_if_exist(args, 2).and_then(|v| v.as_number());
                let y = vm.bx.heap.vec_value_if_exist(args, 3).and_then(|v| v.as_number());
                if let (Some(x), Some(y)) = (x, y) {
                    self.menu_wanted_at = Some(dvec2(x, y));
                }
                if let Some(urls) = vm.bx.heap.vec_value_if_exist(args, 4) {
                    self.menu_urls = Vec::<String>::script_from_value(vm, urls);
                }
            }
            self.menu_wanted = !self.menu.is_empty();
            vm.with_cx_mut(|cx| cx.new_next_frame());
            return ScriptAsyncResult::Return(NIL);
        }
        if method == live_id!(focus) {
            self.key_wanted = true;
            vm.with_cx_mut(|cx| cx.new_next_frame());
            return ScriptAsyncResult::Return(NIL);
        }
        self.view.script_call(vm, method, args)
    }

    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        if self.key_wanted && !self.view.area().is_empty() {
            self.key_wanted = false;
            cx.keep_key_focus(self.view.area());
        }
        if self.closing_press && matches!(event, Event::MouseDown(_) | Event::MouseUp(_)) {
            self.closing_press = false;
            cx.sweep_unlock(self.view.area());
            if matches!(event, Event::MouseUp(_)) {
                return;
            }
        }
        if self.menu_wanted && !self.popup_menu.is_nil() {
            self.menu_wanted = false;
            let rect = self.view.area().rect(cx);
            if let Some(at) = self.menu_wanted_at.take() {
                self.open_menu_at(cx, rect.pos + at);
            } else {
                self.menu_wanted_over = true;
                self.open_menu_at(cx, rect.pos + dvec2(0.0, rect.size.y + 4.0));
                self.menu_wanted_over = false;
            }
        }
        if self.handle_menu_event(cx, event) {
            return;
        }
        self.view.handle_event(cx, event, scope);
        if !self.view.visible {
            return;
        }
        // Only a menu: a left press stays with whatever is around this view.
        if self.only_menu() {
            if let Event::MouseDown(e) = event {
                if !e.button.is_primary() && self.view.area().clipped_rect(cx).contains(e.abs) {
                    self.secondary_press(cx, e.abs, e.time);
                }
            }
            return;
        }

        if let Event::TouchUpdate(touches) = event {
            let bounds = self.view.area().clipped_rect(cx);
            match self.pinch.update(touches, bounds) {
                PinchStep::Began(center) => {
                    self.pinched = true;
                    self.pinch_sent = 1.0;
                    if self.panning {
                        // The drag a first finger started gives way to the pinch.
                        let at = self.pan_sent;
                        self.call(cx, &self.on_pan.clone(), &[at.x.into(), at.y.into(), 2.0.into()]);
                        self.panning = false;
                    }
                    let at = self.local(cx, center);
                    self.call(cx, &self.on_pinch.clone(), &[1.0.into(), at.x.into(), at.y.into(), 0.0.into()]);
                }
                PinchStep::Moved(scale, center) => {
                    if (scale / self.pinch_sent - 1.0).abs() >= PINCH_STEP {
                        self.pinch_sent = scale;
                        let at = self.local(cx, center);
                        self.call(cx, &self.on_pinch.clone(), &[scale.into(), at.x.into(), at.y.into(), 1.0.into()]);
                    }
                }
                PinchStep::Ended => {
                    let scale = self.pinch_sent;
                    self.call(cx, &self.on_pinch.clone(), &[scale.into(), 0.0.into(), 0.0.into(), 2.0.into()]);
                }
                PinchStep::Nothing => {}
            }
        }

        // Touch is read from the raw stream and never claimed. Claiming it,
        // even with a capture overload, marks the touch handled, and the
        // scroll view around this one then never starts its drag: a list of
        // GestureView rows would not scroll. A child that claimed the touch
        // (a Button inside) still keeps it.
        match event {
            Event::TouchUpdate(touches) => {
                self.handle_touches(cx, touches);
                return;
            }
            Event::LongPress(press) => {
                let fire = match self.touch.as_mut() {
                    Some(p) if p.uid == press.uid && !p.panning && !p.spent && !self.pinched => {
                        p.spent = true;
                        true
                    }
                    _ => false,
                };
                if fire {
                    let at = self.local(cx, press.abs);
                    self.call(cx, &self.on_long_press.clone(), &[at.x.into(), at.y.into()]);
                }
                return;
            }
            _ => {}
        }

        match event.hits_with_capture_overload(cx, self.view.area(), true) {
            // Whatever is under the pointer, a right click is for the view's menu.
            Hit::FingerDown(e) if !e.is_primary_hit() => {
                self.live = false;
                self.secondary_press(cx, e.abs, e.time);
            }
            Hit::FingerDown(e) => {
                // A child that already owns this press (a Button) keeps it. A
                // scroll view around us captures every press too; that one is
                // not a child, and the tap is still ours.
                self.live = !child_owns_press(cx, e.digit_id, self.view.area());
                if self.live && self.on_key.as_object() != ScriptObject::ZERO {
                    cx.keep_key_focus(self.view.area());
                }
                self.panning = false;
                self.pan_sent = DVec2::default();
                if !self.pinch.holding() {
                    self.pinched = false;
                }
            }
            Hit::FingerMove(e) if self.live && !self.pinch.pinching() && !self.pinched => {
                let delta = e.abs - e.abs_start;
                if !self.panning && delta.length() > TAP_SLOP {
                    self.panning = true;
                    self.call(cx, &self.on_pan.clone(), &[0.0.into(), 0.0.into(), 0.0.into()]);
                }
                if self.panning && (delta - self.pan_sent).length() >= 1.0 {
                    self.pan_sent = delta;
                    self.call(cx, &self.on_pan.clone(), &[delta.x.into(), delta.y.into(), 1.0.into()]);
                }
            }
            Hit::FingerLongPress(e) if self.live && !self.panning && !self.pinched => {
                let at = self.local(cx, e.abs);
                // The press is spent on the long press: its release is no tap.
                self.live = false;
                self.call(cx, &self.on_long_press.clone(), &[at.x.into(), at.y.into()]);
            }
            Hit::FingerUp(e) if self.live => {
                self.live = false;
                if self.pinched {
                    return;
                }
                let delta = e.abs - e.abs_start;
                if self.panning {
                    self.panning = false;
                    self.call(cx, &self.on_pan.clone(), &[delta.x.into(), delta.y.into(), 2.0.into()]);
                    if let Some((dx, dy)) = swipe(delta.x, delta.y, e.time - e.capture_time) {
                        self.call(cx, &self.on_swipe.clone(), &[dx.into(), dy.into()]);
                    }
                    return;
                }
                if e.is_over && delta.length() <= TAP_SLOP && !e.has_long_press_occurred {
                    self.tap(cx, e.abs, e.time, e.modifiers);
                }
            }
            Hit::KeyDown(e) if self.on_key.as_object() != ScriptObject::ZERO => {
                if let Some(vm_id) = cx.script_ref_vm_id(&self.view.source) {
                    let key = cx.with_script_vm_id(vm_id, |vm| {
                        ScriptValue::from(vm.bx.heap.new_string_from_str(&format!("{:?}", e.key_code)))
                    });
                    self.call(cx, &self.on_key.clone(), &[key, e.modifiers.is_primary().into(), e.modifiers.shift.into()]);
                }
            }
            _ => {}
        }
    }
}

/// Whether a widget inside `area` (not `area` itself, not one around it)
/// captured this press.
fn child_owns_press(cx: &Cx, digit_id: DigitId, area: Area) -> bool {
    cx.fingers
        .digit_capture_areas(digit_id)
        .into_iter()
        .any(|captured| captured != area && is_inside(cx, captured, area))
}

/// Of the sheet's own height: the peek, half and full resting heights.
const PEEK_HEIGHT: f64 = 132.0;
const HALF_FRACTION: f64 = 0.45;
/// What full height leaves above the sheet, so a search bar stays reachable.
const FULL_TOP_GAP: f64 = 96.0;
/// Pixels a second: faster than this at release is a flick to the next rest.
const FLICK_VELOCITY: f64 = 600.0;

/// The three resting heights in a viewport this tall, rising. In a short
/// viewport they close up rather than cross.
fn sheet_heights(viewport_h: f64) -> [f64; 3] {
    let half = viewport_h * HALF_FRACTION;
    [PEEK_HEIGHT.min(half), half, (viewport_h - FULL_TOP_GAP).max(half)]
}

/// Where a released drag comes to rest: the nearest height, or for a flick
/// the next one the way the finger was going (velocity is downwards, px/s).
fn sheet_rest(at: f64, velocity: f64, viewport_h: f64) -> usize {
    let heights = sheet_heights(viewport_h);
    if velocity <= -FLICK_VELOCITY {
        heights.iter().position(|h| *h > at + 0.5).unwrap_or(2)
    } else if velocity >= FLICK_VELOCITY {
        heights.iter().rposition(|h| *h < at - 0.5).unwrap_or(0)
    } else {
        let distance = |i: &usize| (heights[*i] - at).abs();
        (0..3).min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap_or(0)
    }
}

/// A bottom sheet: fills its parent, draws its children in a panel along the
/// bottom edge at the current detent's height, follows a drag that starts on
/// the panel, and eases to a detent on release. The app hears only where it
/// came to rest (`on_detent`), and can move it with `detent: 0|1|2`.
#[derive(Script, ScriptHook, Widget)]
pub struct SheetView {
    #[deref]
    view: View,
    /// The detent to rest at: 0 peek, 1 half, 2 full. Script may set it.
    #[live(0.0)]
    detent: f64,
    #[live]
    on_detent: ScriptFnRef,

    #[rust]
    height: f64,
    /// While a finger is on the panel: the height it started at, and the
    /// last (time, height) for the release velocity.
    #[rust]
    drag: Option<(f64, f64, f64)>,
    #[rust]
    prev: Option<(f64, f64)>,
    #[rust]
    viewport_h: f64,
    #[rust]
    next_frame: NextFrame,
}

impl SheetView {
    fn target(&self) -> f64 {
        sheet_heights(self.viewport_h)[self.detent.clamp(0.0, 2.0) as usize]
    }
}

impl Widget for SheetView {
    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        let outer = cx.peek_walk_turtle(walk);
        if outer.size.y > 0.0 {
            self.viewport_h = outer.size.y;
        }
        if self.height <= 0.0 {
            self.height = self.target();
        }
        let mut inner = walk;
        inner.height = Size::Fixed(self.height.max(0.0));
        inner.abs_pos = Some(dvec2(outer.pos.x, outer.pos.y + outer.size.y - self.height));
        cx.walk_turtle(walk);
        self.view.draw_walk(cx, scope, inner)
    }

    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        self.view.handle_event(cx, event, scope);
        if let Some(ne) = self.next_frame.is_event(event) {
            let target = self.target();
            if self.drag.is_none() {
                // Ease a fixed share of the way each frame: settles in ~200 ms.
                let step = (target - self.height) * 0.25;
                if step.abs() < 0.5 {
                    self.height = target;
                } else {
                    self.height += step;
                    self.next_frame = cx.new_next_frame();
                }
                let _ = ne;
                self.view.redraw(cx);
            }
        }
        match event.hits_with_capture_overload(cx, self.view.area(), true) {
            Hit::FingerDown(e) => {
                if !child_owns_press(cx, e.digit_id, self.view.area()) {
                    self.drag = Some((self.height, e.time, self.height));
                    self.prev = None;
                }
            }
            Hit::FingerMove(e) => {
                if let Some((from, _, _)) = self.drag {
                    let [lowest, _, highest] = sheet_heights(self.viewport_h);
                    let now = (from - (e.abs.y - e.abs_start.y)).clamp(lowest, highest);
                    self.prev = self.drag.map(|(_, t, h)| (t, h));
                    self.drag = Some((from, e.time, now));
                    self.height = now;
                    self.view.redraw(cx);
                }
            }
            Hit::FingerUp(e) => {
                if let Some((_, time, at)) = self.drag.take() {
                    // Downwards velocity: the sheet shrinks as the finger descends.
                    let velocity = match self.prev {
                        Some((t0, h0)) if time > t0 => -(at - h0) / (time - t0),
                        _ => 0.0,
                    };
                    let _ = e;
                    let rest = sheet_rest(at, velocity, self.viewport_h) as f64;
                    let moved = rest != self.detent.clamp(0.0, 2.0).floor();
                    self.detent = rest;
                    self.next_frame = cx.new_next_frame();
                    if moved && self.on_detent.as_object() != ScriptObject::ZERO {
                        cx.widget_to_script_call(
                            self.widget_uid(),
                            NIL,
                            self.view.source.clone(),
                            self.on_detent.clone(),
                            &[rest.into()],
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::makepad_draw::makepad_platform::event::TouchPoint;
    use crate::makepad_script::script;
    use std::cell::Cell;

    fn touches(points: &[(u64, TouchState, f64, f64)]) -> TouchUpdateEvent {
        TouchUpdateEvent {
            time: 1.0,
            window_id: WindowId(0, 0),
            modifiers: KeyModifiers::default(),
            touches: points
                .iter()
                .map(|&(uid, state, x, y)| TouchPoint {
                    uid,
                    state,
                    abs: dvec2(x, y),
                    time: 1.0,
                    rotation_angle: 0.0,
                    force: 1.0,
                    radius: dvec2(1.0, 1.0),
                    handled: Cell::new(Area::Empty),
                    sweep_lock: Cell::new(Area::Empty),
                })
                .collect(),
        }
    }

    #[test]
    fn a_swipe_is_fast_and_along_one_axis() {
        assert_eq!(swipe(-120.0, 10.0, 0.2), Some((-120.0, 0.0)));
        assert_eq!(swipe(5.0, 90.0, 0.2), Some((0.0, 90.0)));
        assert_eq!(swipe(-120.0, 100.0, 0.2), None, "a diagonal is no swipe");
        assert_eq!(swipe(-120.0, 0.0, 1.0), None, "a slow drag is no swipe");
        assert_eq!(swipe(-30.0, 0.0, 0.1), None, "nor is a short one");
    }

    #[test]
    fn two_fingers_inside_the_view_pinch_relative_to_their_start() {
        let bounds = Rect { pos: dvec2(0.0, 0.0), size: dvec2(400.0, 400.0) };
        let mut pinch = PinchTracker::default();
        assert_eq!(pinch.update(&touches(&[(1, TouchState::Start, 100.0, 200.0)]), bounds), PinchStep::Nothing);
        assert_eq!(
            pinch.update(&touches(&[(2, TouchState::Start, 300.0, 200.0)]), bounds),
            PinchStep::Began(dvec2(200.0, 200.0))
        );
        assert_eq!(
            pinch.update(&touches(&[(2, TouchState::Move, 500.0, 200.0)]), bounds),
            PinchStep::Moved(2.0, dvec2(300.0, 200.0))
        );
        assert_eq!(pinch.update(&touches(&[(1, TouchState::Stop, 100.0, 200.0)]), bounds), PinchStep::Ended);
        assert!(pinch.holding(), "a finger is still down: its release is not a tap");
        pinch.update(&touches(&[(2, TouchState::Stop, 500.0, 200.0)]), bounds);
        assert!(!pinch.holding());
    }

    #[test]
    fn a_finger_that_starts_outside_the_view_is_not_part_of_its_pinch() {
        let bounds = Rect { pos: dvec2(0.0, 0.0), size: dvec2(100.0, 100.0) };
        let mut pinch = PinchTracker::default();
        pinch.update(&touches(&[(1, TouchState::Start, 50.0, 50.0)]), bounds);
        assert_eq!(pinch.update(&touches(&[(2, TouchState::Start, 500.0, 50.0)]), bounds), PinchStep::Nothing);
    }

    #[test]
    fn the_keys_pass_rules_and_greyed_rows_round_the_ends() {
        let live = |index: usize| index != 1 && index != 3;
        assert_eq!(next_live(4, None, true, live), Some(0));
        assert_eq!(next_live(4, Some(0), true, live), Some(2));
        assert_eq!(next_live(4, Some(2), true, live), Some(0), "round the end");
        assert_eq!(next_live(4, None, false, live), Some(2));
        assert_eq!(next_live(4, Some(0), false, live), Some(2));
        assert_eq!(next_live(3, None, true, |_| false), None);
        assert_eq!(next_live(0, None, true, |_| true), None);
    }

    /// The DSL only fails at eval time: build the view from `mod.widgets.GestureView`
    /// with a menu whose row opens a submenu, as Photos' Add to does. A `{…}` row
    /// right after another takes a comma: Splash reads `"-" {…}` as one value, the
    /// string instantiated with the map.
    #[test]
    fn a_menu_row_may_open_a_submenu() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        cx.with_vm(crate::script_mod);
        let view = cx.with_vm(|vm| {
            let value = vm.eval(script! {
                use mod.prelude.widgets.*
                GestureView{menu: ["Open" "-", {title: "Add to" menu: ["Family" "-" "Trips"] off: ["Trips"]} "Delete"]}
            });
            GestureView::script_from_value(vm, value)
        });
        let titles: Vec<&str> = view.menu.iter().map(|row| row.title.as_str()).collect();
        assert_eq!(titles, ["Open", "-", "Add to", "Delete"]);
        assert_eq!(view.menu[2].menu, ["Family", "-", "Trips"]);
        assert_eq!(view.menu[2].off, ["Trips"]);
        assert!(view.has_sub(2) && !view.has_sub(0) && !view.has_sub(3));
        assert!(view.row_live(0) && !view.row_live(1));
        assert!(view.menu[2].sub_live(0) && !view.menu[2].sub_live(1) && !view.menu[2].sub_live(2));
    }

    /// A menu is applied again on every render: a row keeps nothing of what it was.
    #[test]
    fn a_row_applied_again_keeps_nothing_of_what_it_was() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        cx.with_vm(crate::script_mod);
        cx.with_vm(|vm| {
            let first = vm.eval(script! { [{title: "Add to" menu: ["Family" "Trips"] off: ["Trips"]} "Delete"] });
            let mut rows = Vec::<GestureMenuRow>::script_from_value(vm, first);
            assert_eq!(rows[0].off, ["Trips"]);
            assert_eq!(rows[1].title, "Delete");
            let second = vm.eval(script! { ["Open", {title: "Add to" menu: ["Family"]}] });
            rows.script_apply(vm, &Apply::New, &mut Scope::empty(), second);
            let add = GestureMenuRow { title: "Add to".into(), menu: vec!["Family".into()], off: Vec::new() };
            assert_eq!(rows, [GestureMenuRow { title: "Open".into(), ..Default::default() }, add]);
        });
    }

    #[test]
    fn the_sheet_rests_at_the_nearest_detent_or_flicks_to_the_next() {
        assert_eq!(sheet_heights(800.0), [132.0, 360.0, 704.0]);
        assert_eq!(sheet_rest(200.0, 0.0, 800.0), 0);
        assert_eq!(sheet_rest(300.0, 0.0, 800.0), 1);
        assert_eq!(sheet_rest(200.0, -900.0, 800.0), 1, "an upward flick goes to the next detent up");
        assert_eq!(sheet_rest(650.0, 900.0, 800.0), 1, "a downward flick to the next one down");
        let [peek, half, full] = sheet_heights(200.0);
        assert!(peek <= half && half <= full && full <= 200.0);
    }
}
