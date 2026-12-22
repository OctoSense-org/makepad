//! A web page inside a script app: the platform's own web view, placed where this
//! widget draws, driven from script.
//!
//! ```text
//! reader := WebReader{width: Fill height: Fill on_error: || show(ui.reader.error())}
//! ui.reader.open("https://example.org/story")   // true when it opened
//! ui.reader.close()                             // ends the page
//! ui.reader.is_open()
//! ui.reader.error()                             // why the last page failed
//! ```
//!
//! The page gets no bridge into the app: it is a page, not part of the program.
//! It is a native layer ([`NativeContent::Web`]), so the window's frame places it
//! where this widget drew and hides it when the widget did not draw (its tile went
//! off screen). Dropping the reader (its isolate going away) drops the layer, and
//! the page with it.
//!
//! A host sheet (never a contained app) can also run a sign-in page in it
//! ([`WebReader::open_auth`], [`NativeContent::WebAuth`]): a private data store,
//! held to the sign-in origin, ended by the backend's exact callback. The host binds
//! the sign-in to the sheet's isolate first ([`register_auth_lifetime`],
//! `bind_auth_lifetime`), so the sign-in is cancelled when the sheet goes away.
//! Only Apple platforms other than tvOS have that page; elsewhere `open_auth`
//! answers false.
use crate::{
    makepad_derive_widget::*,
    makepad_draw::*,
    makepad_script::ScriptFnRef,
    view::View,
    widget::*,
    widget_async::{bind_splash_cancellation, CxSplashVmExt, CxWidgetToScriptCallExt, ScriptAsyncResult, MAIN_SPLASH_VM_ID},
};
use std::{
    collections::HashMap,
    sync::{atomic::{AtomicBool, Ordering}, Arc, Weak},
};

/// Whether this platform has the sign-in page ([`NativeContent::WebAuth`]).
const HAS_AUTH_PAGE: bool = cfg!(any(target_os = "macos", target_os = "ios"));

script_mod! {
    use mod.prelude.widgets_internal.*
    use mod.widgets.*

    mod.widgets.WebReaderBase = #(WebReader::register_widget(vm))
    mod.widgets.WebReader = set_type_default() do mod.widgets.WebReaderBase{
        width: Fill
        height: Fill
    }
}

thread_local! {
    // One-use host tickets, not app-visible handles. Only weak references are
    // kept, so registering never keeps a dead sign-in alive.
    static AUTH_LIFETIMES: std::cell::RefCell<HashMap<String, Weak<AtomicBool>>> = Default::default();
}

/// Register an unguessable host ticket before creating its sign-in sheet; the sheet's
/// reader consumes it with `bind_auth_lifetime`. Returns false, and sets `flag`, when
/// the bounded registry cannot admit it. Call it on the UI thread that owns the
/// sheet; no script can register one.
pub fn register_auth_lifetime(ticket: &str, flag: &Arc<AtomicBool>) -> bool {
    if ticket.is_empty() || ticket.len() > 128 || flag.load(Ordering::SeqCst) {
        flag.store(true, Ordering::SeqCst);
        return false;
    }
    let registered = AUTH_LIFETIMES.with(|tickets| {
        let mut tickets = tickets.borrow_mut();
        tickets.retain(|_, weak| weak.upgrade().is_some_and(|flag| !flag.load(Ordering::SeqCst)));
        if tickets.len() >= 128 || tickets.contains_key(ticket) {
            return false;
        }
        tickets.insert(ticket.to_owned(), Arc::downgrade(flag));
        true
    });
    if !registered {
        flag.store(true, Ordering::SeqCst);
    }
    registered
}

#[derive(Script, ScriptHook, Widget)]
pub struct WebReader {
    #[deref]
    view: View,
    /// Called when a page is refused or fails to load; `error()` says why.
    #[live]
    on_error: ScriptFnRef,
    /// Called when a sign-in page's status changes (`auth_status()`). Host sheets only.
    #[live]
    on_auth: ScriptFnRef,

    #[rust]
    layer: Option<NativeLayer>,
    #[rust]
    url: Option<String>,
    #[rust]
    open: bool,
    #[rust]
    failed: bool,
    #[rust]
    last_error: String,
    #[rust]
    auth_mode: bool,
    #[rust]
    auth_state: String,
    #[rust]
    auth_callback: String,
    #[rust]
    auth_redirect: String,
    #[rust]
    auth_lifetime: Option<Weak<AtomicBool>>,
    #[rust]
    auth_lifetime_ticket: String,
}

impl WebReader {
    fn heap_key(&self) -> usize {
        self.view.source.heap_key()
    }

    fn call(&self, cx: &mut Cx, f: &ScriptFnRef) {
        if f.as_object() != ScriptObject::ZERO {
            cx.widget_to_script_call(self.widget_uid(), NIL, self.view.source.clone(), f.clone(), &[]);
        }
    }

    fn report(&mut self, cx: &mut Cx, why: String) {
        log!("web reader: {why}");
        self.last_error = why;
        self.call(cx, &self.on_error.clone());
    }

    fn auth_changed(&mut self, cx: &mut Cx, state: &str) {
        self.auth_state = state.to_owned();
        self.call(cx, &self.on_auth.clone());
    }

    fn layer_id(&self) -> Option<NativeLayerId> {
        self.layer.as_ref().map(NativeLayer::id)
    }

    /// Open `url`, when this app may. Returns whether it opened. A reader that already
    /// shows a page navigates it; otherwise a new page starts.
    pub fn open(&mut self, cx: &mut Cx, url: &str) -> bool {
        if self.auth_mode {
            self.close(cx);
            self.auth_mode = false;
        }
        if !crate::splash_policy::page_allowed(self.heap_key(), url) {
            self.report(cx, format!("refused {url}: not on this app's host list, and no `web` grant"));
            return false;
        }
        match &self.layer {
            Some(layer) if self.open && !self.failed && layer.mode(cx) == NativeLayerMode::Composited => {
                cx.native_layer(layer.id()).navigate(url, false);
            }
            _ => {
                self.drop_layer(cx);
                self.layer = Some(cx.native_layer_new(NativeContent::Web { url: url.to_owned() }));
            }
        }
        self.url = Some(url.to_owned());
        self.open = true;
        self.failed = false;
        self.view.redraw(cx);
        true
    }

    /// Close the page: its web view is destroyed, not hidden, so nothing it was doing
    /// (a playing video, a timer, a socket) outlives the reader. The next `open`
    /// starts a fresh page.
    pub fn close(&mut self, cx: &mut Cx) {
        self.open = false;
        self.drop_layer(cx);
        self.view.redraw(cx);
    }

    fn drop_layer(&mut self, cx: &mut Cx) {
        if let Some(layer) = self.layer.take() {
            if cx.has_key_focus(self.view.area()) {
                cx.set_key_focus(Area::Empty);
            }
            cx.native_layer(layer.id()).close();
        }
    }

    /// Consume a one-use host ticket ([`register_auth_lifetime`]) into this sheet's
    /// isolate: the sign-in is cancelled when the isolate goes away. A contained app
    /// cannot consume a ticket, even one it somehow learned.
    pub fn bind_auth_lifetime(&mut self, cx: &mut Cx, ticket: &str) -> bool {
        if crate::splash_policy::is_enforced(self.heap_key()) || self.layer.is_some() {
            return false;
        }
        if self.auth_lifetime_ticket == ticket {
            return self.auth_lifetime.as_ref().and_then(Weak::upgrade).is_some_and(|flag| !flag.load(Ordering::SeqCst));
        }
        if self.auth_lifetime.is_some() {
            return false;
        }
        let Some(vm_id) = cx.script_ref_vm_id(&self.view.source) else { return false };
        if vm_id == MAIN_SPLASH_VM_ID {
            return false;
        }
        let flag = AUTH_LIFETIMES.with(|tickets| tickets.borrow_mut().remove(ticket)).and_then(|weak| weak.upgrade());
        let Some(flag) = flag else { return false };
        if !bind_splash_cancellation(vm_id, flag.clone()) {
            return false;
        }
        self.auth_lifetime = Some(Arc::downgrade(&flag));
        self.auth_lifetime_ticket = ticket.to_owned();
        true
    }

    /// A host sheet's sign-in page: `url` on its own origin, ended by reaching
    /// `callback` exactly. False for a contained app, a reader with no live bound
    /// sign-in, or a platform without the page.
    pub fn open_auth(&mut self, cx: &mut Cx, url: &str, callback: &str) -> bool {
        let live = self.auth_lifetime.as_ref().and_then(Weak::upgrade).is_some_and(|flag| !flag.load(Ordering::SeqCst));
        if crate::splash_policy::is_enforced(self.heap_key()) || !live || !HAS_AUTH_PAGE {
            return false;
        }
        self.close(cx);
        self.layer = Some(cx.native_layer_new(NativeContent::WebAuth { url: url.to_owned(), callback: callback.to_owned() }));
        self.url = Some(url.to_owned());
        self.auth_redirect = callback.to_owned();
        self.auth_callback.clear();
        self.auth_state = "loading".into();
        self.auth_mode = true;
        self.open = true;
        self.failed = false;
        self.view.redraw(cx);
        true
    }

    /// The open sign-in page's layer, for the host that holds the sheet; `None` for
    /// an ordinary page or a contained app.
    pub fn auth_layer_id(&self) -> Option<NativeLayerId> {
        if self.auth_mode && self.open && !crate::splash_policy::is_enforced(self.heap_key()) {
            self.layer_id()
        } else {
            None
        }
    }

    fn layer_event(&mut self, cx: &mut Cx, kind: &NativeLayerEventKind) {
        match kind {
            NativeLayerEventKind::Realized(NativeLayerMode::Unsupported) => {
                self.failed = true;
                if self.auth_mode {
                    self.auth_changed(cx, "error");
                } else {
                    self.report(cx, "web pages are not available on this platform".into());
                }
            }
            NativeLayerEventKind::Crashed(why) => {
                self.failed = true;
                if self.auth_mode {
                    self.auth_changed(cx, "error");
                } else {
                    let why = format!("could not load {}: {why}", self.url.as_deref().unwrap_or(""));
                    self.report(cx, why);
                }
            }
            NativeLayerEventKind::Closed => {
                self.layer = None;
                if self.open {
                    self.open = false;
                    if self.auth_mode {
                        self.auth_changed(cx, "cancelled");
                    }
                }
            }
            NativeLayerEventKind::Auth(state) if self.auth_mode && self.open => {
                let state = match state {
                    NativeLayerAuth::Loading => "loading",
                    NativeLayerAuth::Loaded => "loaded",
                    NativeLayerAuth::Blocked => "blocked",
                    NativeLayerAuth::Error => "error",
                    NativeLayerAuth::Callback(url) => {
                        self.auth_callback = url.clone();
                        self.close(cx);
                        "callback"
                    }
                    NativeLayerAuth::Cancelled => {
                        self.close(cx);
                        "cancelled"
                    }
                };
                self.auth_changed(cx, state);
            }
            NativeLayerEventKind::FocusIn => cx.set_key_focus(self.view.area()),
            NativeLayerEventKind::FocusOut => {
                if cx.has_key_focus(self.view.area()) {
                    cx.set_key_focus(Area::Empty);
                }
            }
            // A sign-in page's title and URL stay in the layer: only the callback
            // carries a URL out of it.
            _ => {}
        }
    }
}

fn string_arg(vm: &mut ScriptVm, args: ScriptValue, index: usize, what: &'static str) -> Option<String> {
    let args = args.as_object()?;
    let value = vm.vec_value_trap(args, index);
    if value.is_err() {
        return None;
    }
    vm.cast_to_owned_string(value, what)
}

impl Widget for WebReader {
    fn script_call(&mut self, vm: &mut ScriptVm, method: LiveId, args: ScriptValue) -> ScriptAsyncResult {
        if method == live_id!(open) {
            let Some(url) = string_arg(vm, args, 0, "copying a reader url") else { return ScriptAsyncResult::Return(FALSE) };
            let opened = vm.with_cx_mut(|cx| self.open(cx, url.trim()));
            return ScriptAsyncResult::Return(opened.into());
        }
        if method == live_id!(close) {
            vm.with_cx_mut(|cx| self.close(cx));
            return ScriptAsyncResult::Return(NIL);
        }
        if method == live_id!(is_open) {
            return ScriptAsyncResult::Return(self.open.into());
        }
        if method == live_id!(error) {
            return ScriptAsyncResult::Return(vm.new_string(&self.last_error));
        }
        if method == live_id!(url) {
            return ScriptAsyncResult::Return(vm.new_string(self.url.as_deref().unwrap_or("")));
        }
        // The sign-in methods answer only a host sheet: a contained app, or a call
        // from one, gets false.
        if method == live_id!(bind_auth_lifetime) {
            if crate::splash_policy::is_enforced(self.heap_key()) || crate::splash_policy::is_enforced(vm.heap_key()) {
                return ScriptAsyncResult::Return(FALSE);
            }
            let bound = string_arg(vm, args, 0, "binding host authentication")
                .is_some_and(|ticket| vm.with_cx_mut(|cx| self.bind_auth_lifetime(cx, &ticket)));
            return ScriptAsyncResult::Return(bound.into());
        }
        let auth_method = [live_id!(open_auth), live_id!(auth_status), live_id!(auth_callback), live_id!(auth_back), live_id!(auth_retry)];
        if auth_method.contains(&method) {
            if crate::splash_policy::is_enforced(self.heap_key()) {
                return ScriptAsyncResult::Return(FALSE);
            }
            if method == live_id!(open_auth) {
                let url = string_arg(vm, args, 0, "opening host authentication");
                let callback = string_arg(vm, args, 1, "opening host authentication");
                let opened = match (url, callback) {
                    (Some(url), Some(callback)) => vm.with_cx_mut(|cx| self.open_auth(cx, &url, &callback)),
                    _ => false,
                };
                return ScriptAsyncResult::Return(opened.into());
            }
            if method == live_id!(auth_status) {
                return ScriptAsyncResult::Return(vm.new_string(&self.auth_state));
            }
            if method == live_id!(auth_callback) {
                let callback = std::mem::take(&mut self.auth_callback);
                return ScriptAsyncResult::Return(vm.new_string(&callback));
            }
            if self.auth_mode && self.open {
                vm.with_cx_mut(|cx| {
                    if method == live_id!(auth_back) {
                        if let Some(id) = self.layer_id() {
                            cx.native_layer(id).history(-1);
                        }
                    } else if let Some(url) = self.url.clone() {
                        // A retry is a fresh page with a fresh private store.
                        let callback = self.auth_redirect.clone();
                        self.open_auth(cx, &url, &callback);
                    }
                });
            }
            return ScriptAsyncResult::Return(NIL);
        }
        self.view.script_call(vm, method, args)
    }

    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        self.view.handle_event(cx, event, scope);
        match event {
            Event::Shutdown => self.close(cx),
            Event::NativeLayer(layer_event) if Some(layer_event.layer) == self.layer_id() => {
                self.layer_event(cx, &layer_event.kind);
                self.view.redraw(cx);
            }
            _ => {}
        }
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        let step = self.view.draw_walk(cx, scope, walk);
        // Not drawn means not placed: the frame hides a layer this widget skipped.
        if step.is_done() && self.view.visible && self.open && !self.failed {
            if let Some(layer) = &self.layer {
                let rect = self.view.area().rect(cx);
                // Something a shell stacks over it (a menu, a sheet, a window in front)
                // hides it: a native layer can't be cut around what is in front of it.
                if let Some(radius) = web_view_drawn(rect) {
                    layer.draw(cx, rect, NativeLayerStyle { radius, ..NativeLayerStyle::default() });
                }
            }
        }
        step
    }
}


// ---- What is in front of the web views ----------------------------------------------------
//
// A native web view lies over everything its window draws, so nothing a window draws can be
// in front of one unless the web view makes room. A shell that stacks things over its apps
// says what it draws as it draws it (`begin_web_view_frame` and the rest, below): the
// windows, its own surfaces over them, and what each puts in front (`cover_web_views`, and a
// `View{over_web: true}`, a popup menu, a tip or a modal in a script). A web view that
// something lay in front of in the last frame isn't placed in this one: a native layer takes
// no shape here, so a covered one hides until nothing is over it.

#[derive(Clone, Copy, Debug, PartialEq)]
struct WebShape {
    rect: Rect,
    radius: f64,
}

/// A cover hides the readers below it: a higher `layer`, or the same layer and drawn before
/// it. Layer 0 is the windows, in which what is drawn later is in front. Above them each of a
/// shell's surfaces has a layer, in draw order.
#[derive(Clone, Copy, Debug)]
struct WebCover {
    shape: WebShape,
    layer: u32,
    /// In its own layer, it hides the readers drawn before this many had been.
    before: usize,
}

impl WebCover {
    fn over(&self, index: usize, layer: u32) -> bool {
        self.layer > layer || (self.layer == layer && self.before > index)
    }
}

#[derive(Default)]
struct Front {
    /// A shell is counting this frame.
    counting: bool,
    covers: Vec<WebCover>,
    /// The last counted frame's covers, which decide what shows in this one.
    last_covers: Vec<WebCover>,
    /// Readers drawn this frame, and in the last one.
    drawn: usize,
    last_drawn: usize,
    window: Option<WebShape>,
    window_overlays: Vec<WebShape>,
    layer: u32,
    in_surface: bool,
}

thread_local! {
    static FRONT: std::cell::RefCell<Front> = Default::default();
}

fn overlaps(a: Rect, b: Rect) -> bool {
    a.pos.x < b.pos.x + b.size.x
        && b.pos.x < a.pos.x + a.size.x
        && a.pos.y < b.pos.y + b.size.y
        && b.pos.y < a.pos.y + a.size.y
}

impl Front {
    fn push(&mut self, shape: WebShape, layer: u32, before: usize) {
        let rect = shape.rect;
        if rect.size.x <= 0.0 || rect.size.y <= 0.0 {
            return;
        }
        // The rows of a menu, the cards in a column: what lies inside the last is nothing new.
        if self.covers.last().is_some_and(|last| {
            let outer = last.shape.rect;
            last.layer == layer
                && last.before == before
                && rect.pos.x >= outer.pos.x
                && rect.pos.y >= outer.pos.y
                && rect.pos.x + rect.size.x <= outer.pos.x + outer.size.x
                && rect.pos.y + rect.size.y <= outer.pos.y + outer.size.y
        }) {
            return;
        }
        self.covers.push(WebCover { shape, layer, before });
    }
}

/// A frame starts, before a shell draws, and `counts` says whether this shell stacks things
/// over its web views and will say what they are. Returns whether there are pages to care
/// about (a reader showed in the last frame): then the frame should walk everything.
pub fn begin_web_view_frame(counts: bool) -> bool {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        let pages = counts && front.last_drawn > 0;
        front.counting = counts;
        front.covers.clear();
        front.drawn = 0;
        front.window = None;
        front.window_overlays.clear();
        front.layer = 0;
        front.in_surface = false;
        pages || counts
    })
}

/// This frame draws the shell's windows.
pub fn web_view_frame_walks() {}

/// A window is about to draw its contents, here and this round at the corners. Its readers
/// are inside it, the readers already drawn are behind it.
pub fn enter_web_view_window(rect: Rect, radius: f64) {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        if !front.counting {
            return;
        }
        let shape = WebShape { rect, radius };
        let before = front.drawn;
        front.push(shape, 0, before);
        front.window = Some(shape);
    });
}

/// That window is done. What it drew in overlay lists lies over all its readers.
pub fn leave_web_view_window() {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        front.window = None;
        let before = front.drawn;
        for shape in std::mem::take(&mut front.window_overlays) {
            front.push(shape, 0, before);
        }
    });
}

/// One of a shell's surfaces starts: from here to `end_web_view_surface` what it draws is
/// one layer over the windows, and over the surfaces before it.
pub fn begin_web_view_surface() {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        front.layer += 1;
        front.in_surface = true;
    });
}

pub fn end_web_view_surface() {
    FRONT.with(|front| front.borrow_mut().in_surface = false);
}

/// Something is drawn here, now, in front of the web views under it: in a window, those
/// drawn so far. Outside one, all the windows' and the surfaces' before this.
pub fn cover_web_views(rect: Rect, radius: f64) {
    let before = web_views_drawn();
    cover_web_views_drawn_before(rect, radius, before);
}

/// How many readers are drawn so far, to give `cover_web_views_drawn_before`.
pub fn web_views_drawn() -> usize {
    FRONT.with(|front| front.borrow().drawn)
}

/// `cover_web_views`, for a thing that knows its place only now that it is drawn, and may
/// have readers of its own: it is in front of the first `before` to be drawn, not of those.
pub fn cover_web_views_drawn_before(rect: Rect, radius: f64, before: usize) {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        if !front.counting {
            return;
        }
        let shape = WebShape { rect, radius };
        if front.window.is_some() {
            front.push(shape, 0, before);
        } else if front.in_surface {
            let layer = front.layer;
            front.push(shape, layer, before);
        } else {
            let layer = front.layer + 1;
            front.push(shape, layer, 0);
        }
    });
}

/// `cover_web_views` for something in an overlay list, which lies over its whole window (or
/// surface) wherever in the tree it draws: a menu, a tip.
pub fn cover_web_views_overlay(rect: Rect, radius: f64) {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        if !front.counting {
            return;
        }
        let shape = WebShape { rect, radius };
        if front.window.is_some() {
            front.window_overlays.push(shape);
        } else {
            let layer = front.layer;
            front.push(shape, layer, usize::MAX);
        }
    });
}

/// The frame is drawn: its covers decide what shows in the next one.
pub fn end_web_view_frame(_cx: &mut Cx) {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        if !front.counting {
            front.last_covers.clear();
            front.last_drawn = 0;
            return;
        }
        front.last_covers = std::mem::take(&mut front.covers);
        front.last_drawn = front.drawn;
    });
}

/// Readers whose isolate let them go without closing: a native layer goes with its handle,
/// so there is nothing left to do.
pub fn drain_dropped_web_readers(_cx: &mut Cx) {}

/// A reader at `rect` is being drawn. The corners to place it with (top-left, top-right,
/// bottom-right, bottom-left): the window's own where the reader reaches that corner of the
/// window it is in. `None` when something lay in front of it in the last frame.
fn web_view_drawn(rect: Rect) -> Option<[f64; 4]> {
    FRONT.with(|front| {
        let mut front = front.borrow_mut();
        if !front.counting {
            return Some([0.0; 4]);
        }
        let index = front.drawn;
        front.drawn += 1;
        let layer = if front.window.is_some() { 0 } else { front.layer };
        let covered = front.last_covers.iter().any(|cover| cover.over(index, layer) && overlaps(cover.shape.rect, rect));
        if covered {
            return None;
        }
        let Some(window) = front.window else { return Some([0.0; 4]) };
        let near = |a: f64, b: f64| (a - b).abs() < 1.0;
        let (w, r) = (window.rect, rect);
        let (left, top) = (near(r.pos.x, w.pos.x), near(r.pos.y, w.pos.y));
        let right = near(r.pos.x + r.size.x, w.pos.x + w.size.x);
        let bottom = near(r.pos.y + r.size.y, w.pos.y + w.size.y);
        let corner = |on: bool| if on { window.radius } else { 0.0 };
        Some([corner(top && left), corner(top && right), corner(bottom && right), corner(bottom && left)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flag() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    #[test]
    fn auth_tickets_are_bounded_one_use_and_never_keep_a_sign_in_alive() {
        let empty = flag();
        assert!(!register_auth_lifetime("", &empty));
        assert!(empty.load(Ordering::SeqCst), "a refused ticket cancels its sign-in");
        let long = flag();
        assert!(!register_auth_lifetime(&"t".repeat(129), &long));
        assert!(long.load(Ordering::SeqCst));
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(!register_auth_lifetime("web-reader-cancelled", &cancelled));

        let first = flag();
        assert!(register_auth_lifetime("web-reader-ticket", &first));
        let second = flag();
        assert!(!register_auth_lifetime("web-reader-ticket", &second), "a ticket is registered once");
        assert!(second.load(Ordering::SeqCst));
        assert!(!first.load(Ordering::SeqCst));

        // A dropped sign-in frees its ticket.
        drop(first);
        let again = flag();
        assert!(register_auth_lifetime("web-reader-ticket", &again));
        again.store(true, Ordering::SeqCst);
    }

    #[test]
    fn a_dead_or_main_isolate_cannot_hold_a_sign_in() {
        let main = flag();
        assert!(!bind_splash_cancellation(MAIN_SPLASH_VM_ID, main.clone()));
        assert!(main.load(Ordering::SeqCst));

        let vm = crate::widget_async::SplashVmId(0x5eb_0001);
        let bound = flag();
        assert!(bind_splash_cancellation(vm, bound.clone()));
        assert!(!bound.load(Ordering::SeqCst));
        crate::widget_async::mark_splash_isolate_dead(vm);
        assert!(bound.load(Ordering::SeqCst), "the isolate going away cancels the sign-in");

        let late = flag();
        assert!(!bind_splash_cancellation(vm, late.clone()), "a dead isolate binds nothing");
        assert!(late.load(Ordering::SeqCst));
    }
}
