use {
    crate::{area::Area, event::finger::KeyModifiers, window::WindowId},
    std::cell::RefCell,
    std::rc::Rc,
};

pub use makepad_studio_protocol::{
    CharOffset, FullTextState, ImeAction, ImeActionEvent, KeyCode, KeyEvent, TextInputEvent,
};

#[derive(Default)]
pub struct CxKeyboard {
    pub(crate) prev_key_focus: Area,
    pub(crate) next_key_focus: Area,
    pub(crate) key_focus: Area,
    /// The key focus of each window that lost the keyboard, restored when it gets it back. Kept
    /// here, not in the window widget, so a redraw while it is away moves it like the live focus
    /// (update_area): a stale copy would never match the widget's area again.
    pub(crate) parked_key_focus: Vec<(WindowId, Area)>,
    /// The view that asked for keys. A press on a control leaves the keyboard
    /// with it, as on a Mac, where a toolbar button never takes it from a list.
    pub(crate) key_keeper: Area,
    /// Whether a press alone gave the keyboard to `next_key_focus`, `key_focus` and
    /// `prev_key_focus`: a view with a cursor takes it so, and reads no text of its
    /// own. A view that also asks for it is a field or an editor.
    pub(crate) next_pressed: bool,
    pub(crate) key_pressed: bool,
    pub(crate) prev_pressed: bool,
    /// The field Tab just brought the keyboard to: it selects its words.
    pub(crate) tabbed_to: Area,
    /// What had the keyboard when a sheet came up over it, by who hosts the sheet,
    /// and whether a press alone had given it the keyboard.
    pub(crate) under_sheets: Vec<(u64, Area, bool)>,
    #[allow(dead_code)]
    pub(crate) keys_down: Vec<KeyEvent>,
    pub(crate) text_ime_dismissed: bool,
    pub(crate) has_physical_keyboard: bool,
}

impl CxKeyboard {
    pub fn has_physical_keyboard(&self) -> bool {
        self.has_physical_keyboard
    }

    pub fn modifiers(&self) -> KeyModifiers {
        if let Some(key) = self.keys_down.first() {
            key.modifiers
        } else {
            Default::default()
        }
    }

    pub fn set_key_focus(&mut self, focus_area: Area) {
        self.give_key_focus(focus_area);
        self.next_pressed = false;
    }

    /// A view takes the keyboard because it was pressed, and asks for nothing more. One
    /// that has it already, or asked for it earlier in this event, stays what it was.
    pub fn set_key_focus_on_press(&mut self, focus_area: Area) {
        if self.next_key_focus != focus_area {
            self.next_pressed = true;
        }
        self.give_key_focus(focus_area);
    }

    fn give_key_focus(&mut self, focus_area: Area) {
        self.text_ime_dismissed = false;
        self.next_key_focus = focus_area;
        self.tabbed_to = Area::Empty;
    }

    pub fn set_key_focus_by_tab(&mut self, focus_area: Area) {
        self.set_key_focus(focus_area);
        self.tabbed_to = focus_area;
    }

    /// Whether `area` just got the keyboard from Tab; asked once.
    pub fn take_tabbed_to(&mut self, area: Area) -> bool {
        !area.is_empty() && std::mem::take(&mut self.tabbed_to) == area
    }

    pub fn keep_key_focus(&mut self, focus_area: Area) {
        self.set_key_focus(focus_area);
        self.key_keeper = focus_area;
    }

    pub fn key_focus_kept(&self) -> bool {
        !self.key_focus.is_empty() && self.key_focus == self.key_keeper
    }

    pub fn key_focus_pressed(&self) -> bool {
        !self.key_focus.is_empty() && self.key_pressed
    }

    pub fn key_focus(&self) -> Area {
        self.key_focus
    }

    pub fn revert_key_focus(&mut self) {
        self.next_key_focus = self.prev_key_focus;
        self.next_pressed = self.prev_pressed;
    }

    pub fn next_key_focus(&self) -> Area {
        self.next_key_focus
    }

    pub fn has_key_focus(&self, focus_area: Area) -> bool {
        self.key_focus == focus_area
    }

    pub fn set_text_ime_dismissed(&mut self) {
        self.text_ime_dismissed = true;
    }

    pub fn reset_text_ime_dismissed(&mut self) {
        self.text_ime_dismissed = false;
    }

    pub fn park_key_focus(&mut self, window: WindowId) {
        self.parked_key_focus.retain(|(w, _)| *w != window);
        self.parked_key_focus.push((window, self.key_focus));
        self.set_key_focus(Area::Empty);
    }

    pub fn unpark_key_focus(&mut self, window: WindowId) {
        if let Some(i) = self.parked_key_focus.iter().position(|(w, _)| *w == window) {
            let (_, area) = self.parked_key_focus.remove(i);
            self.set_key_focus(area);
        }
    }

    pub(crate) fn update_area(&mut self, old_area: Area, new_area: Area) {
        for (_, parked) in self.parked_key_focus.iter_mut() {
            if *parked == old_area {
                *parked = new_area;
            }
        }
        if self.key_focus == old_area {
            self.key_focus = new_area
        }
        if self.prev_key_focus == old_area {
            self.prev_key_focus = new_area
        }
        if self.next_key_focus == old_area {
            self.next_key_focus = new_area
        }
        if self.key_keeper == old_area {
            self.key_keeper = new_area
        }
        if self.tabbed_to == old_area {
            self.tabbed_to = new_area
        }
        for (_, under, _) in &mut self.under_sheets {
            if *under == old_area {
                *under = new_area
            }
        }
    }

    pub(crate) fn cycle_key_focus_changed(&mut self) -> Option<(Area, Area)> {
        if self.next_key_focus != self.key_focus {
            self.prev_key_focus = self.key_focus;
            self.prev_pressed = self.key_pressed;
            self.key_focus = self.next_key_focus;
            self.key_pressed = self.next_pressed;
            return Some((self.prev_key_focus, self.key_focus));
        }
        // The same view, asked for by name now, or pressed.
        self.key_pressed = self.next_pressed;
        None
    }

    #[allow(dead_code)]
    pub fn is_key_down(&mut self, key_code: KeyCode) -> bool {
        self.keys_down.iter().any(|k| k.key_code == key_code)
    }

    #[allow(dead_code)]
    pub(crate) fn process_key_down(&mut self, key_event: KeyEvent) {
        if self
            .keys_down
            .iter()
            .any(|k| k.key_code == key_event.key_code)
        {
            return;
        }
        self.keys_down.push(key_event);
    }

    #[allow(dead_code)]
    pub(crate) fn process_key_up(&mut self, key_event: KeyEvent) {
        if let Some(pos) = self
            .keys_down
            .iter()
            .position(|k| k.key_code == key_event.key_code)
        {
            self.keys_down.remove(pos);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn set_physical_keyboard_state(&mut self, connected: bool) {
        self.has_physical_keyboard = connected;
    }

    #[allow(dead_code)]
    pub(crate) fn update_physical_keyboard_state(
        &mut self,
        connected: bool,
    ) -> Option<PhysicalKeyboardEvent> {
        if self.has_physical_keyboard == connected {
            return None;
        }
        self.has_physical_keyboard = connected;
        Some(PhysicalKeyboardEvent { connected })
    }
}

#[derive(Clone, Debug)]
pub struct KeyFocusEvent {
    pub prev: Area,
    pub focus: Area,
}

#[derive(Clone, Debug)]
pub struct TextClipboardEvent {
    pub response: Rc<RefCell<Option<String>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalKeyboardEvent {
    pub connected: bool,
}

/// Event for replacing a specific range of text
#[derive(Clone, Debug)]
pub struct TextRangeReplaceEvent {
    /// Start index (in characters, not bytes) of range to replace
    pub start: usize,
    /// End index (in characters, not bytes) of range to replace
    pub end: usize,
    /// Text to insert at the range
    pub text: String,
    /// Text that the platform saw in the replaced range before editing.
    ///
    /// Used to reject or re-anchor stale autocorrection ranges.
    pub replaced_text: Option<String>,
    /// If the range no longer matches, treat this as ordinary text input.
    pub fallback_to_insert: bool,
}
