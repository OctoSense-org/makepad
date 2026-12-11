use crate::{
    makepad_derive_widget::*,
    makepad_draw::*,
    view::View,
    widget::*,
    widget_async::{
        splash_theme, splash_theme_generation, splash_theme_script, CxSplashVmExt, SplashTheme,
        SplashThemeScript, SplashVmId, MAIN_SPLASH_VM_ID, WIDGET_SCRIPT_INSTRUCTION_LIMIT,
    },
    widget_tree::CxWidgetExt,
};

// FORK PORT: the isolate `agent`/`sys` modules live in splash_agent.rs.
pub use crate::splash_agent::{
    collection_len, register_agent_module, set_collections, set_link, set_locale, set_prefs, SplashAction,
};

script_mod! {
    use mod.prelude.widgets_internal.*
    use mod.widgets.*

    mod.widgets.SplashBase = #(Splash::register_widget(vm))

    mod.widgets.Splash = set_type_default() do mod.widgets.SplashBase{
        width: Fill height: Fit
    }
}

#[derive(Script, WidgetRef, WidgetRegister)]
pub struct Splash {
    #[uid]
    uid: WidgetUid,
    #[source]
    source: ScriptObjectRef,
    #[deref]
    pub view: View,
    #[live]
    body: ArcStringMut,
    #[live]
    allow_net: bool,
    /// Host-only, inherited restriction on external I/O. Never script-settable.
    #[rust]
    host_io_only: bool,
    /// The app's private storage directory — the root of its jailed `fs`
    /// module (see splash_storage.rs). None (the default) = every storage
    /// call errors, which is right for previews/validation-less contexts.
    #[rust]
    sandbox_dir: Option<std::path::PathBuf>,
    #[rust]
    vm_id: SplashVmId,
    /// Index of this Splash's script body in its isolate's bodies list, cached
    /// at eval time so host->script calls don't depend on re-deriving the
    /// pointer-based ScriptMod identity (the struct could in principle move
    /// between eval and a later call).
    #[rust]
    body_id: Option<u16>,
    /// Host-trusted identity carried on every `host.request` this isolate
    /// makes (see splash_host.rs). None = requests arrive untagged, which a
    /// policy-enforcing host treats as deniable — right for previews.
    #[rust]
    host_tag: Option<String>,
    /// Granted-capability names `host.capabilities()` reports. Informational
    /// for the script's UI; enforcement is the host's per-request decision.
    #[rust]
    host_caps: Vec<String>,
    /// Whether this isolate's surface may raise user prompts (true for a
    /// foreground app host, false for background surfaces like home-screen
    /// widget tiles). Rides on every host.request as `may_prompt`.
    #[rust(true)]
    host_prompts: bool,
    /// Host API v1 device consent; never exposed as a script field.
    #[rust]
    device_consent: bool,
    /// Whole-jail byte cap when the host has granted this app extra room.
    /// None leaves the storage default.
    #[rust]
    storage_quota: Option<u64>,
    /// Cap on this isolate's retained script heap. None = no cap.
    #[rust]
    memory_bytes: Option<usize>,
    /// FORK PORT: the hosts the app's policy declares. `Some` puts the
    /// isolate under an enforced policy ([`crate::splash_policy`]).
    #[rust]
    policy_hosts: Option<Vec<String>>,
    /// FORK PORT: the instruction budget the policy declares (counted only).
    #[rust]
    instruction_budget: Option<u64>,
    /// FORK PORT: how long each entry into the isolate may run. None leaves
    /// Makepad's default, which upstream is no clock at all.
    #[rust]
    time_budget: Option<std::time::Duration>,
    /// FORK PORT: the live-data pump. A body that binds `sys.*` data, reads
    /// `sys.simsecs` or animates a time-reading shader re-evaluates (or
    /// repaints) from a per-frame tick while this is armed.
    #[rust]
    anim_next_frame: NextFrame,
    #[rust]
    animating: bool,
    /// The data-fetch epoch the body last evaluated against.
    #[rust]
    last_data_epoch: u64,
    #[rust]
    last_sim_tick: u64,
    /// FORK PORT: 1 Hz timer for `fn tick()` bodies.
    #[rust]
    tick_timer: Timer,
    /// What to call this script in error messages. Set by the host to the
    /// mini-app's id; empty for previews and one-off evals.
    ///
    /// Script errors are logged as `{file}:{line}:{col} - {message}` with
    /// nothing else to go on, and every Splash app used to report an empty
    /// file — so an error from a generated app named neither the app nor a
    /// usable line, and finding the culprit meant grepping every installed
    /// script by hand.
    #[rust]
    debug_name: String,
    #[rust]
    stylesheet: Option<crate::desktop_style::StyleSheet>,
    #[rust]
    style_pending: bool,
    /// Script timers the body's top-level statements registered at its last
    /// run. A style reapply runs those statements again, so these are stopped
    /// first; timers a handler started later are left alone.
    #[rust]
    startup_timers: Vec<LiveId>,
    /// What the last evaluation of the body reported (also logged): a host shows them instead
    /// of evaluating the body a second time in a throwaway isolate to find out.
    #[rust]
    last_errors: Vec<String>,
    /// `mod.*` entries the body introduced (its persistent models, e.g.
    /// `mod.state`). A style reapply restores them after the body's re-run, as
    /// `!vm.is_reload()`-guarded application state survives a style reload.
    #[rust]
    body_modules: Vec<LiveId>,
    /// The stock theme this isolate is pinned to; None follows the host's.
    #[rust]
    theme: Option<SplashTheme>,
    #[rust]
    styled: StyledTheme,
    /// The live-edit reload pass (`Cx::reload_generation`) the body last ran after: a later
    /// one runs it again on the isolate's registration as the pass left it.
    #[rust]
    reloaded_at: u64,
}

/// What an isolate was last styled with, and the host-theme generation it last checked.
#[derive(Clone, Default)]
struct StyledTheme {
    theme: SplashTheme,
    script: Option<std::rc::Rc<SplashThemeScript>>,
    pin: Option<SplashTheme>,
    generation: u64,
}

impl ScriptHook for Splash {
    fn on_after_apply(&mut self,vm:&mut ScriptVm,_apply:&Apply,_scope:&mut Scope,_value:ScriptValue) {
        let sheet=crate::desktop_style::current(vm);
        if sheet!=self.stylesheet {self.stylesheet=sheet;self.style_pending=true;}
    }
}

// `let fs = mod.fs` puts the jailed storage module (splash_storage.rs) in
// scope as a bare name — app scripts say `fs.read("/x")`, not `mod.fs.read`.
// A script reassigning `fs` only sabotages its own binding; the jail itself
// lives host-side.
/// Lines the no-net prefix occupies, which is the amount every reported
/// script line is ahead of the app's own file. Subtract it to get the line in
/// the `.splash` source; net-enabled apps carry one extra line
/// ([`SPLASH_NET_PREFIX_LINES`]).
///
/// It cannot be zero: the prefix would then have to share line 1 with the
/// app's first line, and a generated app's first line is its `// name:`
/// header — a comment, which would swallow the rest of the prefix.
pub const SPLASH_PREFIX_LINES: u32 = 3;
/// Line offset for net-enabled apps (their prefix adds `use mod.net`).
pub const SPLASH_NET_PREFIX_LINES: u32 = 4;

/// The prefix a body is evaluated under: the UI domain's default `use`s
/// (`makepad_script::domain::UI`), `use mod.net` for a net-enabled app, the
/// jailed storage and host bridge as bare names, and the root view it opens.
fn splash_prefix(allow_net: bool) -> String {
    let mut prefix = crate::makepad_script::domain::UI.use_prefix();
    if allow_net {
        prefix.push_str("use mod.net\n");
    }
    prefix.push_str("let fs = mod.fs\nlet host = mod.host\nView{height:Fit, ");
    prefix
}
const SPLASH_EVAL_INSTRUCTION_LIMIT: usize = 200_000;

impl Splash {
    /// Stable identity for the streaming script body, based on pointer address.
    fn self_id(&self) -> usize {
        self as *const Self as usize
    }

    /// Names this script for error reporting — see [`Self::debug_name`].
    pub fn set_debug_name(&mut self, name: &str) {
        self.debug_name = name.to_string();
    }

    /// Host-selected presentation for an embedded surface with its own isolate.
    /// The host's surrounding chrome can retain its own widget theme.
    pub fn set_stylesheet(&mut self, cx: &mut Cx, sheet: crate::desktop_style::StyleSheet) {
        if self.stylesheet.as_ref() != Some(&sheet) {
            self.stylesheet = Some(sheet);
            self.style_pending = true;
            self.view.redraw(cx);
        }
    }

    /// Pins this Splash's isolate to one of makepad's stock themes, without
    /// the host's [`SplashThemeScript`](crate::SplashThemeScript), e.g., for
    /// an app written before the host had a theme of its own. `None` follows
    /// the host's theme again. A running isolate restyles on its next draw.
    pub fn set_theme(&mut self, cx: &mut Cx, theme: Option<SplashTheme>) {
        if self.theme != theme {
            self.theme = theme;
            self.view.redraw(cx);
        }
    }

    /// The theme and host script this isolate should be styled with. A pinned
    /// theme takes none of the host's script.
    fn wanted_style(&self) -> (SplashTheme, Option<std::rc::Rc<SplashThemeScript>>) {
        match self.theme {
            Some(theme) => (theme, None),
            None => (splash_theme(), splash_theme_script()),
        }
    }

    fn current_style(&self) -> StyledTheme {
        let (theme, script) = self.wanted_style();
        StyledTheme { theme, script, pin: self.theme, generation: splash_theme_generation() }
    }

    /// Whether the theme moved off what the isolate was styled with. A switch
    /// away and back again doesn't count.
    fn needs_restyle(&mut self) -> bool {
        let generation = splash_theme_generation();
        if self.styled.generation == generation && self.styled.pin == self.theme {
            return false;
        }
        self.styled.generation = generation;
        self.styled.pin = self.theme;
        let (theme, script) = self.wanted_style();
        theme != self.styled.theme || script.as_deref() != self.styled.script.as_deref()
    }

    /// Restyles a running isolate onto the theme it should now have, then runs
    /// the body again on it, as a stylesheet change does. That run starts the
    /// app over, so the timers and pending host requests of the previous run
    /// are dropped first rather than left to write over the new one.
    fn restyle_theme(&mut self, cx: &mut Cx) {
        self.styled = self.current_style();
        let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
        stop_script_timers(cx, &isolate_timer_ids(cx, heap_key));
        self.startup_timers.clear();
        crate::splash_host::forget_callbacks(heap_key);

        let (theme, script) = (self.styled.theme, self.styled.script.clone());
        let vm_id = self.vm_id;
        let loader = crate::widget_async::isolate_loader(cx, vm_id);
        crate::widget_async::contain_isolate_panic("theme restyle", || {
            cx.with_script_vm_id(vm_id, |vm| {
                crate::widget_async::restyle_isolate(vm, theme, script, loader.as_ref());
            });
        });
        self.eval_styled_body(cx, true);
    }

    /// The body's identity within its isolate, carried in `ScriptMod`'s
    /// `module_path`.
    ///
    /// It used to live in `line`, which the VM adds to a script's real line
    /// when it reports an error (`ScriptCode::ip_to_loc`) — so every location
    /// came out as `real_line + a_pointer_address`, i.e. numbers like
    /// 1804943384. `module_path` is a free-form string nobody else reads for
    /// these bodies, so identity and line no longer fight over one field.
    fn body_key(&self) -> String {
        format!("splash#{}", self.self_id())
    }

    /// The name a script error reports. Falls back to something searchable
    /// rather than the empty string that made these untraceable.
    ///
    /// Errors read `splash:<name>:<line>:<col>`, where `<line>` is ahead of
    /// the app's own file by [`SPLASH_PREFIX_LINES`].
    fn source_label(&self) -> String {
        if self.debug_name.is_empty() {
            format!("splash:{}", self.self_id())
        } else {
            format!("splash:{}", self.debug_name)
        }
    }

    fn eval_body(&mut self, cx: &mut Cx) {self.eval_styled_body(cx,false);}

    /// Stops an app whose isolate the host could not register again (a theme change, a
    /// live edit) in the room the app's memory cap leaves for that: the isolate's library
    /// is partial, and a body run on it would fail in ways that name anything but the cap.
    /// The app's errors say why it stopped.
    fn stop_cut_short(&mut self, cx: &mut Cx) {
        let error = "script heap allocation limit exceeded: the app is too far over its memory cap for the host to register its library again, and was stopped".to_string();
        log!("splash: {}", error);
        self.stop(cx);
        self.last_errors = vec![error];
    }

    fn eval_styled_body(&mut self,cx:&mut Cx,preserve:bool) {
        let body = self.body.as_ref();
        if body.is_empty() {
            return;
        }
        self.reloaded_at = cx.reload_generation;

        // No guest code has run on an isolate allocated here until the body does, below.
        let fresh = self.vm_id == MAIN_SPLASH_VM_ID;
        if fresh {
            self.host_io_only |= cx.script_data.std.host_io_only();
            self.styled = self.current_style();
            self.vm_id = cx.alloc_splash_vm_with_theme(self.allow_net, self.host_io_only, self.theme);
        }
        // (Re)bind this isolate's storage jail and host-bridge identity.
        // Keyed by heap so the script can neither read nor retarget them.
        let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
        // A restyle before this, or the reload pass a live edit ran on the entry above.
        if crate::widget_async::isolate_registration_cut_short(cx, heap_key) {
            self.stop_cut_short(cx);
            return;
        }
        crate::splash_storage::set_root_for_heap(heap_key, self.sandbox_dir.clone());
        crate::splash_host::set_tag_for_heap(heap_key, self.host_tag.clone());
        crate::splash_host::set_caps_for_heap(heap_key, self.host_caps.clone());
        crate::splash_host::set_prompts_for_heap(heap_key, self.host_prompts);
        crate::splash_storage::set_quota_for_heap(heap_key, self.storage_quota);
        // A fresh isolate is capped further down, once the host is done registering on it.
        let (cap_now, cap_when_registered) = if fresh { (None, self.memory_bytes) } else { (self.memory_bytes, None) };
        if let Some(bytes) = cap_now {
            cx.with_script_vm_id(self.vm_id, |vm| set_running_isolate_cap(vm, Some(bytes)));
        }
        cx.set_splash_vm_time_budget(self.vm_id, self.time_budget);
        self.apply_policy(heap_key);
        crate::splash_policy::set_device_consent_for_heap(heap_key, self.device_consent);

        let body_key = self.body_key();
        // Full code string: prefix + body (no closing - parser auto-closes)
        let prefix = splash_prefix(self.allow_net);
        let code = format!("{}{}", prefix, body);

        // Identity is stable (same module_path each call) AND the location
        // fields are left alone, so `ip_to_loc` reports the script's own line
        // instead of one offset by a pointer address.
        let script_mod = ScriptMod::new("", &self.body_key(), &self.source_label(), 0, 0, "", &[]);

        let vm_id = self.vm_id;
        let sheet=if self.host_io_only {None} else {self.stylesheet.clone()};
        let loader=if sheet.is_some() {crate::widget_async::isolate_loader(cx,vm_id)} else {None};
        let (theme, script) = (self.styled.theme, self.styled.script.clone());
        self.style_pending=false;
        // A style reapply runs the body's top-level statements again: only the
        // body defines the widget tree, and that tree has to be rebuilt on the
        // restyled `mod.widgets` protos (reload mode allocates a fresh widgets
        // module, so the existing instances' protos are stale). The re-run's
        // side effects are contained here, not repeated:
        // - timers the previous run registered are stopped first, so a
        //   top-level `start_interval` is re-armed rather than stacked;
        // - `mod.*` entries the body introduced (`mod.state`) are restored
        //   after the run, so the app's data survives the way
        //   `!vm.is_reload()`-guarded application state does.
        // Timers a handler started later and `let` bindings are not touched.
        if preserve {
            stop_script_timers(cx, &std::mem::take(&mut self.startup_timers));
        }
        let timers_before = isolate_timer_ids(cx, heap_key);
        let body_modules = std::mem::take(&mut self.body_modules);
        let mut new_view = None;
        let mut body_modules_out = Vec::new();
        let mut errors_out = vec!["the script crashed its isolate".to_string()];
        let mut cut_short = false;
        let mut rerun_cap = None;
        crate::widget_async::contain_isolate_panic("app source eval", || {
            // An isolate whose library is not registered yet takes the sheet into the
            // registration itself: once, styled, instead of the stock library and then this.
            let sheet = sheet.filter(|sheet| !crate::widget_async::restyle_lazy_isolate(cx, vm_id, sheet));
            if let Some(sheet)=sheet {
                cx.with_script_vm_id(vm_id, |vm| {
                    if crate::desktop_style::current(vm).as_ref()!=Some(&sheet) {
                        crate::desktop_style::install(vm,sheet);
                        // Keep the isolate's existing prelude/resource handles and jail.
                        // The sheet's fonts load through the resource loader the
                        // isolate was stripped of, so the restyle has it while it runs.
                        crate::widget_async::restyle_isolate(vm, theme, script, loader.as_ref());
                    }
                });
                if crate::widget_async::isolate_registration_cut_short(cx, heap_key) {
                    cut_short = true;
                    return;
                }
            }
            let (view, body_modules, errors) = cx.with_script_vm_id(vm_id, |vm| {
                // Vocabulary this app's grants entitle it to, now that its policy is seated
                // (see `register_splash_isolate_mod_for`).
                crate::widget_async::apply_granted_isolate_mods(vm);
                if let Some(bytes) = cap_when_registered {
                    // The cap is the app's allowance, not the library's: the library is
                    // registered before the app's first statement rather than by it, while
                    // nothing of the app's can be in its way, and with the sheet and the
                    // granted mods above it is the host's share of the heap. The collection
                    // sizes the collector's table for all of it.
                    vm.expand_all_lazy();
                    vm.gc();
                    vm.bx.heap.adopt_heap_as_host();
                    vm.bx.heap.set_max_heap_bytes(Some(bytes));
                }
                // Everything on `mod` that is not the body's own; whatever the run
                // adds beyond this is the body's.
                let mut known = module_keys(vm);
                known.retain(|key| !body_modules.contains(key));
                let saved = if preserve { snapshot_modules(vm, &body_modules) } else { Vec::new() };
                // What the body's last run built is held until this run's has taken its place,
                // and with it the registration that run was built on, which the host has
                // replaced since. An app near its cap would be refused this run, keep both
                // for good, and be charged for the replaced registration from the next
                // collection on. So the run the host asked for has room for as much again
                // as the app holds, at most its cap again, until the collection after it
                // has freed what the run replaced.
                let registered_again = crate::widget_async::take_isolate_registered_again(vm);
                rerun_cap = cap_now.filter(|_| preserve && registered_again);
                if let Some(bytes) = rerun_cap {
                    let held = vm.bx.heap.accounted_heap_bytes().min(bytes);
                    vm.bx.heap.set_max_heap_bytes(Some(bytes.saturating_add(held)));
                }
                vm.capture_errors();
                let value = vm.with_instruction_limit(SPLASH_EVAL_INSTRUCTION_LIMIT as u64, |vm| {
                    if preserve {
                        vm.with_reload(|vm| vm.eval_with_append_source(script_mod, &code, NIL.into()))
                    } else {
                        vm.eval_with_append_source(script_mod, &code, NIL.into())
                    }
                });
                crate::splash_policy::charge(heap_key, vm.last_limit_consumed());
                if preserve {
                    restore_modules(vm, saved);
                }
                let body_modules: Vec<LiveId> = module_keys(vm)
                    .into_iter()
                    .filter(|key| !known.contains(key))
                    .collect();
                let mut errors = vm.take_errors();
                for e in &errors {
                    log!("splash: {}", e);
                }
                if errors.is_empty() && !value.is_err() && value.as_object().is_none() {
                    errors.push("script has no root widget (e.g. View{...}) as its final expression".to_string());
                }
                let view = if !value.is_err() && !value.is_nil() {
                    if preserve {
                        let walk=self.view.walk;
                        self.view.script_apply(vm,&Apply::ScriptReapply,&mut Scope::empty(),value);
                        self.view.walk=walk;
                        None
                    } else {Some(View::script_from_value(vm, value))}
                } else {
                    // A body that fails to evaluate leaves the Splash showing
                    // its previous view — or nothing at all. Say so: a silent
                    // blank widget is the hardest bug in this file to find.
                    if value.is_err() {
                        if errors.is_empty() {
                            errors.push("script evaluated to an error".to_string());
                        }
                    } else {
                        log!("splash: script body evaluated to nothing (no root view)");
                    }
                    None
                };
                (view, body_modules, errors)
            });
            new_view = view;
            body_modules_out = body_modules;
            errors_out = errors;
        });
        if let Some(bytes) = rerun_cap {
            // The cap is the app's allowance again, whether the run ended or crashed. An app
            // the run left over it is found over here, and is told so where it next runs.
            cx.with_script_vm_id(vm_id, |vm| {
                vm.gc();
                vm.bx.heap.set_max_heap_bytes(Some(bytes));
            });
        }
        if cut_short {
            self.stop_cut_short(cx);
            return;
        }
        self.last_errors = errors_out;
        self.body_modules = body_modules_out;
        self.startup_timers = isolate_timer_ids(cx, heap_key)
            .into_iter()
            .filter(|id| !timers_before.contains(id))
            .collect();

        if let Some(mut view) = new_view {
            // The HOST owns this widget's slot in its tree: `Splash{width: Fill
            // height: Fill}` is a promise about the space the Splash occupies,
            // and rebuilding the body from script must not silently take it
            // away. Without this the freshly-minted view arrives with the
            // Splash type-default walk (Fill/Fit) and a host asking for a
            // full-height Splash gets a zero-height one that draws nothing.
            view.walk = self.view.walk;
            // Cache the body index for host->script calls (call_script_fn etc).
            self.body_id = cx.with_script_vm_id(vm_id, |vm| vm.body_by_module_path(&body_key));
            // Redraw where the OLD view was drawn: the new view has no area yet,
            // so a redraw after the swap reaches nothing, and a body re-evaluated
            // with no other redraw pending (a settled edit, a timer) kept
            // showing the old draw calls -- a time-reading shader animated on
            // with its old code.
            self.view.redraw(cx);
            self.view = view;
            // Make `ui` a global in this splash's VM so helper `fn`s inside the block can use
            // `ui.<id>.set_text(...)`, not just inline handlers. It points at the Splash widget
            // itself (not the wrapper view, which never becomes a widget-tree node since
            // `children()` forwards through it), so confined subtree lookups resolve.
            crate::widget_async::inject_splash_ui_handle(cx, self.vm_id, self.uid);
            cx.widget_tree_mark_dirty(self.uid);
        }
        self.arm_live_pumps(cx, preserve);
    }

    /// FORK PORT: the live-data / animation bookkeeping after an evaluation.
    /// A body that binds async live data (`sys.weather`, ...) evaluates
    /// against "—" placeholders while its fetches are in flight; arm the
    /// per-frame pump so `handle_event` can re-evaluate it once they land.
    /// `fn tick()` bodies update themselves in place at 1 Hz and must never
    /// be rebuilt underneath, so they get the timer instead of the pump.
    fn arm_live_pumps(&mut self, cx: &mut Cx, preserve: bool) {
        let (has_tick, animating) = {
            let b = self.body.as_ref();
            let is_tick = b.contains("fn tick(") || b.contains("fn tick (");
            (
                is_tick,
                b.contains("draw_pass.time")
                    || b.contains("WeatherIcon")
                    || b.contains("sys.simsecs")
                    || (binds_live_data(b) && !is_tick),
            )
        };
        if !preserve {
            cx.stop_timer(self.tick_timer);
            self.tick_timer = Timer::default();
            if has_tick {
                self.tick_timer = cx.start_interval(1.0);
            }
        }
        self.animating = animating;
        self.anim_next_frame = if animating { cx.new_next_frame() } else { NextFrame::default() };
        // The epoch AT this eval, so the pump only re-evaluates when a LATER
        // fetch completes: an eval only reads cached data or fires pending
        // fetches, it never bumps the epoch, so this settles and cannot loop.
        self.last_data_epoch = live_data_epoch(cx);
    }

    /// FORK PORT: the `fn tick()` timer and the per-frame live-data pump.
    fn handle_live_pumps(&mut self, cx: &mut Cx, event: &Event) {
        if self.tick_timer.is_event(event).is_some() {
            self.call_script_fn(cx, id!(tick), &[]);
            self.view.redraw(cx);
        }
        if self.animating && self.anim_next_frame.is_event(event).is_some() {
            let epoch = live_data_epoch(cx);
            let sim_tick = crate::splash_agent::sim_clock_secs() as u64;
            let (sim_due, is_tick_card, needs_frame_anim, binds_live) = {
                let b = self.body.as_ref();
                (
                    sim_tick != self.last_sim_tick && b.contains("sys.simsecs"),
                    b.contains("fn tick(") || b.contains("fn tick ("),
                    b.contains("draw_pass.time") || b.contains("WeatherIcon"),
                    binds_live_data(b),
                )
            };
            if (epoch != self.last_data_epoch && binds_live && !is_tick_card) || sim_due {
                self.last_sim_tick = sim_tick;
                // Full re-evaluation into a fresh view: the body's `sys.*`
                // calls now read the fetch cache instead of placeholders.
                self.eval_styled_body(cx, false);
                cx.redraw_all();
            } else if needs_frame_anim {
                self.view.redraw(cx);
            }
            if self.animating {
                self.anim_next_frame = cx.new_next_frame();
            }
        }
    }

    /// Tears down this Splash's isolate (if any), returning it to the empty
    /// state a freshly-created Splash has. The isolate-minted view holds refs
    /// into the isolate heap, so it is REPLACED with a fresh empty view built
    /// in the main VM BEFORE the isolate is reclaimed; the reclamation then
    /// stops the isolate's timers and drops its storage-jail binding. A later
    /// non-empty `set_text` allocates a fresh isolate as usual.
    fn stop(&mut self, cx: &mut Cx) {
        if self.vm_id == MAIN_SPLASH_VM_ID {
            return; // nothing running
        }
        // The host's walk stays (`Splash{height: Fit}` in a scroll view): the
        // next body's view takes it from here, and a blank default would make
        // it Fill, the scroll view's height, so nothing past it could scroll.
        let walk = self.view.walk;
        self.view = cx.with_vm(|vm| View::script_from_value(vm, NIL.into()));
        self.view.walk = walk;
        self.body_id = None;
        cx.stop_timer(self.tick_timer);
        self.tick_timer = Timer::default();
        self.animating = false;
        self.anim_next_frame = NextFrame::default();
        self.startup_timers.clear();
        self.body_modules.clear();
        crate::widget_async::mark_splash_isolate_dead(self.vm_id);
        self.vm_id = MAIN_SPLASH_VM_ID;
        // Reclaim now (Cx is in hand and nothing runs in the isolate) so the
        // timers stop immediately rather than lingering to the next pump.
        crate::widget_async::gc_dead_splash_isolates(cx);
        cx.widget_tree_mark_dirty(self.uid);
    }
}

/// The script timers whose callbacks live in the isolate heap `heap_key`.
fn isolate_timer_ids(cx: &Cx, heap_key: usize) -> Vec<LiveId> {
    cx.script_data
        .timers
        .timers
        .iter()
        .filter(|t| t.callback.heap_key() == heap_key)
        .map(|t| t.id)
        .collect()
}

/// Stops and drops the script timers with these ids.
fn stop_script_timers(cx: &mut Cx, ids: &[LiveId]) {
    if ids.is_empty() {
        return;
    }
    let stale: Vec<_> = cx
        .script_data
        .timers
        .timers
        .iter()
        .filter(|t| ids.contains(&t.id))
        .map(|t| (t.id, t.timer))
        .collect();
    for (id, timer) in stale {
        cx.stop_timer(timer);
        cx.script_data.timers.timers.retain(|t| t.id != id);
    }
}

/// Sets the memory cap of an isolate that already runs. Whatever the host still has to
/// register on it lazily is registered first, as the host's: under an armed cap a lazy
/// registration is charged to the app like the app's own code (`ScriptVm::expand_all_lazy`).
fn set_running_isolate_cap(vm: &mut ScriptVm, bytes: Option<usize>) {
    if bytes.is_some() {
        vm.expand_all_lazy();
    }
    vm.bx.heap.set_max_heap_bytes(bytes);
}

/// The entries of the isolate's `mod` namespace.
fn module_keys(vm: &mut ScriptVm) -> Vec<LiveId> {
    let modules = vm.modules();
    vm.heap().map_entries(modules).into_iter().filter_map(|e| e.key.as_id()).collect()
}

/// The current values of these `mod` entries. Objects are rooted so a
/// collection during the body's re-run cannot free one only the snapshot
/// still refers to.
fn snapshot_modules(
    vm: &mut ScriptVm,
    keys: &[LiveId],
) -> Vec<(LiveId, ScriptValue, Option<ScriptObjectRef>)> {
    let modules = vm.modules();
    keys.iter()
        .map(|key| {
            let value = vm.value(modules, *key);
            let root = value.as_object().map(|obj| vm.new_object_ref(obj));
            (*key, value, root)
        })
        .collect()
}

fn restore_modules(vm: &mut ScriptVm, saved: Vec<(LiveId, ScriptValue, Option<ScriptObjectRef>)>) {
    let modules = vm.modules();
    for (key, value, _root) in saved {
        vm.set_value_def(modules, key, value);
    }
}

/// Evaluates a Splash body in a throwaway isolate — the same prelude prefix,
/// instruction limit, and network gating the `Splash` widget itself uses — and
/// returns the formatted script errors, freeing the isolate afterwards. An
/// empty result means the body parses and its root expression evaluates to a
/// widget tree; runtime errors inside handlers can of course still occur later.
///
/// This is the widget's `eval_body` as a checked dry run: hosts that install
/// script source from outside (downloads, AI generation, user input) can
/// validate it — with real errors to show or feed back — before committing it
/// to a live `Splash`, whose own eval silently keeps the old view on failure.
///
/// Caveats (identical to installing the same source in a real `Splash`, so
/// validation adds no NEW exposure): the instruction limit bounds compute but
/// not heap growth, so a hostile script can still allocate aggressively within
/// its instruction limit; and top-level side effects (e.g. `start_interval`) run and live
/// until the marked-dead isolate is reclaimed by `gc_dead_splash_isolates`.
pub fn validate_splash_body(cx: &mut Cx, body: &str, allow_net: bool) -> Vec<String> {
    validate_splash_body_with_io(cx, body, allow_net, false)
}

/// Validate untrusted source with all external I/O confined to the host bridge.
///
/// The throwaway isolate has a fresh, empty filesystem jail and no host
/// identity. Its files and queued bridge requests are discarded on completion.
pub fn validate_splash_body_with_host_io(cx: &mut Cx, body: &str) -> Vec<String> {
    validate_splash_body_with_io(cx, body, false, true)
}

fn validate_splash_body_with_io(cx: &mut Cx, body: &str, allow_net: bool, host_io_only: bool) -> Vec<String> {
    let vm_id = cx.alloc_splash_vm_with_io(allow_net, host_io_only);
    // Boot-time storage checks see a fresh jail; validation never opens the
    // app's retained files. Only an exclusively created directory is owned.
    let scratch = ValidationScratch::new(vm_id);
    #[cfg(test)]
    LAST_VALIDATION_JAIL.with_borrow_mut(|jail| *jail = scratch.as_ref().map(|scratch| scratch.0.clone()));
    let heap_key = cx.with_script_vm_id(vm_id, |vm| vm.heap_key());
    if let Some(scratch) = &scratch {
        crate::splash_storage::set_root_for_heap(heap_key, Some(scratch.0.clone()));
    }
    let prefix = splash_prefix(allow_net);
    let code = format!("{}{}", prefix, body);
    let script_mod = ScriptMod::new("", &format!("splash-validate#{}", vm_id.0), "splash:validating", 0, 0, "", &[]);
    let mut errors_out = vec!["the script crashed its isolate during validation".to_string()];
    crate::widget_async::contain_isolate_panic("validation eval", || {
    errors_out = cx.with_script_vm_id(vm_id, |vm| {
        // Capture instead of logging: mid-eval errors otherwise go straight to
        // the error log (see `ScriptVm::take_errors`) and can't be returned.
        vm.capture_errors();
        let value = vm.with_instruction_limit(SPLASH_EVAL_INSTRUCTION_LIMIT as u64, |vm| {
            vm.eval_with_append_source(script_mod, &code, NIL.into())
        });
        let mut errors = vm.take_errors();
        if errors.is_empty() {
            if value.is_err() {
                errors.push("script evaluated to an error".to_string());
            } else if value.as_object().is_none() {
                errors.push(
                    "script has no root widget (e.g. View{...}) as its final expression"
                        .to_string(),
                );
            }
        }
        errors
    });
    });
    crate::widget_async::mark_splash_isolate_dead(vm_id);
    // Reclaim NOW (stops the isolate's top-level timers and drops its sandbox
    // root binding) so nothing can re-create the scratch dir after we remove
    // it; then delete last, and it stays deleted.
    crate::widget_async::gc_dead_splash_isolates(cx);
    drop(scratch);
    errors_out
}

/// A validation-only jail; a collision never opens or deletes an existing path.
struct ValidationScratch(std::path::PathBuf);

#[cfg(test)]
thread_local! {
    /// The jail of this thread's last validation, so tests can check that it's gone.
    static LAST_VALIDATION_JAIL: std::cell::RefCell<Option<std::path::PathBuf>> = const { std::cell::RefCell::new(None) };
}

impl ValidationScratch {
    fn new(vm_id: SplashVmId) -> Option<Self> {
        // The web has no temp directory, so validation runs there without a jail.
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        // Unique within this process, and hard to guess from outside it.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let salt = {
            use std::hash::{BuildHasher, Hasher};
            std::collections::hash_map::RandomState::new().build_hasher().finish()
        };
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        for attempt in 0..16 {
            let path = std::env::temp_dir().join(format!(
                "splash_validate_{}_{}_{count}_{salt:x}_{attempt}", std::process::id(), vm_id.0,
            ));
            match builder.create(&path) {
                Ok(()) => return Some(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return None,
            }
        }
        None
    }
}

impl Drop for ValidationScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl WidgetNode for Splash {
    fn widget_uid(&self) -> WidgetUid {
        self.uid
    }

    fn walk(&mut self, cx: &mut Cx) -> Walk {
        self.view.walk(cx)
    }

    fn area(&self) -> Area {
        self.view.area()
    }

    fn redraw(&mut self, cx: &mut Cx) {
        self.view.redraw(cx);
    }

    fn children(&self, visit: &mut dyn FnMut(LiveId, WidgetRef)) {
        self.view.children(visit);
    }

    fn cancel_children_impl(&self, visit: &mut dyn FnMut(LiveId, WidgetRef)) -> bool {
        self.view.visit_cancel(visit)
    }
}

impl Drop for Splash {
    fn drop(&mut self) {
        // A Splash owns an isolate script VM. `Drop` has no `Cx`, so it can't free
        // the VM here; it just marks the id for reclamation. The isolate is torn
        // down later by `gc_dead_splash_isolates` (on the next isolate alloc, async
        // pump, or Splash event) while a `Cx` is available and nothing runs in it.
        crate::widget_async::mark_splash_isolate_dead(self.vm_id);
    }
}

impl Widget for Splash {
    fn semantics(&self, cx: &Cx, node: &mut a11y_tree::Node) {
        let _ = cx;
        node.role = a11y_tree::Role::Generic;
    }

    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        if self.allow_net {
            if let Event::NetworkResponses(responses) = event {
                crate::widget_async::handle_splash_network_responses(cx, self.vm_id, responses);
            }
        }
        if self.vm_id != MAIN_SPLASH_VM_ID {
            self.handle_live_pumps(cx, event);
        }
        if self.host_io_only && matches!(event, Event::TextCopy(_) | Event::TextCut(_)) {
            return;
        }
        if self.host_io_only {
            crate::widget_async::with_isolate(cx, self.vm_id, |cx| {
                self.view.handle_event(cx, event, scope);
            });
        } else {
            self.view.handle_event(cx, event, scope);
        }
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        if self.vm_id != MAIN_SPLASH_VM_ID && self.needs_restyle() {
            self.restyle_theme(cx);
        }
        if self.style_pending && self.vm_id!=MAIN_SPLASH_VM_ID && !self.host_io_only {self.eval_styled_body(cx,true);}
        // A live edit: the isolate registers its UI again (its reload pass, on this first entry)
        // and the body runs again on it, as a restyle runs it, so the edited widgets draw.
        if self.vm_id != MAIN_SPLASH_VM_ID && self.reloaded_at != cx.reload_generation {
            self.eval_styled_body(cx, true);
        }
        //let tree = self.view.widget_tree();
        //cx.with_vm(|vm| {
        //    log!("{}", tree.display(vm.heap()));
        //});
        // One script's fields are one group: an app's, or a host's sheet over it.
        self.view.nav_group = true;
        if self.host_io_only {
            crate::widget_async::with_isolate(cx, self.vm_id, |cx| {
                self.view.draw_walk(cx, scope, walk)
            })
        } else {
            self.view.draw_walk(cx, scope, walk)
        }
    }

    fn text(&self) -> String {
        self.body.as_ref().to_string()
    }

    fn set_text(&mut self, cx: &mut Cx, v: &str) {
        if self.body.as_ref() != v {
            self.body.set(v);
            // Empty body = tear down the app: reclaim its isolate (stopping its
            // timers and dropping its storage jail) rather than leaving it
            // running behind a blank view. A reused Splash (e.g. a live-preview
            // widget) that goes back to empty must not leak its old isolate.
            if v.is_empty() {
                self.stop(cx);
            } else {
                self.eval_body(cx);
            }
            self.redraw(cx);
        }
    }
}

impl Splash {
    /// Calls a top-level `fn` defined in this Splash's script body, if the script
    /// defines one by that name. Runs inside the isolate under the standard
    /// instruction limit. Returns whether the fn was found: hosts
    /// broadcasting optional hooks (e.g. size changes) can ignore it, while
    /// callers expecting the fn to exist can log a missing-hook diagnostic
    /// (distinguishing "script has no hook" from a typo'd name).
    pub fn call_script_fn(&mut self, cx: &mut Cx, name: LiveId, args: &[ScriptValue]) -> bool {
        let Some(scope) = self.body_scope(cx) else {
            return false;
        };
        let mut called = false;
        crate::widget_async::contain_isolate_panic("script hook call", || {
        called = cx.with_script_vm_id(self.vm_id, |vm| {
            // NoTrap: this is an existence probe for an OPTIONAL hook. A
            // trapping lookup queues a NotFound into the error log even though
            // the miss is handled right here — every host broadcast (e.g.
            // on_app_resize) then spams "variable <raw id> not found" for
            // every script that simply doesn't define the hook.
            let fnval = vm.heap().scope_value(scope, name, NoTrap);
            if fnval.is_nil() || fnval.is_err() {
                return false;
            }
            vm.with_instruction_limit(WIDGET_SCRIPT_INSTRUCTION_LIMIT as u64, |vm| {
                vm.call(fnval, args);
            });
            crate::splash_policy::charge(vm.heap_key(), vm.last_limit_consumed());
            true
        });
        });
        called
    }

    /// Like [`Self::call_script_fn`], for a hook with an answer: what it returned,
    /// as JSON of at most `max_bytes`. None when the script has no such fn, or
    /// answered nothing. Used for what a host reads on demand (a window's rows in
    /// the menu bar).
    pub fn ask_script_fn(&mut self, cx: &mut Cx, name: LiveId, args: &[ScriptValue], max_bytes: usize) -> Option<String> {
        let scope = self.body_scope(cx)?;
        let mut answer = None;
        crate::widget_async::contain_isolate_panic("script hook call", || {
        answer = cx.with_script_vm_id(self.vm_id, |vm| {
            let heap_key = vm.bx.heap.heap_key();
            if !crate::splash_policy::may_run(heap_key) {
                return None;
            }
            let fnval = vm.bx.heap.scope_value(scope, name, NoTrap);
            if fnval.is_nil() || fnval.is_err() {
                return None;
            }
            let value = vm.with_instruction_limit(WIDGET_SCRIPT_INSTRUCTION_LIMIT as u64, |vm| vm.call(fnval, args));
            crate::splash_policy::charge(heap_key, vm.last_limit_consumed());
            if value.is_nil() || value.is_err() {
                return None;
            }
            vm.bx.heap.to_json_string_bounded(value, max_bytes)
        });
        });
        answer
    }

    /// Like [`Self::call_script_fn`], but with string arguments — those are
    /// heap values, so they must be minted inside this isolate's own heap
    /// right before the call (a cross-heap ScriptValue would resolve in the
    /// wrong arena). Used for host->script deliveries like IPC messages.
    pub fn call_script_fn_with_strings(&mut self, cx: &mut Cx, name: LiveId, args: &[&str]) -> bool {
        let Some(scope) = self.body_scope(cx) else {
            return false;
        };
        let mut called = false;
        crate::widget_async::contain_isolate_panic("script hook call", || {
        called = cx.with_script_vm_id(self.vm_id, |vm| {
            let fnval = vm.heap().scope_value(scope, name, NoTrap);
            if fnval.is_nil() || fnval.is_err() {
                return false;
            }
            let vals: Vec<ScriptValue> = args
                .iter()
                .map(|s| vm.new_string_with(|_vm, out| out.push_str(s)))
                .collect();
            vm.with_instruction_limit(WIDGET_SCRIPT_INSTRUCTION_LIMIT as u64, |vm| {
                vm.call(fnval, &vals);
            });
            crate::splash_policy::charge(vm.heap_key(), vm.last_limit_consumed());
            true
        });
        });
        called
    }

    /// Require all external I/O to go through `host.request`.
    ///
    /// Call before `set_text`. This host-owned restriction cannot be disabled
    /// after selection, including by nested Splash widgets or `allow_net: true`.
    /// Raw sockets, HTTP, listeners, browser widgets, resource path/URL loading,
    /// media sources, clipboard copying, and drag export are unavailable.
    pub fn set_host_io_only(&mut self, enabled: bool) {
        assert!(self.vm_id == MAIN_SPLASH_VM_ID, "set_host_io_only must precede set_text");
        self.host_io_only |= enabled;
    }

    /// Sets whether this Splash's isolate gets the networking runtime. Must be
    /// called before the body is first evaluated (i.e. before `set_text`) — the
    /// VM is allocated with or without network on that first eval and isn't
    /// re-allocated afterwards.
    pub fn set_allow_net(&mut self, allow: bool) {
        self.allow_net = allow;
    }

    /// Assigns this app's private storage directory — the root its jailed
    /// `fs` module resolves against. Takes effect immediately when the
    /// isolate is live, and on the next eval otherwise; call BEFORE set_text
    /// so top-level `fs.read` boot loads see it.
    pub fn set_sandbox_dir(&mut self, cx: &mut Cx, dir: Option<std::path::PathBuf>) {
        self.sandbox_dir = dir.clone();
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            crate::splash_storage::set_root_for_heap(heap_key, dir);
        }
    }

    /// Assigns the host-trusted identity for this app's `host.request` calls.
    /// Call BEFORE set_text so boot-time requests already carry it; takes
    /// effect immediately when the isolate is live.
    pub fn set_host_tag(&mut self, cx: &mut Cx, tag: Option<String>) {
        self.host_tag = tag.clone();
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            crate::splash_host::set_tag_for_heap(heap_key, tag);
        }
    }

    /// Replaces the capability list `host.capabilities()` reports to this
    /// app. Informational (the host still decides every request); push it
    /// again whenever grants change so the script's UI can adapt.
    pub fn set_host_caps(&mut self, cx: &mut Cx, caps: Vec<String>) {
        self.host_caps = caps.clone();
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            crate::splash_host::set_caps_for_heap(heap_key, caps);
        }
    }

    /// Raises this app's whole-jail storage cap (None = the default). Takes
    /// effect immediately; a lowered cap refuses further growth rather than
    /// deleting anything the app already wrote.
    pub fn set_storage_quota(&mut self, cx: &mut Cx, total_bytes: Option<u64>) {
        self.storage_quota = total_bytes;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            crate::splash_storage::set_quota_for_heap(heap_key, total_bytes);
        }
    }

    /// Caps this isolate's retained script heap. Applied now when the isolate
    /// exists, and on every evaluation. None removes the cap.
    ///
    /// The cap is the app's allowance: the library the host registers on the
    /// isolate is left out of it. When the host registers that library again
    /// (a theme change, a live edit), the app's body runs again with room for
    /// as much again as the app holds, at most the cap again, and the app is
    /// held to the cap from the end of that run. An app so far over its cap
    /// that the library cannot be registered again is stopped, and
    /// `last_errors` says so.
    ///
    /// The cap bounds what an app allocates, not everything it can keep
    /// alive. An app that holds on to registrations the host has replaced is
    /// charged for them from the next collection, and can stand up to about
    /// one registration of the library over its cap, whatever the cap,
    /// before the next registration finds no room and the app is stopped.
    /// Over its cap by less than that, it is not stopped: it runs nothing
    /// but the body runs the host asks for, and keeps what it holds.
    pub fn set_memory_bytes(&mut self, cx: &mut Cx, bytes: Option<usize>) {
        self.memory_bytes = bytes;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            cx.with_script_vm_id(self.vm_id, |vm| set_running_isolate_cap(vm, bytes));
        }
    }

    /// Require the host's per-app device consent before legacy camera/location
    /// widgets or host methods act. Call before set_text, like set_policy.
    pub fn set_device_consent(&mut self, cx: &mut Cx, required: bool) {
        self.device_consent = required;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.bx.heap.heap_key());
            crate::splash_policy::set_device_consent_for_heap(heap_key, required);
        }
    }

    /// FORK PORT. Puts this isolate under an ENFORCED policy (ADR 0002):
    /// files stay in its jail, and the runtime's own reads of the person's
    /// data and devices (location, saved lists, the camera, `agent.notify`)
    /// need their grants. `hosts`, `instruction_budget` and the capabilities
    /// are what the app declares: since the ruling of 8 October 2026 none of
    /// them limits its network paths, its `host.request` calls or what it
    /// runs ([`crate::splash_policy`]). Call before set_text. Pass `None`
    /// hosts to return to the unenforced behaviour.
    pub fn set_policy(&mut self, cx: &mut Cx, hosts: Option<Vec<String>>, instruction_budget: Option<u64>) {
        self.policy_hosts = hosts;
        self.instruction_budget = instruction_budget;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            self.apply_policy(heap_key);
        }
    }

    /// FORK PORT. How long each entry into this app's script (its body's
    /// evaluation, a handler, a render) may run before it is stopped with
    /// `script time budget exceeded`. None = Makepad's default, which on this
    /// line is no clock (upstream runs isolates without an implicit budget;
    /// the per-evaluation instruction cap still ends a runaway). Call before
    /// set_text so the body's evaluation gets it; applies from the next entry
    /// when the isolate is live.
    pub fn set_time_budget(&mut self, cx: &mut Cx, budget: Option<std::time::Duration>) {
        self.time_budget = budget;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            cx.set_splash_vm_time_budget(self.vm_id, budget);
        }
    }

    /// FORK PORT. Instructions this isolate has run under its budget so far.
    pub fn instructions_used(&mut self, cx: &mut Cx) -> u64 {
        if self.vm_id == MAIN_SPLASH_VM_ID {
            return 0;
        }
        let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
        crate::splash_policy::instructions_used(heap_key)
    }

    /// Push the policy fields onto the live isolate.
    fn apply_policy(&self, heap_key: usize) {
        if let Some(hosts) = &self.policy_hosts {
            crate::splash_policy::set_policy_for_heap(heap_key, self.host_caps.clone(), hosts.clone(), self.instruction_budget);
        }
    }

    /// Marks whether this isolate's surface may raise user prompts; see
    /// `SplashHostRequest::may_prompt`. Defaults true.
    pub fn set_host_prompts(&mut self, cx: &mut Cx, may_prompt: bool) {
        self.host_prompts = may_prompt;
        if self.vm_id != MAIN_SPLASH_VM_ID {
            let heap_key = cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key());
            crate::splash_host::set_prompts_for_heap(heap_key, may_prompt);
        }
    }

    /// This Splash's live isolate heap identity (None while stopped) — the
    /// same key `SplashHostRequest::heap_key` carries, so hosts can relate a
    /// request to a specific widget (e.g. to skip an IPC sender's own isolate
    /// when fanning a message out).
    pub fn isolate_heap_key(&mut self, cx: &mut Cx) -> Option<usize> {
        if self.vm_id == MAIN_SPLASH_VM_ID {
            return None;
        }
        Some(cx.with_script_vm_id(self.vm_id, |vm| vm.heap_key()))
    }

    /// Opens `url` as a click on one of this script's own links would, through
    /// the same checks, so a host's row for one of its links (a Mac's menu bar
    /// Open in Browser) reaches no page the link itself couldn't.
    pub fn open_page(&mut self, cx: &mut Cx, url: &str) {
        if let Some(heap) = self.isolate_heap_key(cx) {
            crate::link_label::open_external(cx, heap, url, OpenUrlInPlace::No);
        }
    }

    /// Sets (or replaces) a global visible to this Splash's script, like the
    /// injected `ui` handle. Useful for handing scripts host-provided context
    /// (configuration, sizes, capabilities) without re-evaluating the body.
    pub fn set_script_global(&mut self, cx: &mut Cx, key: LiveId, value: ScriptValue) {
        if self.vm_id == MAIN_SPLASH_VM_ID {
            return;
        }
        cx.with_script_vm_id(self.vm_id, |vm| {
            vm.set_injected_global(key, value);
        });
    }

    /// The scope object holding this Splash body's top-level definitions, via
    /// the body id cached at eval time (with a pointer-identity fallback for
    /// robustness).
    /// The scope the script's top-level names live in: the one its body
    /// ended in, since a `let`/`fn` that shadows a prelude name opens a
    /// child scope the module scope cannot see into.
    fn body_scope(&mut self, cx: &mut Cx) -> Option<ScriptObject> {
        if self.vm_id == MAIN_SPLASH_VM_ID {
            return None;
        }
        let body_key = self.body_key();
        let body_id = self.body_id;
        cx.with_script_vm_id(self.vm_id, |vm| {
            if let Some(scope) = body_id.and_then(|i| vm.body_end_scope(i)) {
                return Some(scope);
            }
            vm.body_by_module_path(&body_key).and_then(|i| vm.body_end_scope(i))
        })
    }
}

impl SplashRef {
    pub fn set_text(&self, cx: &mut Cx, v: &str) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_text(cx, v);
        }
    }

    /// Re-evaluate a host-generated body in its live isolate, keeping the
    /// body's state the way a style reapply does. An empty body, or a Splash
    /// with no isolate yet, goes through `set_text`.
    pub fn reapply_text(&self, cx: &mut Cx, body: &str) {
        if let Some(mut inner) = self.borrow_mut() {
            if inner.vm_id == MAIN_SPLASH_VM_ID || body.is_empty() {
                inner.set_text(cx, body);
            } else if inner.body.as_ref() != body {
                inner.body.set(body);
                inner.eval_styled_body(cx, true);
                inner.redraw(cx);
            }
        }
    }

    /// See [`Splash::set_memory_bytes`].
    pub fn set_memory_bytes(&self, cx: &mut Cx, bytes: Option<usize>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_memory_bytes(cx, bytes);
        }
    }

    /// See [`Splash::set_policy`].
    pub fn set_policy(&self, cx: &mut Cx, hosts: Option<Vec<String>>, instruction_budget: Option<u64>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_policy(cx, hosts, instruction_budget);
        }
    }

    /// See [`Splash::set_time_budget`].
    pub fn set_time_budget(&self, cx: &mut Cx, budget: Option<std::time::Duration>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_time_budget(cx, budget);
        }
    }

    /// See [`Splash::instructions_used`].
    pub fn instructions_used(&self, cx: &mut Cx) -> u64 {
        self.borrow_mut().map(|mut inner| inner.instructions_used(cx)).unwrap_or(0)
    }

    /// What the last evaluation of the body reported (empty: it evaluated to a view).
    pub fn last_errors(&self) -> Vec<String> {
        self.borrow().map(|inner| inner.last_errors.clone()).unwrap_or_default()
    }

    /// See [`Splash::set_theme`].
    pub fn set_theme(&self, cx: &mut Cx, theme: Option<SplashTheme>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_theme(cx, theme);
        }
    }

    /// See [`Splash::set_sandbox_dir`].
    pub fn set_sandbox_dir(&self, cx: &mut Cx, dir: Option<std::path::PathBuf>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_sandbox_dir(cx, dir);
        }
    }

    /// See [`Splash::set_host_tag`].
    pub fn set_host_tag(&self, cx: &mut Cx, tag: Option<String>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_host_tag(cx, tag);
        }
    }

    /// See [`Splash::set_host_caps`].
    pub fn set_host_caps(&self, cx: &mut Cx, caps: Vec<String>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_host_caps(cx, caps);
        }
    }

    /// See [`Splash::set_storage_quota`].
    pub fn set_storage_quota(&self, cx: &mut Cx, total_bytes: Option<u64>) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_storage_quota(cx, total_bytes);
        }
    }

    /// See [`Splash::set_host_prompts`].
    pub fn set_host_prompts(&self, cx: &mut Cx, may_prompt: bool) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_host_prompts(cx, may_prompt);
        }
    }

    /// See [`Splash::set_device_consent`].
    pub fn set_device_consent(&self, cx: &mut Cx, required: bool) {
        if let Some(mut inner) = self.borrow_mut() { inner.set_device_consent(cx, required); }
    }

    /// See [`Splash::isolate_heap_key`].
    pub fn isolate_heap_key(&self, cx: &mut Cx) -> Option<usize> {
        if let Some(mut inner) = self.borrow_mut() {
            inner.isolate_heap_key(cx)
        } else {
            None
        }
    }

    /// See [`Splash::open_page`].
    pub fn open_page(&self, cx: &mut Cx, url: &str) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.open_page(cx, url);
        }
    }

    /// See [`Splash::call_script_fn`].
    pub fn call_script_fn(&self, cx: &mut Cx, name: LiveId, args: &[ScriptValue]) -> bool {
        if let Some(mut inner) = self.borrow_mut() {
            inner.call_script_fn(cx, name, args)
        } else {
            false
        }
    }

    /// See [`Splash::ask_script_fn`].
    pub fn ask_script_fn(&self, cx: &mut Cx, name: LiveId, args: &[ScriptValue], max_bytes: usize) -> Option<String> {
        self.borrow_mut()?.ask_script_fn(cx, name, args, max_bytes)
    }

    /// See [`Splash::call_script_fn_with_strings`].
    pub fn call_script_fn_with_strings(&self, cx: &mut Cx, name: LiveId, args: &[&str]) -> bool {
        if let Some(mut inner) = self.borrow_mut() {
            inner.call_script_fn_with_strings(cx, name, args)
        } else {
            false
        }
    }

    /// See [`Splash::set_script_global`].
    pub fn set_script_global(&self, cx: &mut Cx, key: LiveId, value: ScriptValue) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.set_script_global(cx, key, value);
        }
    }
}

#[cfg(test)]
mod style_tests {
    use super::*;
    use crate::desktop_style::{self, DesktopStyle, StyleSheet};
    #[test]
    fn embedded_splash_restyles_its_isolate_without_replacing_edits() {
        let mut cx=Cx::new(Box::new(|_,_|{}));
        let mut splash=cx.with_vm(|vm| {
            crate::script_mod(vm);
            let value=vm.eval(makepad_script::script! {use mod.widgets.* Splash{}});
            Splash::script_from_value(vm,value)
        });
        splash.set_text(&mut cx,"field := TextInput{text: \"original\"}");
        let field=splash.view.children.iter().find(|(id,_)|*id==id!(field)).unwrap().1.clone();
        let uid=field.widget_uid();
        field.clone().set_text(&mut cx,"edited document");
        cx.with_vm(|vm| {
            desktop_style::install(vm,StyleSheet::load(DesktopStyle::Macos.sheet(true)));
            let source=splash.script_source();
            splash.script_apply(vm,&Apply::ScriptReapply,&mut Scope::empty(),source.into());
        });
        splash.eval_styled_body(&mut cx,true);
        let field=splash.view.children.iter().find(|(id,_)|*id==id!(field)).unwrap().1.clone();
        assert_eq!(field.widget_uid(),uid);
        assert_eq!(field.text(),"edited document");
        cx.with_script_vm_id(splash.vm_id,|vm| {
            let theme=vm.module(id!(theme));
            assert_eq!(vm.value(theme,id!(color_bg_app)).as_color(),Some(0x28282aff));
        });
        splash.stop(&mut cx);
    }

    fn new_splash(cx: &mut Cx) -> Splash {
        cx.with_vm(|vm| {
            crate::script_mod(vm);
            let value = vm.eval(makepad_script::script! {use mod.widgets.* Splash{}});
            Splash::script_from_value(vm, value)
        })
    }

    /// What a host does on a style change: install the sheet, reapply the
    /// Splash (which notices the new sheet), then let it restyle its isolate.
    fn restyle(cx: &mut Cx, splash: &mut Splash, style: DesktopStyle, dark: bool) {
        cx.with_vm(|vm| {
            desktop_style::install(vm, StyleSheet::load(style.sheet(dark)));
            let source = splash.script_source();
            splash.script_apply(vm, &Apply::ScriptReapply, &mut Scope::empty(), source.into());
        });
        splash.eval_styled_body(cx, true);
    }

    /// A sheet's theme half loads its fonts through `crate_resource`, and an
    /// isolate is stripped of the resource loader before its body first runs.
    /// Without the loader the font member is left without a file and the
    /// isolate's text falls through to the next member of the family.
    #[test]
    fn a_restyle_loads_the_fonts_its_sheet_names_and_leaves_the_body_no_loader() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_text(&mut cx, "label := Label{text: \"under a sheet\"}");
        restyle(&mut cx, &mut splash, DesktopStyle::Ios, false);
        cx.with_script_vm_id(splash.vm_id, |vm| {
            let theme = vm.module(id!(theme));
            let font = vm.value(theme, id!(font_regular)).as_object().unwrap();
            let family = vm.value(font, id!(font_family)).as_object().unwrap();
            let member = vm.value(family, id!(latin)).as_object().unwrap();
            let res = vm.value(member, id!(res));
            assert!(res.as_handle().is_some(), "the sheet's font member has no file: {:?}", res);
            let modules = vm.modules();
            assert!(vm.value(modules, id!(res)).is_nil(), "the body can reach the resource loader");
        });
        splash.stop(&mut cx);
    }

    #[test]
    fn style_reapply_does_not_stack_startup_timers() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_text(
            &mut cx,
            "mod.std.start_interval(60.0, || {})\nlabel := Label{text: \"tick\"}",
        );
        let heap = splash.isolate_heap_key(&mut cx).unwrap();
        let timers = |cx: &Cx| {
            cx.script_data
                .timers
                .timers
                .iter()
                .filter(|t| t.callback.heap_key() == heap)
                .count()
        };
        assert_eq!(timers(&cx), 1);
        assert_eq!(splash.startup_timers.len(), 1);
        restyle(&mut cx, &mut splash, DesktopStyle::Macos, true);
        assert_eq!(
            timers(&cx),
            1,
            "a style change re-arms the body's interval instead of stacking a second one"
        );
        restyle(&mut cx, &mut splash, DesktopStyle::Windows, false);
        assert_eq!(timers(&cx), 1);
        assert_eq!(splash.startup_timers.len(), 1);
        splash.stop(&mut cx);
        assert_eq!(timers(&cx), 0);
    }

    #[test]
    fn style_reapply_keeps_body_module_state() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_text(
            &mut cx,
            "mod.state = {count: 0}\nfn bump() { mod.state.count += 1 }\nlabel := Label{text: \"x\"}",
        );
        let count = |cx: &mut Cx, splash: &mut Splash| {
            cx.with_script_vm_id(splash.vm_id, |vm| {
                let state = vm.module(id!(state));
                vm.value(state, id!(count)).as_f64()
            })
        };
        assert!(splash.call_script_fn(&mut cx, id!(bump), &[]));
        assert_eq!(count(&mut cx, &mut splash), Some(1.0));
        assert!(splash.body_modules.contains(&id!(state)), "{:?}", splash.body_modules);
        restyle(&mut cx, &mut splash, DesktopStyle::Macos, true);
        assert_eq!(
            count(&mut cx, &mut splash),
            Some(1.0),
            "the body's `mod.state` must survive a style change, not restart at its literal"
        );
        // The re-run's redefined `fn` works against the restored state.
        assert!(splash.call_script_fn(&mut cx, id!(bump), &[]));
        assert_eq!(count(&mut cx, &mut splash), Some(2.0));
        splash.stop(&mut cx);
    }
}

#[cfg(test)]
mod host_io_validation_tests {
    use super::*;

    #[test]
    fn validation_scratch_is_removed_on_drop() {
        let scratch = ValidationScratch::new(MAIN_SPLASH_VM_ID).unwrap();
        let path = scratch.0.clone();
        std::fs::write(path.join("private.json"), "private").unwrap();
        assert!(path.join("private.json").exists());
        drop(scratch);
        assert!(!path.exists());
    }

    #[test]
    fn host_io_validation_blocks_resources_and_has_only_empty_storage() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        cx.with_vm(crate::script_mod);
        assert!(validate_splash_body_with_host_io(&mut cx, "Label{text: \"safe\"}").is_empty());
        assert!(!validate_splash_body_with_host_io(&mut cx, "let resource = http_resource(\"http://127.0.0.1:9/private\")").is_empty());
        assert!(!validate_splash_body_with_host_io(&mut cx, "let resource = file_resource(\"/private\")").is_empty());
        let source = r#"use mod.std.assert
            assert(!fs.exists("/items.json"))
            fs.write("/items.json", "validation only")
            assert(fs.read("/items.json") == "validation only")
            Label{text: "safe"}
        "#;
        let errors = validate_splash_body_with_host_io(&mut cx, source);
        assert!(errors.is_empty(), "{errors:?}");
        let errors = validate_splash_body_with_host_io(&mut cx, source);
        assert!(errors.is_empty(), "a second validation must have fresh storage: {errors:?}");
    }

    #[test]
    fn host_io_validation_removes_its_storage_and_host_requests() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        cx.with_vm(crate::script_mod);
        let source = r#"fs.write("/items.json", "validation only")
            mod.host.request("network.http", {url: "https://example.invalid/"}, fn(result) {})
            Label{text: "safe"}
        "#;
        let errors = validate_splash_body_with_host_io(&mut cx, source);
        assert!(errors.is_empty(), "{errors:?}");
        let jail = LAST_VALIDATION_JAIL.with_borrow_mut(Option::take).expect("validation had a jail");
        assert!(!jail.exists(), "validation left its jail behind");
        assert!(crate::splash_host::take_splash_host_requests().is_empty(), "validation leaked a host request");
    }
}

#[cfg(test)]
mod prefix_tests {
    /// The reported-line offsets match the prefix the UI domain makes.
    #[test]
    fn the_prefix_line_counts_match_the_domain_prefix() {
        assert_eq!(super::splash_prefix(false).matches('\n').count() as u32, super::SPLASH_PREFIX_LINES);
        assert_eq!(super::splash_prefix(true).matches('\n').count() as u32, super::SPLASH_NET_PREFIX_LINES);
    }
}

#[cfg(test)]
mod theme_tests {
    use super::*;
    use crate::splash_host::{splash_host_respond, take_splash_host_requests, SplashRespondOutcome};
    use crate::widget_async::{set_splash_theme, set_splash_theme_script, SplashThemeScript};

    fn host_script(title: &str) -> SplashThemeScript {
        SplashThemeScript {
            theme: format!("mod.theme.test_title = {title}"),
            widgets: String::new(),
        }
    }

    fn new_splash(cx: &mut Cx) -> Splash {
        cx.with_vm(|vm| {
            crate::script_mod(vm);
            let value = vm.eval(makepad_script::script! {use mod.widgets.* Splash{}});
            Splash::script_from_value(vm, value)
        })
    }

    fn module_value(cx: &mut Cx, splash: &Splash, module: LiveId, key: LiveId) -> ScriptValue {
        cx.with_script_vm_id(splash.vm_id, |vm| {
            let module = vm.module(module);
            vm.value(module, key)
        })
    }

    /// The isolate's `theme.test_title`, once its theme proves intact.
    fn theme_token(cx: &mut Cx, splash: &Splash) -> Option<u32> {
        assert!(module_value(cx, splash, id!(theme), id!(beveling)).as_f64().is_some(), "the host script lost the theme's own values");
        module_value(cx, splash, id!(theme), id!(test_title)).as_color()
    }

    /// The token as the body's own functions see it.
    fn seen_token(cx: &mut Cx, splash: &mut Splash) -> Option<u32> {
        assert!(splash.call_script_fn(cx, id!(record), &[]));
        module_value(cx, splash, id!(state), id!(seen)).as_color()
    }

    fn is_on_theme(cx: &mut Cx, splash: &Splash, theme: LiveId) -> bool {
        cx.with_script_vm_id(splash.vm_id, |vm| {
            let themes = vm.module(id!(themes));
            vm.value(themes, theme).as_object() == Some(vm.module(id!(theme)))
        })
    }

    fn timers(cx: &Cx, heap: usize) -> usize {
        cx.script_data.timers.timers.iter().filter(|t| t.callback.heap_key() == heap).count()
    }

    /// Restyles an isolate the host's change left stale, returning the script errors that raised.
    fn restyle(cx: &mut Cx, splash: &mut Splash) -> Vec<String> {
        assert!(splash.needs_restyle(), "the host's change must restyle the isolate");
        cx.with_script_vm_id(splash.vm_id, |vm| vm.capture_errors());
        splash.restyle_theme(cx);
        cx.with_script_vm_id(splash.vm_id, |vm| {
            let mut errors = vm.take_errors();
            // Every eval of a body raises this as the parser auto-closes the prefix's
            // open `View{`; outside a capture, Splash silences it.
            errors.retain(|error| !error.contains("pop_stack_value on empty stack"));
            errors
        })
    }

    const BODY: &str = "mod.state = {seen: nil, count: 0}\n\
        fn record() { mod.state.seen = theme.test_title; }\n\
        fn bump() { mod.state.count += 1 }\n\
        field := TextInput{text: \"original\"}\n\
        label := Label{text: \"x\" draw_text +: {color: theme.test_title}}";

    #[test]
    fn running_isolate_restyles_to_a_new_host_script() {
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_text(&mut cx, BODY);
        assert_eq!(theme_token(&mut cx, &splash), Some(0x112233ff));
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x112233ff));
        assert!(!splash.needs_restyle());

        assert!(splash.call_script_fn(&mut cx, id!(bump), &[]));
        let field = splash.view.children.iter().find(|(id, _)| *id == id!(field)).unwrap().1.clone();
        let uid = field.widget_uid();
        field.clone().set_text(&mut cx, "edited");

        set_splash_theme_script(host_script("#x445566"));
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert!(!splash.needs_restyle());
        assert_eq!(theme_token(&mut cx, &splash), Some(0x445566ff));
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x445566ff), "the body must run again on the new theme");
        assert_eq!(module_value(&mut cx, &splash, id!(state), id!(count)).as_f64(), Some(1.0), "`mod.state` must survive");
        let field = splash.view.children.iter().find(|(id, _)| *id == id!(field)).unwrap().1.clone();
        assert_eq!(field.widget_uid(), uid);
        assert_eq!(field.text(), "edited");
        splash.stop(&mut cx);
    }

    #[test]
    fn a_memory_cap_is_the_apps_allowance_through_theme_changes() {
        // Far less than the library the host registers on the isolate.
        const CAP: usize = 1 << 20;
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_text(&mut cx, BODY);
        assert_eq!(splash.last_errors, Vec::<String>::new());
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x112233ff));
        let accounts = |cx: &mut Cx, splash: &Splash| {
            cx.with_script_vm_id(splash.vm_id, |vm| {
                vm.gc();
                (vm.bx.heap.host_heap_bytes(), vm.bx.heap.accounted_heap_bytes())
            })
        };
        let (library, app) = accounts(&mut cx, &splash);
        assert!(library > 4 * CAP, "the library alone is over the cap: {library}");
        assert!(app < CAP / 4, "the app is charged for its own: {app}");

        let mut shares = Vec::new();
        for round in 0..6 {
            set_splash_theme(if round % 2 == 0 { SplashTheme::Dark } else { SplashTheme::Light });
            assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new(), "round {round}");
            assert_eq!(splash.last_errors, Vec::<String>::new(), "round {round}");
            assert_eq!(seen_token(&mut cx, &mut splash), Some(0x112233ff), "round {round}");
            let (library, app) = accounts(&mut cx, &splash);
            assert!(app < CAP / 4, "round {round}: the registration made again is not the app's: {app}");
            shares.push(library);
        }
        assert!(shares[5] <= shares[3] + shares[3] / 64, "what a theme change replaced stayed in the host's share: {library} then {shares:?}");

        // A second isolate on this thread declares its library lazily. Under a cap the
        // library is registered before the app's first statement all the same, and is
        // no more the app's than the first one's.
        let mut second = new_splash(&mut cx);
        second.set_memory_bytes(&mut cx, Some(CAP));
        second.set_text(&mut cx, BODY);
        assert_eq!(second.last_errors, Vec::<String>::new());
        let (library, app) = accounts(&mut cx, &second);
        assert!(library > 4 * CAP, "{library}");
        assert!(app < CAP / 4, "the app is charged for its own: {app}");
        second.stop(&mut cx);

        // An app found over a cap is told so, once, instead of running on allocations
        // that are refused without a word.
        splash.set_text(&mut cx, &format!("mod.hoard = []\nmod.hoard[40000] = 1\n{BODY}"));
        assert_eq!(splash.last_errors, Vec::<String>::new());
        splash.set_memory_bytes(&mut cx, Some(CAP / 16));
        splash.set_text(&mut cx, BODY);
        assert_eq!(splash.last_errors.len(), 1, "{:?}", splash.last_errors);
        assert!(splash.last_errors[0].contains("script heap allocation limit exceeded: "), "{:?}", splash.last_errors);
        assert!(splash.last_errors[0].contains(&format!("bytes retained, {} allowed", CAP / 16)), "{:?}", splash.last_errors);
        splash.stop(&mut cx);
    }

    /// An app that keeps arrays in `mod.state`, and whose state says which theme its body last
    /// ran on without the app being called: at its cap an app is refused the call.
    const KEEPING_BODY: &str = "try { mod.state.ran_on = theme.test_title }\n\
        mod.state = {ran_on: theme.test_title, kept: []}\n\
        fn keep(count) { let index = 0 while (index < count) { let kept = [] kept[63] = index mod.state.kept.push(kept) index += 1 } }\n\
        label := Label{text: \"x\" draw_text +: {color: theme.test_title}}";

    /// Hoards whenever its body runs again: `mod.state` is the last run's then, which a
    /// restyle keeps.
    const HOARDING_BODY: &str = "fn keep(count) { let index = 0 while (index < count) { let kept = [] kept[4095] = index mod.state.kept.push(kept) index += 1 } }\n\
        try { keep(100000) }\n\
        mod.state = {kept: []}\n\
        label := Label{text: \"x\"}";

    /// What the isolate's cap holds against its app, after a collection.
    fn charged(cx: &mut Cx, splash: &Splash) -> usize {
        cx.with_script_vm_id(splash.vm_id, |vm| {
            vm.gc();
            vm.bx.heap.accounted_heap_bytes()
        })
    }

    /// How many arrays the app keeps, read without running it.
    fn kept(cx: &mut Cx, splash: &Splash) -> usize {
        let kept = module_value(cx, splash, id!(state), id!(kept)).as_array().unwrap();
        cx.with_script_vm_id(splash.vm_id, |vm| vm.bx.heap.array_len(kept))
    }

    /// The app of [`KEEPING_BODY`] keeps arrays until it is charged `upto` bytes, less than
    /// two arrays short of it. Returns what one array is charged.
    fn keep_upto(cx: &mut Cx, splash: &mut Splash, upto: usize) -> usize {
        let (before, count) = (charged(cx, splash), kept(cx, splash));
        assert!(splash.call_script_fn(cx, id!(keep), &[ScriptValue::from_f64(8.0)]));
        assert_eq!(kept(cx, splash), count + 8);
        let one = (charged(cx, splash) - before) / 8;
        loop {
            let room = upto.saturating_sub(charged(cx, splash));
            if room < 2 * one {
                return one;
            }
            // Half of what fits: the array of arrays grows too.
            splash.call_script_fn(cx, id!(keep), &[ScriptValue::from_f64((room / one / 2).max(1) as f64)]);
        }
    }

    #[test]
    fn a_theme_change_is_not_charged_to_an_app_at_its_cap() {
        const CAP: usize = 1 << 20;
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        // Boxed: a body is named after its Splash's address.
        let mut splash = Box::new(new_splash(&mut cx));
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_text(&mut cx, KEEPING_BODY);
        assert_eq!(splash.last_errors, Vec::<String>::new());

        // The first theme change finds the app with room to spare, the later ones at its brim.
        keep_upto(&mut cx, &mut splash, CAP * 85 / 100);
        set_splash_theme_script(host_script("#x445566"));
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert_eq!(splash.last_errors, Vec::<String>::new());
        let one = keep_upto(&mut cx, &mut splash, CAP);
        let (brim, kept_at_brim) = (charged(&mut cx, &splash), kept(&mut cx, &splash));
        assert!(brim <= CAP && CAP - brim < 4 * one, "the app is at its cap of {CAP}, not over it: {brim}");

        for (round, (title, color)) in [("#x778899", 0x778899ff), ("#xaabbcc", 0xaabbccff), ("#xddeeff", 0xddeeffff)].into_iter().enumerate() {
            set_splash_theme(if round % 2 == 0 { SplashTheme::Dark } else { SplashTheme::Light });
            set_splash_theme_script(host_script(title));
            assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new(), "round {round}");
            assert_ne!(splash.vm_id, MAIN_SPLASH_VM_ID, "round {round}: the app was stopped: {:?}", splash.last_errors);
            assert_eq!(splash.last_errors, Vec::<String>::new(), "round {round}");
            assert_eq!(module_value(&mut cx, &splash, id!(state), id!(ran_on)).as_color(), Some(color), "round {round}: the body must run again on the new theme");
            assert_eq!(kept(&mut cx, &splash), kept_at_brim, "round {round}");
            // Refused its run for want of room, the body would keep the registration the host
            // replaced, and the app would be charged for that: megabytes, against the little
            // its own run leaves behind.
            let now = charged(&mut cx, &splash);
            assert!(now <= brim + CAP / 8, "round {round}: charged {brim} at its cap, {now} after the theme change");
        }
        splash.stop(&mut cx);
    }

    #[test]
    fn an_app_that_hoards_when_its_body_runs_again_is_bound_and_then_stopped() {
        // More than the host registers again on a theme change: an app that far over leaves
        // that registration no room.
        const CAP: usize = 8 << 20;
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = Box::new(new_splash(&mut cx));
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_text(&mut cx, HOARDING_BODY);
        assert_eq!(splash.last_errors, Vec::<String>::new());
        let library = cx.with_script_vm_id(splash.vm_id, |vm| vm.bx.heap.host_heap_bytes());

        let mut held = Vec::new();
        for round in 0..4 {
            set_splash_theme(if round % 2 == 0 { SplashTheme::Dark } else { SplashTheme::Light });
            assert!(splash.needs_restyle());
            splash.restyle_theme(&mut cx);
            if splash.vm_id == MAIN_SPLASH_VM_ID {
                break;
            }
            // The room a body has to run again is at most its cap again. A run refused for
            // want of it keeps the registration the host replaced, which is no more than
            // the library.
            let now = charged(&mut cx, &splash);
            assert!(now <= 2 * CAP + library, "round {round}: charged {now} under a cap of {CAP}, after {held:?}");
            held.push(now);
        }
        assert!(held.last().is_some_and(|held| *held > CAP + CAP / 2), "the app hoards past its cap: {held:?}");
        assert_eq!(splash.vm_id, MAIN_SPLASH_VM_ID, "the app is stopped where the host cannot register again: {held:?}");
        let stopped = splash.last_errors.clone();
        assert_eq!(stopped.len(), 1, "{stopped:?}");
        assert!(stopped[0].contains("too far over its memory cap for the host to register its library again"), "{stopped:?}");

        // It stays stopped: a draw restyles and runs only a Splash that has an isolate, and
        // the host handing over the same text again starts nothing.
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x445566"));
        splash.set_text(&mut cx, HOARDING_BODY);
        assert_eq!(splash.vm_id, MAIN_SPLASH_VM_ID);
        assert!(!splash.animating);
        assert_eq!(splash.last_errors, stopped);
    }

    /// Pins what the host registers each time its body runs, in arrays it sized up front: the
    /// app allocates next to nothing of its own.
    const PINNING_BODY: &str = "try { mod.state.pins[mod.state.next] = mod.widgets mod.state.more[mod.state.next] = mod.theme mod.state.next += 1 }\n\
        mod.state = {next: 0, pins: [], more: []}\n\
        mod.state.pins[63] = 0\n\
        mod.state.more[63] = 0\n\
        label := Label{text: \"x\"}";

    #[test]
    fn an_app_that_pins_the_hosts_registrations_is_stopped_under_a_small_cap() {
        // A registration the app pins is the app's to pay for once the host has replaced it,
        // and one is many times this cap: the next registration has no room left.
        const CAP: usize = 256 << 10;
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = Box::new(new_splash(&mut cx));
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_text(&mut cx, PINNING_BODY);
        assert_eq!(splash.last_errors, Vec::<String>::new());

        let mut held = Vec::new();
        for round in 0..8 {
            set_splash_theme(if round % 2 == 0 { SplashTheme::Dark } else { SplashTheme::Light });
            assert!(splash.needs_restyle());
            splash.restyle_theme(&mut cx);
            if splash.vm_id == MAIN_SPLASH_VM_ID {
                break;
            }
            held.push(charged(&mut cx, &splash));
        }
        assert_eq!(splash.vm_id, MAIN_SPLASH_VM_ID, "the app is stopped, not left to run on a library cut short: charged {held:?} under a cap of {CAP}");
        assert!(held.len() <= 3, "it is stopped at the first registration it leaves no room: {held:?}");
        let stopped = splash.last_errors.clone();
        assert_eq!(stopped.len(), 1, "{stopped:?}");
        assert!(stopped[0].contains("too far over its memory cap for the host to register its library again"), "{stopped:?}");
    }

    #[derive(Clone, Copy)]
    enum HostModFailure {
        None,
        Panics,
        RunsOutThenPanics,
    }

    thread_local! {
        /// What [`failing_host_mod`] does the next time the host installs it.
        static HOST_MOD_FAILURE: std::cell::Cell<HostModFailure> = const { std::cell::Cell::new(HostModFailure::None) };
    }

    /// A host mod, installed last in every registration of the isolates allocated after it
    /// was registered.
    fn failing_host_mod(vm: &mut ScriptVm) {
        match HOST_MOD_FAILURE.get() {
            HostModFailure::None => {}
            HostModFailure::Panics => panic!("a host mod failed"),
            HostModFailure::RunsOutThenPanics => {
                // More than any registration is given room for.
                vm.eval(ScriptMod::new("", "failing_host_mod", "test/failing_host_mod.splash", 0, 0, "let big = []\nbig[67108864] = 0\n;", &[]));
                panic!("a host mod failed after it was refused memory");
            }
        }
    }

    /// A capped app on an isolate that has [`failing_host_mod`], after one theme change in
    /// which that mod failed as told.
    fn restyled_with_a_failing_host_mod(cx: &mut Cx, cap: Option<usize>, failure: HostModFailure) -> Box<Splash> {
        crate::widget_async::register_splash_isolate_mod(failing_host_mod);
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut splash = Box::new(new_splash(cx));
        if cap.is_some() {
            splash.set_memory_bytes(cx, cap);
        }
        splash.set_text(cx, KEEPING_BODY);
        assert_eq!(splash.last_errors, Vec::<String>::new());
        HOST_MOD_FAILURE.set(failure);
        set_splash_theme(SplashTheme::Dark);
        assert!(splash.needs_restyle());
        splash.restyle_theme(cx);
        HOST_MOD_FAILURE.set(HostModFailure::None);
        splash
    }

    #[test]
    fn a_registration_that_runs_out_of_room_and_then_panics_stops_the_app() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let splash = restyled_with_a_failing_host_mod(&mut cx, Some(1 << 20), HostModFailure::RunsOutThenPanics);
        assert_eq!(splash.vm_id, MAIN_SPLASH_VM_ID, "a registration cut short is recorded before its panic goes on: {:?}", splash.last_errors);
        assert_eq!(splash.last_errors.len(), 1, "{:?}", splash.last_errors);
        assert!(splash.last_errors[0].contains("too far over its memory cap"), "{:?}", splash.last_errors);
    }

    #[test]
    fn a_registration_that_panics_with_room_to_spare_is_not_the_caps_to_stop() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        for cap in [None, Some(1 << 20)] {
            let mut splash = restyled_with_a_failing_host_mod(&mut cx, cap, HostModFailure::Panics);
            assert_ne!(splash.vm_id, MAIN_SPLASH_VM_ID, "cap {cap:?}: {:?}", splash.last_errors);
            assert!(!splash.last_errors.iter().any(|error| error.contains("memory cap")), "cap {cap:?}: {:?}", splash.last_errors);
            splash.stop(&mut cx);
        }
    }

    #[test]
    fn a_capped_app_is_given_the_text_a_host_native_builds() {
        const CAP: usize = 1 << 20;
        let dir = std::env::temp_dir().join(format!("mp-capped-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("news.json"), r#"{"items": [1, 2, 3]}"#).unwrap();
        std::fs::write(dir.join("large.txt"), "x".repeat(2 * CAP)).unwrap();
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = Box::new(new_splash(&mut cx));
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_sandbox_dir(&mut cx, Some(dir.clone()));
        // The file read builds its text in a `String` of the host's, as most natives do.
        splash.set_text(
            &mut cx,
            "mod.state = {items: nil, said: nil, large: nil}\n\
            fn load() { mod.state.items = fs.read(\"/news.json\").parse_json().items.len() }\n\
            fn hear(text) { mod.state.said = text }\n\
            fn load_large() { mod.state.large = fs.read(\"/large.txt\") }\n\
            load()\n\
            label := Label{text: \"x\"}",
        );
        assert_eq!(splash.last_errors, Vec::<String>::new());
        assert_eq!(module_value(&mut cx, &splash, id!(state), id!(items)).as_number(), Some(3.0));
        assert!(splash.call_script_fn(&mut cx, id!(load), &[]));
        assert_eq!(module_value(&mut cx, &splash, id!(state), id!(items)).as_number(), Some(3.0));
        // So does a delivery from the host that carries text.
        assert!(splash.call_script_fn_with_strings(&mut cx, id!(hear), &["a message from the host"]));
        let said = module_value(&mut cx, &splash, id!(state), id!(said));
        let said = cx.with_script_vm_id(splash.vm_id, |vm| vm.bx.heap.string_with(said, |_, text| text.to_owned()));
        assert_eq!(said.as_deref(), Some("a message from the host"));

        // A scoped allocation budget in the same isolate refuses such a native as before.
        let (built, exceeded) = cx.with_script_vm_id(splash.vm_id, |vm| {
            let mut built = false;
            let (_, report) = vm.with_heap_allocation_limit(CAP, |vm| {
                let _ = vm.new_string_with(|_, out| {
                    built = true;
                    out.push_str("unbounded");
                });
            });
            let _ = vm.take_errors();
            (built, report.exceeded)
        });
        assert!(!built && exceeded);

        // A file the cap has no room for is refused on its length.
        cx.with_script_vm_id(splash.vm_id, |vm| vm.capture_errors());
        splash.call_script_fn(&mut cx, id!(load_large), &[]);
        let errors = cx.with_script_vm_id(splash.vm_id, |vm| vm.take_errors());
        assert!(errors.iter().any(|error| error.contains("script heap allocation limit exceeded while interning a string")), "{errors:?}");
        assert!(!errors.iter().any(|error| error.contains("without an allocation preflight")), "{errors:?}");
        assert!(module_value(&mut cx, &splash, id!(state), id!(large)).is_nil());
        splash.stop(&mut cx);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_theme_change_after_an_app_was_refused_memory_registers_whole() {
        const CAP: usize = 1 << 20;
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = Box::new(new_splash(&mut cx));
        splash.set_memory_bytes(&mut cx, Some(CAP));
        splash.set_text(&mut cx, &format!("fn burst() {{ let big = [] big[{CAP}] = 1 }}\n{BODY}"));
        assert_eq!(splash.last_errors, Vec::<String>::new());

        // The app asks for more than its cap. From the refusal on the cap is closed to
        // it, and no collection comes to open it again before the theme changes.
        cx.with_script_vm_id(splash.vm_id, |vm| vm.capture_errors());
        splash.call_script_fn(&mut cx, id!(burst), &[]);
        let errors = cx.with_script_vm_id(splash.vm_id, |vm| vm.take_errors());
        assert!(errors.iter().any(|error| error.contains("script heap allocation limit exceeded")), "{errors:?}");

        // The registration is the host's, whatever the app's standing.
        set_splash_theme_script(host_script("#x445566"));
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert_ne!(splash.vm_id, MAIN_SPLASH_VM_ID, "{:?}", splash.last_errors);
        assert_eq!(splash.last_errors, Vec::<String>::new());
        assert_eq!(theme_token(&mut cx, &splash), Some(0x445566ff));
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x445566ff), "the app runs on, on the new theme");
        splash.stop(&mut cx);
    }

    #[test]
    fn switching_away_and_back_restyles_nothing() {
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_text(&mut cx, BODY);

        set_splash_theme(SplashTheme::Dark);
        set_splash_theme(SplashTheme::Light);
        set_splash_theme_script(host_script("#x445566"));
        set_splash_theme_script(host_script("#x112233"));
        assert!(!splash.needs_restyle(), "the same theme and script as before need no restyle");

        set_splash_theme(SplashTheme::Dark);
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert!(is_on_theme(&mut cx, &splash, id!(dark)));
        splash.stop(&mut cx);
    }

    #[test]
    fn restyle_drops_the_previous_runs_timers_and_requests() {
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_host_tag(&mut cx, Some("restyle-test".into()));
        splash.set_text(
            &mut cx,
            "fn later() { mod.std.start_timeout(60.0, || {}) }\n\
             host.request(\"test.boot\", {}, fn(r) {})\n\
             label := Label{text: \"x\"}",
        );
        let heap = splash.isolate_heap_key(&mut cx).unwrap();
        assert!(splash.call_script_fn(&mut cx, id!(later), &[]));
        assert_eq!(timers(&cx, heap), 1);
        let boot: Vec<_> = take_splash_host_requests().into_iter().filter(|r| r.heap_key == heap).collect();
        assert_eq!(boot.len(), 1);

        set_splash_theme_script(host_script("#x010203"));
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert_eq!(timers(&cx, heap), 0, "a handler's timer from the last run must not outlive it");
        assert!(matches!(
            splash_host_respond(&mut cx, heap, boot[0].req_id, Ok("null")),
            SplashRespondOutcome::NoCallback
        ), "the last run's pending request must not call back into the new one");
        let rerun: Vec<_> = take_splash_host_requests().into_iter().filter(|r| r.heap_key == heap).collect();
        assert_eq!(rerun.len(), 1, "the body's boot request is made again");
        splash.stop(&mut cx);
    }

    #[test]
    fn pinned_isolate_keeps_its_stock_theme() {
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_theme(&mut cx, Some(SplashTheme::Light));
        splash.set_text(&mut cx, "label := Label{text: \"x\"}");
        assert_eq!(theme_token(&mut cx, &splash), None, "a pinned isolate gets no host script");
        assert!(is_on_theme(&mut cx, &splash, id!(light)));

        set_splash_theme_script(host_script("#x445566"));
        assert!(!splash.needs_restyle(), "the host's changes leave a pinned isolate alone");

        splash.set_theme(&mut cx, None);
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert!(is_on_theme(&mut cx, &splash, id!(dark)), "unpinned, it takes the host's theme");
        assert_eq!(theme_token(&mut cx, &splash), Some(0x445566ff));
        splash.stop(&mut cx);
    }

    #[test]
    fn restricted_isolate_restyles_too() {
        set_splash_theme_script(host_script("#x112233"));
        let mut cx = Cx::new(Box::new(|_, _| {}));
        let mut splash = new_splash(&mut cx);
        splash.set_host_io_only(true);
        splash.set_text(&mut cx, BODY);
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x112233ff));

        set_splash_theme_script(host_script("#x445566"));
        // Registering the widgets again needs the resources the trusted boot loaded.
        assert_eq!(restyle(&mut cx, &mut splash), Vec::<String>::new());
        assert_eq!(seen_token(&mut cx, &mut splash), Some(0x445566ff));
        splash.stop(&mut cx);
    }
}

/// Whether a body reads live data: the built-in `sys` module's, or a host module's that
/// declared its own (`widget_async::register_live_data_predicate`).
fn binds_live_data(body: &str) -> bool {
    crate::splash_agent::body_binds_live_data(body) || crate::widget_async::body_binds_live_data(body)
}

/// Changes when any live datum lands: a script data fetch, or a host module's own
/// (`widget_async::bump_live_data_epoch`). Both counters only grow.
fn live_data_epoch(cx: &mut Cx) -> u64 {
    cx.script_data_fetch_epoch().wrapping_add(crate::widget_async::live_data_epoch())
}
