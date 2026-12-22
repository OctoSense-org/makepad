//! The sign-in mode of a native web layer ([`crate::native_layer::kind::WEB_AUTH`]): a
//! host-owned page on the same WKWebView a reader uses, held to its start URL's origin.
//! WebKit calls the delegate on the main thread. Its state is boxed so the delegate's
//! ivar points at a stable address, and the ivar is cleared before the delegate is
//! released.
use crate::{native_layer::{auth, state}, types::Id};
use makepad_apple_sys::*;
use std::{cell::Cell, sync::OnceLock};

/// URLs longer than this are refused as start, callback or navigation targets.
const MAX_URL: usize = 16384;

#[derive(PartialEq, Eq)]
struct Origin {
    scheme: String,
    host: String,
    port: i64,
}

struct Address {
    origin: Origin,
    path: String,
    fragment: bool,
    query: bool,
}

impl Address {
    unsafe fn from_url(url: ObjcId) -> Option<Self> {
        if url == nil { return None; }
        let components: ObjcId = msg_send![class!(NSURLComponents), componentsWithURL: url resolvingAgainstBaseURL: NO];
        if components == nil { return None; }
        let user: ObjcId = msg_send![components, user];
        let password: ObjcId = msg_send![components, password];
        if user != nil || password != nil { return None; }
        let scheme: ObjcId = msg_send![components, scheme];
        let host: ObjcId = msg_send![components, host];
        if scheme == nil || host == nil { return None; }
        let scheme = nsstring_to_string(scheme).to_ascii_lowercase();
        let host = nsstring_to_string(host).to_ascii_lowercase();
        // Registered backends are HTTPS. Plain HTTP is only the local acceptance
        // backend; no file, data, javascript or custom schemes.
        if host.is_empty() || !(scheme == "https" || (scheme == "http" && host == "127.0.0.1")) {
            return None;
        }
        let port: ObjcId = msg_send![components, port];
        let port: i64 = if port == nil { if scheme == "https" { 443 } else { 80 } } else { msg_send![port, longLongValue] };
        if !(1..=65535).contains(&port) { return None; }
        // Encoded paths, not decoded ones: a lookalike such as an encoded slash
        // must never be taken for the callback.
        let path: ObjcId = msg_send![components, percentEncodedPath];
        let mut path = if path == nil { String::new() } else { nsstring_to_string(path) };
        if path.is_empty() { path.push('/'); }
        let fragment: ObjcId = msg_send![components, fragment];
        let query: ObjcId = msg_send![components, query];
        Some(Self { origin: Origin { scheme, host, port }, path, fragment: fragment != nil, query: query != nil })
    }

    fn parse(url: &str) -> Option<Self> {
        if url.is_empty() || url.len() > MAX_URL || url.chars().any(char::is_control) { return None; }
        unsafe {
            let url: ObjcId = msg_send![class!(NSURL), URLWithString: str_to_nsstring(url)];
            Self::from_url(url)
        }
    }
}

struct AuthState {
    sid: u32,
    id: Id,
    origin: Option<Origin>,
    callback: Option<Address>,
    finished: Cell<bool>,
}

impl AuthState {
    fn emit(&self, code: u64, url: &str) {
        let (id, data) = (self.id, url.as_bytes());
        super::super::shell::Shared::global().push(self.sid, |q| q.native_layer_state(id, state::AUTH, code, 0, data));
    }

    fn report(&self, code: u64) {
        if !self.finished.get() { self.emit(code, ""); }
    }

    fn cancel(&self) {
        if !self.finished.replace(true) { self.emit(auth::CANCELLED, ""); }
    }

    fn same_origin(&self, address: &Address) -> bool {
        self.callback.is_some() && self.origin.as_ref() == Some(&address.origin)
    }

    /// WebKit's policy for a navigation: 0 cancels, 1 allows. Nothing opens an external
    /// app or browser for the page. Only the exact callback carries a URL out; no other
    /// report has a path, query or credential in it.
    unsafe fn navigation(&self, url: ObjcId, main_frame: bool, has_frame: bool) -> i64 {
        if self.finished.get() { return 0; }
        let Some(address) = Address::from_url(url) else { self.report(auth::BLOCKED); return 0; };
        if let Some(callback) = &self.callback {
            if address.origin == callback.origin && address.path == callback.path {
                if main_frame && !address.fragment {
                    let absolute: ObjcId = msg_send![url, absoluteString];
                    if absolute != nil {
                        let value = nsstring_to_string(absolute);
                        if value.len() <= MAX_URL {
                            self.finished.set(true);
                            self.emit(auth::CALLBACK, &value);
                            return 0;
                        }
                    }
                }
                self.report(auth::BLOCKED);
                return 0;
            }
        }
        if has_frame && self.same_origin(&address) { 1 } else { self.report(auth::BLOCKED); 0 }
    }
}

pub(super) struct AuthBrowser {
    delegate: ObjcId,
    state: Box<AuthState>,
}

impl AuthBrowser {
    /// `params` as [`crate::native_layer::kind::WEB_AUTH`] describes them.
    pub(super) fn new(sid: u32, id: Id, params: &[u8]) -> (Self, String) {
        let text = String::from_utf8_lossy(params);
        let (url, callback) = text.split_once('\0').unwrap_or((&text, ""));
        let state = Box::new(AuthState {
            sid,
            id,
            origin: Address::parse(url).map(|address| address.origin),
            callback: Address::parse(callback).filter(|address| !address.fragment && !address.query),
            finished: Cell::new(false),
        });
        let delegate: ObjcId = unsafe { msg_send![delegate_class(), new] };
        unsafe { (*delegate).set_ivar("auth_state", &*state as *const AuthState as *mut c_void); }
        let browser = Self { delegate, state };
        if browser.state.origin.is_none() || browser.state.callback.is_none() { browser.error(); }
        (browser, url.to_string())
    }

    pub(super) fn error(&self) {
        self.state.report(auth::ERROR);
    }

    pub(super) fn loading(&self) {
        self.state.report(auth::LOADING);
    }

    /// Whether the page may load `url`: only before the callback, on its own origin.
    pub(super) fn may_load(&self, url: &str) -> bool {
        let allowed = !self.state.finished.get()
            && Address::parse(url).is_some_and(|address| self.state.same_origin(&address));
        if !allowed { self.state.report(auth::BLOCKED); }
        allowed
    }

    /// A fresh configuration for this page: a private data store that ends with it, and
    /// no script-opened windows. It has no user scripts or message handlers, so the page
    /// cannot reach the app. False when WebKit gives no private store.
    pub(super) unsafe fn configure(&self, config: ObjcId) -> bool {
        let store: ObjcId = msg_send![class!(WKWebsiteDataStore), nonPersistentDataStore];
        if store == nil || config == nil { self.error(); return false; }
        let () = msg_send![config, setWebsiteDataStore: store];
        let preferences: ObjcId = msg_send![config, preferences];
        let () = msg_send![preferences, setJavaScriptCanOpenWindowsAutomatically: NO];
        true
    }

    pub(super) unsafe fn attach(&self, web_view: ObjcId) {
        let () = msg_send![web_view, setNavigationDelegate: self.delegate];
        let () = msg_send![web_view, setUIDelegate: self.delegate];
    }

    /// The page ends: reported as cancelled unless the callback already ended it.
    pub(super) fn detach(&self, web_view: ObjcId) {
        self.state.cancel();
        unsafe {
            if web_view != nil {
                let () = msg_send![web_view, setNavigationDelegate: nil];
                let () = msg_send![web_view, setUIDelegate: nil];
            }
        }
    }
}

impl Drop for AuthBrowser {
    fn drop(&mut self) {
        unsafe {
            (*self.delegate).set_ivar("auth_state", std::ptr::null_mut::<c_void>());
            let () = msg_send![self.delegate, release];
        }
    }
}

unsafe fn auth_state(this: &Object) -> Option<&AuthState> {
    let pointer: *mut c_void = *this.get_ivar("auth_state");
    (pointer as *const AuthState).as_ref()
}

fn delegate_class() -> &'static Class {
    static CLASS: OnceLock<usize> = OnceLock::new();
    let ptr = *CLASS.get_or_init(|| {
        extern "C" fn decide(this: &Object, _: Sel, _: ObjcId, action: ObjcId, handler: ObjcId) {
            unsafe {
                let policy = if let Some(state) = auth_state(this) {
                    let request: ObjcId = msg_send![action, request];
                    let url: ObjcId = msg_send![request, URL];
                    let frame: ObjcId = msg_send![action, targetFrame];
                    let main: BOOL = if frame == nil { NO } else { msg_send![frame, isMainFrame] };
                    let source: ObjcId = msg_send![action, sourceFrame];
                    let source_main: BOOL = if source == nil { NO } else { msg_send![source, isMainFrame] };
                    state.navigation(url, main != NO && source_main != NO, frame != nil)
                } else { 0 };
                objc_block_invoke!(handler, invoke((policy): i64));
            }
        }
        extern "C" fn response(this: &Object, _: Sel, _: ObjcId, response: ObjcId, handler: ObjcId) {
            unsafe {
                let policy = if let Some(state) = auth_state(this) {
                    let value: ObjcId = msg_send![response, response];
                    let url: ObjcId = msg_send![value, URL];
                    let display: BOOL = msg_send![response, canShowMIMEType];
                    if !state.finished.get() && display != NO && Address::from_url(url).is_some_and(|address| state.same_origin(&address)) {
                        1i64
                    } else {
                        state.report(auth::BLOCKED);
                        0i64
                    }
                } else { 0i64 };
                objc_block_invoke!(handler, invoke((policy): i64));
            }
        }
        extern "C" fn started(this: &Object, _: Sel, _: ObjcId, _: ObjcId) {
            unsafe { if let Some(state) = auth_state(this) { state.report(auth::LOADING); } }
        }
        extern "C" fn finished(this: &Object, _: Sel, _: ObjcId, _: ObjcId) {
            unsafe { if let Some(state) = auth_state(this) { state.report(auth::LOADED); } }
        }
        extern "C" fn failed(this: &Object, _: Sel, _: ObjcId, _: ObjcId, error: ObjcId) {
            unsafe {
                // WebKit reports a cancellation after a policy refusal; that is not a failure.
                let code: i64 = msg_send![error, code];
                if code == -999 { return; }
                if let Some(state) = auth_state(this) { state.report(auth::ERROR); }
            }
        }
        extern "C" fn terminated(this: &Object, _: Sel, _: ObjcId) {
            unsafe { if let Some(state) = auth_state(this) { state.report(auth::ERROR); } }
        }
        extern "C" fn closed(this: &Object, _: Sel, _: ObjcId) {
            unsafe { if let Some(state) = auth_state(this) { state.cancel(); } }
        }
        extern "C" fn popup(this: &Object, _: Sel, _: ObjcId, _: ObjcId, _: ObjcId, _: ObjcId) -> ObjcId {
            unsafe { if let Some(state) = auth_state(this) { state.report(auth::BLOCKED); } }
            nil
        }
        let mut decl = ClassDecl::new("HalNativeWebAuthDelegate", class!(NSObject)).unwrap();
        decl.add_ivar::<*mut c_void>("auth_state");
        unsafe {
            decl.add_method(sel!(webView:decidePolicyForNavigationAction:decisionHandler:), decide as extern "C" fn(&Object, Sel, ObjcId, ObjcId, ObjcId));
            decl.add_method(sel!(webView:decidePolicyForNavigationResponse:decisionHandler:), response as extern "C" fn(&Object, Sel, ObjcId, ObjcId, ObjcId));
            decl.add_method(sel!(webView:didStartProvisionalNavigation:), started as extern "C" fn(&Object, Sel, ObjcId, ObjcId));
            decl.add_method(sel!(webView:didFinishNavigation:), finished as extern "C" fn(&Object, Sel, ObjcId, ObjcId));
            decl.add_method(sel!(webView:didFailNavigation:withError:), failed as extern "C" fn(&Object, Sel, ObjcId, ObjcId, ObjcId));
            decl.add_method(sel!(webView:didFailProvisionalNavigation:withError:), failed as extern "C" fn(&Object, Sel, ObjcId, ObjcId, ObjcId));
            decl.add_method(sel!(webViewWebContentProcessDidTerminate:), terminated as extern "C" fn(&Object, Sel, ObjcId));
            decl.add_method(sel!(webViewDidClose:), closed as extern "C" fn(&Object, Sel, ObjcId));
            decl.add_method(sel!(webView:createWebViewWithConfiguration:forNavigationAction:windowFeatures:), popup as extern "C" fn(&Object, Sel, ObjcId, ObjcId, ObjcId, ObjcId) -> ObjcId);
            if let Some(protocol) = Protocol::get("WKNavigationDelegate") { decl.add_protocol(protocol); }
            if let Some(protocol) = Protocol::get("WKUIDelegate") { decl.add_protocol(protocol); }
        }
        decl.register() as *const Class as usize
    });
    unsafe { &*(ptr as *const Class) }
}
