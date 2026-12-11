//! The library, the staged DevEco project, the HAP and the device.
use super::sdk::{existing_file, DevEco, RUST_CHANNEL};
use super::{OpenHarmonyTarget, Request};
use crate::android::{
    generate_wrapper_manifest, is_supported_font_asset, normalize_toml_path,
    strip_generated_wrapper_args,
};
use crate::font_assets::{is_font_path, remove_existing_fonts, FontAssetManifest, FontPackage};
use crate::makepad_shell::*;
use crate::utils::*;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The template's bundle name and label, which `deveco` replaces with the app's.
const TEMPLATE_BUNDLE_NAME: &str = "\"bundleName\": \"dev.makepad.app\"";
const TEMPLATE_LABEL: &str = "\"value\": \"Makepad\"";
/// The template's empty signing configuration: an unsigned HAP.
const NO_SIGNING: &str = "\"signingConfigs\": []";
const PROFILE_FILE: &str = "build-profile.json5";
/// The unsigned build profile, kept beside the staged one for as long as that holds a signing
/// configuration the packager put there. The copy is the mark of such a profile: one found
/// when a build starts was left by a build that did not get to take the configuration out.
const UNSIGNED_PROFILE_FILE: &str = "build-profile.unsigned.json5";
/// The ability's gate on launch parameters, as the template has it and as a development
/// build has it.
const GATE_CLOSED: &str = "const FORWARD_LAUNCH_PARAMETERS: boolean = false;";
const GATE_OPEN: &str = "const FORWARD_LAUNCH_PARAMETERS: boolean = true;";
/// How the ability starts the app's library, with the launch parameters it passes on.
const ABILITY_START: &str = "makepad.start(";
/// What `makepad-hal` is compiled with (its `option_env!`) to take launch parameters at all.
/// The gate above is a line of staged ArkTS; this is the same decision in the library itself.
const FORWARD_LAUNCH_ENV: &str = "MAKEPAD_OHOS_FORWARD_LAUNCH_PARAMETERS";

/// Every file of the staged project with the app's label in it.
const LABEL_FILES: [&str; 4] = [
    "AppScope/resources/base/element/string.json",
    "entry/src/main/resources/base/element/string.json",
    "entry/src/main/resources/en_US/element/string.json",
    "entry/src/main/resources/zh_CN/element/string.json",
];
const ABILITY_FILE: &str = "entry/src/main/ets/entryability/EntryAbility.ets";

/// Cargo's target directory: `CARGO_TARGET_DIR` when set, else the working directory's
/// `target`. Cargo is told so explicitly: inside a workspace it would otherwise write to the
/// workspace root's `target` while the staging below looks here.
fn cargo_target_root(cwd: &Path) -> PathBuf {
    match std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from) {
        Some(dir) if dir.is_absolute() => dir,
        Some(dir) => cwd.join(dir),
        None => cwd.join("target"),
    }
}

fn crate_dir_name(build_crate: &str) -> String {
    build_crate.replace('-', "_")
}

/// The staged DevEco project of a crate.
fn project_dir(cwd: &Path, build_crate: &str) -> PathBuf {
    cwd.join("target")
        .join("makepad-open-harmony")
        .join(crate_dir_name(build_crate))
}

/// The app's package among the HAP's raw files: `Cx` reads `makepad/<crate>/<kind>/..` from
/// them (its package root is `makepad`), the same names an APK's assets have.
fn package_dir(project: &Path) -> PathBuf {
    project
        .join("entry")
        .join("src")
        .join("main")
        .join("resources")
        .join("rawfile")
        .join("makepad")
}

/// The directory a crate's `resources` or `fonts` are staged in.
fn raw_crate_dir(project: &Path, crate_name: &str, kind: &str) -> PathBuf {
    package_dir(project)
        .join(crate_dir_name(crate_name))
        .join(kind)
}

/// The name the app asks for the files of that directory by (and the font manifest lists).
fn logical_prefix(crate_name: &str, kind: &str) -> String {
    format!("{}/{kind}", crate_dir_name(crate_name))
}

/// Where the ability loads the app from: its `import makepad from 'libmakepad.so'`.
fn staged_library(project: &Path, target: OpenHarmonyTarget) -> PathBuf {
    project
        .join("entry")
        .join("libs")
        .join(target.abi())
        .join("libmakepad.so")
}

fn built_library(
    target_root: &Path,
    target: OpenHarmonyTarget,
    profile: &str,
    build_crate: &str,
) -> PathBuf {
    target_root
        .join(target.triple())
        .join(profile)
        .join(format!("lib{}.so", crate_dir_name(build_crate)))
}

/// hvigor's output for the template's module (`makepad`) and product (`default`).
fn hap_path(project: &Path, signed: bool) -> PathBuf {
    let name = if signed {
        "makepad-default-signed.hap"
    } else {
        "makepad-default-unsigned.hap"
    };
    project
        .join("entry")
        .join("build")
        .join("default")
        .join("outputs")
        .join("default")
        .join(name)
}

/// The project template. The active checkout's comes first: the packager may have been built
/// in another worktree, and the ability's ArkTS has to match the app's HAL.
fn template_dir() -> PathBuf {
    let in_checkout = |root: &Path| root.join("tools").join("open_harmony").join("deveco");
    if let Ok(cwd) = std::env::current_dir() {
        for root in cwd.ancestors() {
            let template = in_checkout(root);
            if template.join(ABILITY_FILE).is_file() {
                return template;
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("cargo-makepad's manifest directory has a parent")
        .join("open_harmony")
        .join("deveco")
}

/// `text` with its one `from` replaced. A file that no longer has the line exactly once is
/// an error, never a silent no-op. `what` names the file; the text itself is not reported.
fn replace_once(text: &str, from: &str, to: &str, what: &str) -> Result<String, String> {
    match text.matches(from).count() {
        1 => Ok(text.replacen(from, to, 1)),
        count => Err(format!("{what} has {from:?} {count} times, expected once")),
    }
}

fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The ability's source with its gate set to `forward`: `None` when it already is. The gate
/// has to be there exactly once, as the template writes it. An ability that starts the app
/// without it (a hand edit, a reformatted line, a second line) may pass launch parameters on
/// whatever this build asked for, so it is refused, never left as it is.
fn with_launch_gate(ability: &str, forward: bool) -> Result<Option<String>, String> {
    let (closed, open) = (
        ability.matches(GATE_CLOSED).count(),
        ability.matches(GATE_OPEN).count(),
    );
    match (forward, closed, open) {
        (true, 0, 1) | (false, 1, 0) => Ok(None),
        (true, 1, 0) => Ok(Some(ability.replacen(GATE_CLOSED, GATE_OPEN, 1))),
        (false, 0, 1) => Ok(Some(ability.replacen(GATE_OPEN, GATE_CLOSED, 1))),
        (true, _, _) => Err(format!(
            "{ABILITY_FILE} has no single FORWARD_LAUNCH_PARAMETERS line to switch on"
        )),
        // (it starts no app, so there is nothing to pass launch parameters to)
        (false, 0, 0) if !ability.contains(ABILITY_START) => Ok(None),
        (false, _, _) => Err(format!(
            "{ABILITY_FILE} does not have the template's FORWARD_LAUNCH_PARAMETERS line exactly \
             once ({closed} set to false, {open} set to true), so the packager cannot tell \
             whether launch parameters are forwarded; put the line back as the template has it \
             or run \"deveco\" again"
        )),
    }
}

/// The build profile with `configs` (a JSON array of DevEco `signingConfigs`) in place of
/// the template's empty one.
fn with_signing_configs(profile: &str, configs: &str) -> Result<String, String> {
    let configs = configs.trim();
    if !configs.starts_with('[') || !configs.ends_with(']') {
        return Err("the signing configuration must be a JSON array of signingConfigs".to_string());
    }
    replace_once(
        profile,
        NO_SIGNING,
        &format!("\"signingConfigs\": {configs}"),
        "build-profile.json5",
    )
    .map_err(|_| {
        "build-profile.json5 has a signing configuration of its own, which stays in the staged \
         project; take it out there (\"signingConfigs\": []) to sign with --signing-config, \
         which the packager removes again after the build"
            .to_string()
    })
}

/// Puts back the unsigned build profile that a signing build kept beside the signed one. True
/// when there was one to put back.
fn restore_unsigned_profile(project: &Path) -> Result<bool, String> {
    let kept = project.join(UNSIGNED_PROFILE_FILE);
    if !kept.is_file() {
        return Ok(false);
    }
    write_text(&project.join(PROFILE_FILE), &read_text(&kept)?)?;
    // (only now: the next build tries a restore again that did not get this far)
    fs::remove_file(&kept).map_err(|error| format!("cannot remove {}: {error}", kept.display()))?;
    Ok(true)
}

/// The staged build profile while it holds the caller's signing configuration. Dropping it
/// puts the unsigned profile back, so every way out of the build does: an error, a panic.
/// A packager that is killed drops nothing; the copy it leaves is what the next build restores.
struct SignedProfile<'a> {
    project: &'a Path,
    restored: bool,
}

impl<'a> SignedProfile<'a> {
    fn write(project: &'a Path, configs: &str) -> Result<Self, String> {
        let profile_path = project.join(PROFILE_FILE);
        let unsigned = read_text(&profile_path)?;
        let signed = with_signing_configs(&unsigned, configs)?;
        // The unsigned copy first: from here on a build that is cut short leaves the mark.
        write_text(&project.join(UNSIGNED_PROFILE_FILE), &unsigned)?;
        let guard = Self { project, restored: false };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&profile_path, fs::Permissions::from_mode(0o600))
                .map_err(|error| format!("cannot restrict {}: {error}", profile_path.display()))?;
        }
        write_text(&profile_path, &signed)?;
        Ok(guard)
    }

    /// The unsigned profile again, with the error when that failed.
    fn restore(mut self) -> Result<(), String> {
        self.restored = true;
        restore_unsigned_profile(self.project).map(|_| ())
    }
}

impl Drop for SignedProfile<'_> {
    fn drop(&mut self) {
        if self.restored {
            return;
        }
        if let Err(error) = restore_unsigned_profile(self.project) {
            eprintln!("the signing configuration is still in the staged {PROFILE_FILE}: {error}");
        }
    }
}

/// The bundle name of a staged project's `AppScope/app.json5`.
fn staged_bundle_name(app_json: &str) -> Option<String> {
    let after_key = app_json.split_once("\"bundleName\"")?.1;
    let value = after_key.trim_start().strip_prefix(':')?.trim_start();
    let name = value.strip_prefix('"')?.split_once('"')?.0;
    (!name.is_empty()).then(|| name.to_string())
}

/// The crate to build. Its name becomes a directory under `target` and on the device, which
/// are removed and made again, so nothing but a plain package name passes.
fn build_crate(args: &[String]) -> Result<&str, String> {
    let name = get_build_crate_from_args(args)?;
    if is_package_name(name) {
        Ok(name)
    } else {
        Err(format!("{name:?} is not a package name"))
    }
}

fn is_package_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// The checkout the command runs in: the nearest directory with a `.git` (a worktree's is a
/// file), or the working directory itself outside of one.
fn checkout_root(cwd: &Path) -> &Path {
    cwd.ancestors()
        .find(|dir| dir.join(".git").exists())
        .unwrap_or(cwd)
}

fn is_inside(path: &Path, root: &Path) -> bool {
    match (path.canonicalize(), root.canonicalize()) {
        (Ok(path), Ok(root)) => path.starts_with(root),
        _ => false,
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}

fn edit_file(
    path: &Path,
    edit: impl FnOnce(&str) -> Result<Option<String>, String>,
) -> Result<(), String> {
    if let Some(edited) = edit(&read_text(path)?)? {
        write_text(path, &edited)?;
    }
    Ok(())
}

fn existing_project(cwd: &Path, build_crate: &str) -> Result<PathBuf, String> {
    let project = project_dir(cwd, build_crate);
    if project.is_dir() {
        Ok(project)
    } else {
        Err("run \"deveco\" to create the DevEco project before \"build\"".to_string())
    }
}

/// The compilers and the linker of the OpenHarmony SDK, for cargo and the `cc` crate.
fn cargo_env(tools: &DevEco, target: OpenHarmonyTarget) -> Result<Vec<(String, String)>, String> {
    let clang = existing_file(tools.clang(target), "the OpenHarmony SDK's clang")?;
    let triple = target.triple().replace('-', "_");
    let text = |path: PathBuf| path.to_string_lossy().to_string();
    Ok(vec![
        (
            format!("CARGO_TARGET_{}_LINKER", triple.to_uppercase()),
            text(clang.clone()),
        ),
        (format!("CC_{triple}"), text(clang)),
        (format!("CXX_{triple}"), text(tools.clangpp(target))),
        (format!("AR_{triple}"), text(tools.llvm_ar())),
        (format!("RANLIB_{triple}"), text(tools.llvm_ranlib())),
    ])
}

/// `rustup` with the SDK's `env`, and with the library's forwarding signal set exactly when
/// this build was asked to forward. Any other build runs without it, whatever the caller's
/// shell holds: its library ignores launch parameters even if an ability passes them on.
fn cargo_command(
    env: &[(String, String)],
    forward_launch_parameters: bool,
    cwd: &Path,
    args: &[&str],
) -> std::process::Command {
    let mut command = std::process::Command::new("rustup");
    command
        .args(args)
        .current_dir(cwd)
        .envs(env.iter().map(|(name, value)| (name, value)));
    if forward_launch_parameters {
        command.env(FORWARD_LAUNCH_ENV, "1");
    } else {
        command.env_remove(FORWARD_LAUNCH_ENV);
    }
    command
}

/// Builds the app's library for each target and answers the fonts it declares. A package
/// that is only a binary is built through a wrapper manifest, as for Android.
fn rust_build(tools: &DevEco, request: &Request) -> Result<FontAssetManifest, String> {
    let args = &request.cargo_args;
    let build_crate = build_crate(args)?;
    let cwd = std::env::current_dir().unwrap();
    let target_root = cargo_target_root(&cwd);
    let wrapper_manifest = generate_wrapper_manifest(build_crate, &target_root, "open-harmony")?;
    let cargo_cwd = wrapper_manifest
        .as_ref()
        .and_then(|path| path.parent())
        .map_or_else(|| cwd.clone(), Path::to_path_buf);
    let cargo_args = match &wrapper_manifest {
        Some(manifest) => {
            let mut cargo_args = vec![format!("--manifest-path={}", normalize_toml_path(manifest))];
            cargo_args.extend(strip_generated_wrapper_args(args, build_crate));
            cargo_args
        }
        None => args.to_vec(),
    };
    let profile = get_profile_from_args(args);
    let target_dir_arg = format!("--target-dir={}", target_root.display());

    let mut font_manifest: Option<FontAssetManifest> = None;
    for target in &request.targets {
        let target_arg = format!("--target={}", target.triple());
        let mut rustup_args = vec![
            "run",
            RUST_CHANNEL,
            "cargo",
            "rustc",
            "--lib",
            "--crate-type=cdylib",
            &target_arg,
            &target_dir_arg,
        ];
        rustup_args.extend(cargo_args.iter().map(String::as_str));
        let env = cargo_env(tools, *target)?;
        let built = cargo_command(&env, request.forward_launch_parameters, &cargo_cwd, &rustup_args)
            .status()
            .map_err(|error| format!("cannot start rustup in {}: {error}", cargo_cwd.display()))?;
        if !built.success() {
            return Err(format!("the library's build for {} failed", target.triple()));
        }

        // The fonts the app declares are read from the library as linked, per target.
        let library = built_library(&target_root, *target, &profile, build_crate);
        let declared = FontAssetManifest::from_native_file(&library)?;
        match &font_manifest {
            Some(first) if *first != declared => {
                return Err(format!(
                    "font manifests differ between OpenHarmony targets; {} does not match the first",
                    target.triple()
                ));
            }
            Some(_) => {}
            None => font_manifest = Some(declared),
        }
    }
    font_manifest.ok_or_else(|| "no OpenHarmony target to build for".to_string())
}

/// Every crate's `resources` and the fonts the library declares, as the HAP's raw files.
fn stage_resources(
    project: &Path,
    request: &Request,
    font_manifest: &FontAssetManifest,
) -> Result<(), String> {
    let args = &request.cargo_args;
    let build_crate = build_crate(args)?;
    let target = request.targets[0];
    let cwd = std::env::current_dir().unwrap();
    let build_dir = cargo_target_root(&cwd)
        .join(target.triple())
        .join(get_profile_from_args(args));

    let mut crates = vec![(build_crate.to_string(), get_crate_dir(build_crate)?)];
    let mut dependencies: Vec<_> = get_crate_dep_dirs(build_crate, &build_dir, target.triple())
        .into_iter()
        .collect();
    dependencies.sort();
    crates.extend(dependencies);

    // (fonts of a crate that left the build would otherwise stay in the package)
    remove_existing_fonts(&package_dir(project))?;
    let mut fonts = FontPackage::new(font_manifest);
    let mut staged = HashSet::new();
    for (name, dir) in &crates {
        if !staged.insert(crate_dir_name(name)) {
            continue;
        }
        let resources = dir.join("resources");
        let staged_resources = raw_crate_dir(project, name, "resources");
        if staged_resources.is_dir() {
            rmdir(&staged_resources)?;
        }
        fonts.copy_tree_filtered(
            &resources,
            &staged_resources,
            &logical_prefix(name, "resources"),
            |relative| relative.starts_with("android") || relative.starts_with("ios"),
            |_| Ok(()),
        )?;
        // (the same choice of a crate's fonts/ as an APK gets)
        fonts.copy_tree_filtered(
            &dir.join("fonts"),
            &raw_crate_dir(project, name, "fonts"),
            &logical_prefix(name, "fonts"),
            |relative| {
                !is_supported_font_asset(relative)
                    || (!is_font_path(relative) && resources.join(relative).is_file())
            },
            |_| Ok(()),
        )?;
    }
    fonts.finish()?.print();
    Ok(())
}

fn stage_libraries(project: &Path, request: &Request) -> Result<(), String> {
    let args = &request.cargo_args;
    let build_crate = build_crate(args)?;
    let target_root = cargo_target_root(&std::env::current_dir().unwrap());
    let profile = get_profile_from_args(args);
    for target in &request.targets {
        let built = built_library(&target_root, *target, &profile, build_crate);
        cp(&built, &staged_library(project, *target), false)?;
    }
    Ok(())
}

/// The ability of the staged project passes launch parameters on exactly when this build was
/// asked to, whatever an earlier build of the project left there.
fn stage_launch_gate(project: &Path, forward: bool) -> Result<(), String> {
    let mut switched = false;
    edit_file(&project.join(ABILITY_FILE), |ability| {
        let edited = with_launch_gate(ability, forward)?;
        switched = edited.is_some();
        Ok(edited)
    })?;
    if forward {
        println!(
            "Development build: the ability passes makepad.* launch parameters on and the \
             library is built to take them"
        );
    } else if switched {
        println!(
            "The staged ability passed launch parameters on; this build's does not \
             (--forward-launch-parameters makes a development build)"
        );
    }
    Ok(())
}

/// The library and the resources into the staged project.
fn stage_app(
    project: &Path,
    request: &Request,
    font_manifest: &FontAssetManifest,
) -> Result<(), String> {
    stage_resources(project, request, font_manifest)?;
    stage_libraries(project, request)
}

/// The project anew from the template, named for the app.
fn create_project(project: &Path, request: &Request) -> Result<(), String> {
    let build_crate = build_crate(&request.cargo_args)?;
    let default_name = crate_dir_name(build_crate);
    let bundle_name = request
        .bundle_name
        .clone()
        .unwrap_or_else(|| format!("dev.makepad.{default_name}"));
    let label = json_string(request.app_label.as_deref().unwrap_or(&default_name));

    if project.is_dir() {
        rmdir(project)?;
    }
    mkdir(project)?;
    cp_all(&template_dir(), project, false)?;

    edit_file(&project.join("AppScope").join("app.json5"), |app| {
        let named = format!("\"bundleName\": {}", json_string(&bundle_name));
        replace_once(app, TEMPLATE_BUNDLE_NAME, &named, "AppScope/app.json5").map(Some)
    })?;
    for file in LABEL_FILES {
        edit_file(&project.join(file), |strings| {
            replace_once(strings, TEMPLATE_LABEL, &format!("\"value\": {label}"), file).map(Some)
        })?;
    }
    Ok(())
}

fn hvigor_env(tools: &DevEco) -> Vec<(String, String)> {
    let text = |path: PathBuf| path.to_string_lossy().to_string();
    let mut env = vec![
        ("DEVECO_SDK_HOME".to_string(), text(tools.deveco_sdk_home())),
        ("NODE_HOME".to_string(), text(tools.node_home())),
    ];
    // Signing runs DevEco's Java; a JAVA_HOME the caller chose stands.
    if std::env::var_os("JAVA_HOME").is_none() && tools.java().is_file() {
        let java_home = tools.java_home();
        let mut path = vec![java_home.join("bin")];
        path.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
        if let Ok(path) = std::env::join_paths(path) {
            env.push(("PATH".to_string(), path.to_string_lossy().to_string()));
        }
        env.push(("JAVA_HOME".to_string(), text(java_home)));
    }
    env
}

fn hvigor(tools: &DevEco, project: &Path, task: &[&str]) -> Result<(), String> {
    let node = existing_file(tools.node(), "DevEco's node")?;
    let hvigor = existing_file(tools.hvigor(), "DevEco's hvigor")?;
    let (node, hvigor) = (node.to_string_lossy(), hvigor.to_string_lossy());
    let mut args = vec![hvigor.as_ref()];
    args.extend_from_slice(task);
    args.push("--no-daemon");
    println!("{node} {}", args.join(" "));
    let env = hvigor_env(tools);
    let env: Vec<_> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    shell_env(&env, project, &node, &args)
}

fn assemble_hap(tools: &DevEco, project: &Path) -> Result<(), String> {
    hvigor(tools, project, &["clean"])?;
    hvigor(
        tools,
        project,
        &[
            "assembleHap",
            "--mode",
            "module",
            "-p",
            "product=default",
            "-p",
            "buildMode=release",
        ],
    )
}

/// Assembles the HAP, signed with the caller's configuration when one is given. That file
/// holds passwords: it has to be outside the checkout, it is never printed, and the staged
/// build profile has it only while hvigor runs (`SignedProfile`).
fn build_hap(tools: &DevEco, project: &Path, signing_config: Option<&Path>) -> Result<(), String> {
    let Some(signing_config) = signing_config else {
        return assemble_hap(tools, project);
    };
    let cwd = std::env::current_dir().unwrap();
    if is_inside(signing_config, checkout_root(&cwd)) {
        return Err("keep the signing configuration outside the checkout".to_string());
    }
    let configs = fs::read_to_string(signing_config)
        .map_err(|error| format!("cannot read the signing configuration: {error}"))?;
    let signed = SignedProfile::write(project, &configs)?;
    let assembled = assemble_hap(tools, project);
    // whether hvigor worked or not; its error is the one to report when both failed
    let restored = signed.restore();
    assembled.and(restored)
}

pub fn cdylib(tools: &DevEco, request: &Request) -> Result<(), String> {
    rust_build(tools, request).map(|_| ())
}

pub fn deveco(tools: &DevEco, request: &Request) -> Result<(), String> {
    let build_crate = build_crate(&request.cargo_args)?;
    let font_manifest = rust_build(tools, request)?;
    let project = project_dir(&std::env::current_dir().unwrap(), build_crate);
    create_project(&project, request)?;
    stage_launch_gate(&project, request.forward_launch_parameters)?;
    stage_app(&project, request, &font_manifest)?;
    println!("DevEco project: {}", project.display());
    Ok(())
}

pub fn build(tools: &DevEco, request: &Request) -> Result<(), String> {
    let build_crate = build_crate(&request.cargo_args)?;
    let project = existing_project(&std::env::current_dir().unwrap(), build_crate)?;
    // Both before the library's build, which takes minutes and can fail: a signing
    // configuration that a build cut short left behind goes first of all, and an ability
    // whose gate cannot be set is refused at once.
    if restore_unsigned_profile(&project)? {
        println!(
            "Took out the signing configuration an earlier build left in {}",
            project.join(PROFILE_FILE).display()
        );
    }
    stage_launch_gate(&project, request.forward_launch_parameters)?;
    let font_manifest = rust_build(tools, request)?;
    stage_app(&project, request, &font_manifest)?;
    build_hap(tools, &project, request.signing_config.as_deref())
}

fn hdc(tools: &DevEco, request: &Request, cwd: &Path, args: &[&str]) -> Result<(), String> {
    let hdc = existing_file(tools.hdc(), "the OpenHarmony SDK's hdc")?;
    let mut hdc_args = Vec::new();
    if let Some(remote) = &request.hdc_remote {
        hdc_args.extend(["-s", remote.as_str()]);
    }
    hdc_args.extend_from_slice(args);
    println!("hdc {}", hdc_args.join(" "));
    shell(cwd, &hdc.to_string_lossy(), &hdc_args)
}

pub fn run(tools: &DevEco, request: &Request) -> Result<(), String> {
    build(tools, request)?;
    let build_crate = build_crate(&request.cargo_args)?;
    let project = existing_project(&std::env::current_dir().unwrap(), build_crate)?;

    let hap = hap_path(&project, true);
    if !hap.is_file() {
        let unsigned = if hap_path(&project, false).is_file() {
            " (only an unsigned HAP was assembled)"
        } else {
            ""
        };
        return Err(format!(
            "no signed HAP at {}{unsigned}: sign the project in DevEco Studio or pass --signing-config",
            hap.display()
        ));
    }
    let bundle = staged_bundle_name(&read_text(&project.join("AppScope").join("app.json5"))?)
        .ok_or("the staged AppScope/app.json5 has no bundleName")?;
    let staging = format!("data/local/tmp/{}", crate_dir_name(build_crate));
    let on_device = |args: &[&str]| hdc(tools, request, &project, args);

    // (not running is not an error)
    let _ = on_device(&["shell", "aa", "force-stop", &bundle]);
    let _ = on_device(&["shell", "rm", "-rf", &staging]);
    on_device(&["shell", "mkdir", &staging])?;
    on_device(&["file", "send", &hap.to_string_lossy(), &staging])?;
    on_device(&["shell", "bm", "install", "-p", &staging])?;
    on_device(&["shell", "rm", "-rf", &staging])?;
    on_device(&["shell", "aa", "start", "-a", "EntryAbility", "-b", &bundle])
}

/// The device's log; the app's lines carry the tag `makepad`.
pub fn hilog(tools: &DevEco, request: &Request) -> Result<(), String> {
    hdc(tools, request, &std::env::current_dir().unwrap(), &["hilog"])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The template as it is in this checkout: the edits below are made to these files.
    const ABILITY: &str =
        include_str!("../../../open_harmony/deveco/entry/src/main/ets/entryability/EntryAbility.ets");
    const BUILD_PROFILE: &str = include_str!("../../../open_harmony/deveco/build-profile.json5");
    const APP_JSON: &str = include_str!("../../../open_harmony/deveco/AppScope/app.json5");
    const LABELS: [&str; 4] = [
        include_str!("../../../open_harmony/deveco/AppScope/resources/base/element/string.json"),
        include_str!("../../../open_harmony/deveco/entry/src/main/resources/base/element/string.json"),
        include_str!("../../../open_harmony/deveco/entry/src/main/resources/en_US/element/string.json"),
        include_str!("../../../open_harmony/deveco/entry/src/main/resources/zh_CN/element/string.json"),
    ];

    #[test]
    fn resources_are_staged_where_the_app_reads_them() {
        let project = Path::new("/work/target/makepad-open-harmony/my_app");
        assert_eq!(
            project_dir(Path::new("/work"), "my-app"),
            project.to_path_buf()
        );
        assert_eq!(
            raw_crate_dir(project, "makepad-widgets", "resources"),
            project.join("entry/src/main/resources/rawfile/makepad/makepad_widgets/resources")
        );
        assert_eq!(
            raw_crate_dir(project, "my-app", "fonts"),
            project.join("entry/src/main/resources/rawfile/makepad/my_app/fonts")
        );
        // the raw file's name under `rawfile/makepad` is the name the font manifest lists
        assert_eq!(
            logical_prefix("makepad-widgets", "resources"),
            "makepad_widgets/resources"
        );
    }

    #[test]
    fn the_library_is_staged_as_the_module_the_ability_imports() {
        let project = Path::new("/work/target/makepad-open-harmony/my_app");
        assert_eq!(
            staged_library(project, OpenHarmonyTarget::Aarch64),
            project.join("entry/libs/arm64-v8a/libmakepad.so")
        );
        assert_eq!(
            staged_library(project, OpenHarmonyTarget::X86_64),
            project.join("entry/libs/x86_64/libmakepad.so")
        );
        assert!(ABILITY.contains("import makepad from 'libmakepad.so';"));
        assert_eq!(
            built_library(Path::new("/work/target"), OpenHarmonyTarget::Aarch64, "release", "my-app"),
            Path::new("/work/target/aarch64-unknown-linux-ohos/release/libmy_app.so")
        );
    }

    #[test]
    fn the_hap_is_the_template_modules_output() {
        let project = Path::new("/p");
        assert_eq!(
            hap_path(project, true),
            Path::new("/p/entry/build/default/outputs/default/makepad-default-signed.hap")
        );
        assert!(hap_path(project, false).ends_with("makepad-default-unsigned.hap"));
        assert!(BUILD_PROFILE.contains("\"name\": \"makepad\""));
    }

    #[test]
    fn the_template_forwards_no_launch_parameters() {
        assert_eq!(ABILITY.matches(GATE_CLOSED).count(), 1);
        assert_eq!(ABILITY.matches(GATE_OPEN).count(), 0);
        assert_eq!(with_launch_gate(ABILITY, false), Ok(None));
    }

    #[test]
    fn a_development_build_opens_the_gate_and_the_next_build_closes_it() {
        let open = with_launch_gate(ABILITY, true).unwrap().unwrap();
        assert_eq!(open.matches(GATE_OPEN).count(), 1);
        assert_eq!(open.matches(GATE_CLOSED).count(), 0);
        assert_eq!(with_launch_gate(&open, true), Ok(None));

        let closed = with_launch_gate(&open, false).unwrap().unwrap();
        assert_eq!(closed, ABILITY);
    }

    #[test]
    fn an_ability_whose_gate_is_not_the_templates_is_refused() {
        assert!(ABILITY.contains(ABILITY_START));
        let refused = |ability: &str, forward: bool| {
            let error = with_launch_gate(ability, forward).unwrap_err();
            assert!(error.contains(ABILITY_FILE), "the error names the file: {error}");
            error
        };
        // An open gate that a hand edit or a reformat changed is still open: a build that
        // forwards nothing must not leave it as it is.
        let reformatted = ABILITY.replace(GATE_CLOSED, "const FORWARD_LAUNCH_PARAMETERS = true;");
        let removed = ABILITY.replace(GATE_CLOSED, "");
        let twice = format!("{ABILITY}\n{GATE_CLOSED}\n");
        let both = format!("{ABILITY}\n{GATE_OPEN}\n");
        for ability in [&reformatted, &removed, &twice, &both] {
            assert!(refused(ability, false).contains("cannot tell whether launch parameters are forwarded"));
            refused(ability, true);
        }
        // What starts no app has nothing to pass launch parameters to.
        let no_app = removed.replace(ABILITY_START, "start(");
        assert_eq!(with_launch_gate(&no_app, false), Ok(None));
        assert!(with_launch_gate(&no_app, true).is_err());
    }

    #[test]
    fn only_a_forwarding_build_compiles_the_library_to_take_launch_parameters() {
        let signal = |forward: bool| {
            let command = cargo_command(&[], forward, Path::new("."), &["run"]);
            let set: Vec<_> = command
                .get_envs()
                .filter(|(name, _)| *name == FORWARD_LAUNCH_ENV)
                .map(|(_, value)| value.map(|value| value.to_owned()))
                .collect();
            set
        };
        assert_eq!(signal(true), vec![Some("1".into())]);
        // taken out of what the build inherits, not merely left unset
        assert_eq!(signal(false), vec![None]);
        // the library reads this very variable, and takes nothing but "1" for yes
        let shell = include_str!("../../../../platform/hal/src/backend/ohos/napi.rs");
        assert!(shell.contains(&format!("option_env!(\"{FORWARD_LAUNCH_ENV}\") == Some(\"1\")")));
    }

    #[test]
    fn the_template_is_named_for_the_app() {
        let named = replace_once(
            APP_JSON,
            TEMPLATE_BUNDLE_NAME,
            "\"bundleName\": \"dev.makepad.my_app\"",
            "app.json5",
        )
        .unwrap();
        assert_eq!(staged_bundle_name(&named).as_deref(), Some("dev.makepad.my_app"));
        assert_eq!(staged_bundle_name(APP_JSON).as_deref(), Some("dev.makepad.app"));
        for labels in LABELS {
            assert_eq!(labels.matches(TEMPLATE_LABEL).count(), 1);
        }
    }

    #[test]
    fn replace_once_refuses_a_missing_or_repeated_line() {
        assert_eq!(replace_once("a b c", "b", "x", "f"), Ok("a x c".to_string()));
        assert!(replace_once("a c", "b", "x", "f").is_err());
        assert!(replace_once("b b", "b", "x", "f").is_err());
    }

    #[test]
    fn labels_are_json_strings() {
        assert_eq!(json_string("My App"), "\"My App\"");
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }

    #[test]
    fn a_signing_configuration_replaces_the_empty_one_only() {
        let configs = "[{\"name\": \"default\"}]\n";
        let signed = with_signing_configs(BUILD_PROFILE, configs).unwrap();
        assert!(signed.contains("\"signingConfigs\": [{\"name\": \"default\"}],"));
        assert!(!signed.contains(NO_SIGNING));
        // a project signed in DevEco Studio keeps its own, and is not told to keep it
        let error = with_signing_configs(&signed, configs).unwrap_err();
        assert!(error.contains("has a signing configuration of its own"));
        assert!(!error.contains("default"));
        assert!(with_signing_configs(BUILD_PROFILE, "{\"name\": \"default\"}").is_err());
    }

    #[test]
    fn a_signing_configuration_leaves_the_staged_project_on_every_way_out() {
        let project = std::env::temp_dir().join(format!("makepad-ohos-signing-{}", std::process::id()));
        fs::create_dir_all(&project).unwrap();
        let (profile, kept) = (project.join(PROFILE_FILE), project.join(UNSIGNED_PROFILE_FILE));
        fs::write(&profile, BUILD_PROFILE).unwrap();
        let configs = "[{\"name\": \"default\"}]";
        let staged = || fs::read_to_string(&profile).unwrap();

        // while hvigor runs the profile is signed and the unsigned copy marks it
        let signed = SignedProfile::write(&project, configs).unwrap();
        assert!(staged().contains("\"name\": \"default\""));
        assert_eq!(fs::read_to_string(&kept).unwrap(), BUILD_PROFILE);
        // the build's normal end
        signed.restore().unwrap();
        assert_eq!(staged(), BUILD_PROFILE, "restored after the build");
        assert!(!kept.exists());

        // an early return (the guard is dropped)
        drop(SignedProfile::write(&project, configs).unwrap());
        assert_eq!(staged(), BUILD_PROFILE, "restored on an early return");

        // a panic while the profile is signed
        let panicked = std::panic::catch_unwind(|| {
            let _signed = SignedProfile::write(&project, configs).unwrap();
            panic!("hvigor's caller failed");
        });
        assert!(panicked.is_err());
        assert_eq!(staged(), BUILD_PROFILE, "restored on a panic");

        // a killed packager restores nothing: the next build finds the mark and does
        std::mem::forget(SignedProfile::write(&project, configs).unwrap());
        assert!(staged().contains("\"name\": \"default\""));
        assert_eq!(restore_unsigned_profile(&project), Ok(true));
        assert_eq!(staged(), BUILD_PROFILE, "restored by the next build");
        assert!(!kept.exists());
        assert_eq!(restore_unsigned_profile(&project), Ok(false));

        // a profile with a configuration of its own is refused before anything is written
        fs::write(&profile, staged().replace(NO_SIGNING, "\"signingConfigs\": [{}]")).unwrap();
        assert!(SignedProfile::write(&project, configs).is_err());
        assert!(!kept.exists());
        fs::remove_dir_all(&project).unwrap();
    }

    #[test]
    fn a_bundle_name_is_read_from_the_staged_project() {
        assert_eq!(
            staged_bundle_name("{ \"app\": { \"bundleName\" : \"com.example.app\", } }").as_deref(),
            Some("com.example.app")
        );
        assert_eq!(staged_bundle_name("{ \"app\": {} }"), None);
        assert_eq!(staged_bundle_name("{ \"bundleName\": \"\" }"), None);
    }

    #[test]
    fn a_signing_configuration_inside_the_checkout_is_seen() {
        let root = std::env::temp_dir().join(format!("makepad-ohos-checkout-{}", std::process::id()));
        let nested = root.join("phone").join("keys");
        fs::create_dir_all(&nested).unwrap();
        // (a worktree's `.git` is a file)
        fs::write(root.join(".git"), "gitdir: elsewhere\n").unwrap();
        fs::write(nested.join("signing.json"), "[]").unwrap();

        assert_eq!(checkout_root(&root.join("phone")), root);
        assert!(is_inside(&nested.join("signing.json"), checkout_root(&root.join("phone"))));
        assert!(!is_inside(&std::env::temp_dir(), &root));
        // a file that does not exist is in no checkout; reading it fails later
        assert!(!is_inside(&nested.join("missing.json"), &root));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn only_a_plain_package_name_names_directories() {
        let args = |name: &str| vec!["-p".to_string(), name.to_string()];
        assert_eq!(build_crate(&args("my-app_2")), Ok("my-app_2"));
        for bad in ["..", "a/b", "a b", "a;b", "."] {
            assert!(build_crate(&args(bad)).is_err(), "{bad:?}");
        }
    }
}
