//! `cargo makepad ohos`: an app as an OpenHarmony HAP. The app's library is built for the
//! OpenHarmony target and staged, with every crate's resources, into a DevEco project made
//! from the template in `tools/open_harmony/deveco`. DevEco's hvigor assembles the HAP and
//! its hdc installs and starts it.
use std::path::PathBuf;

mod compile;
mod sdk;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostOs {
    Windows,
    Macos,
    Linux,
}

impl HostOs {
    fn current() -> Result<Self, String> {
        if cfg!(target_os = "windows") {
            Ok(Self::Windows)
        } else if cfg!(target_os = "macos") {
            Ok(Self::Macos)
        } else if cfg!(target_os = "linux") {
            Ok(Self::Linux)
        } else {
            Err("OpenHarmony apps are built on Windows, macOS or Linux".to_string())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OpenHarmonyTarget {
    Aarch64,
    X86_64,
}

impl OpenHarmonyTarget {
    pub fn triple(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64-unknown-linux-ohos",
            Self::X86_64 => "x86_64-unknown-linux-ohos",
        }
    }

    /// The directory of a HAP's native libraries for this target (`entry/libs/<abi>`).
    pub fn abi(self) -> &'static str {
        match self {
            Self::Aarch64 => "arm64-v8a",
            Self::X86_64 => "x86_64",
        }
    }

    fn from_arch(arch: &str) -> Result<Self, String> {
        match arch.trim().to_lowercase().as_str() {
            "aarch64" => Ok(Self::Aarch64),
            "x86_64" => Ok(Self::X86_64),
            _ => Err(format!(
                "Invalid --arch argument: '{arch}' (aarch64 or x86_64)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    InstallToolchain,
    /// Builds the library and makes the DevEco project anew from the template.
    Deveco,
    /// Builds the library, stages it and the resources, and assembles the HAP.
    Build,
    /// `Build`, then installs the HAP on the device and starts it.
    Run,
    /// Builds the library only.
    Cdylib,
    Hilog,
}

impl Command {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "install-toolchain" | "toolchain-install" => Self::InstallToolchain,
            "deveco" => Self::Deveco,
            "build" => Self::Build,
            "run" => Self::Run,
            "cdylib" => Self::Cdylib,
            "hilog" => Self::Hilog,
            _ => return None,
        })
    }
}

/// What `cargo makepad ohos [options] <command> <cargo args>` asked for.
#[derive(Debug, PartialEq)]
pub struct Request {
    pub command: Command,
    pub cargo_args: Vec<String>,
    pub targets: Vec<OpenHarmonyTarget>,
    pub deveco_home: Option<PathBuf>,
    /// The hdc server to reach the device through (`hdc -s`).
    pub hdc_remote: Option<String>,
    pub bundle_name: Option<String>,
    pub app_label: Option<String>,
    /// A file outside the checkout with the DevEco `signingConfigs` array to sign the HAP with.
    pub signing_config: Option<PathBuf>,
    /// A development build: the staged ability passes `makepad.*` launch parameters on to the
    /// app as its `MAKEPAD_*` environment. Off, the ability passes nothing on.
    pub forward_launch_parameters: bool,
}

/// A bundle name is dot-separated segments of letters, digits and `_`, each starting with a
/// letter, as the system requires.
fn is_bundle_name(name: &str) -> bool {
    let segment = |segment: &str| {
        let mut chars = segment.chars();
        chars.next().is_some_and(|first| first.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    name.split('.').count() >= 2 && name.split('.').all(segment)
}

/// The options come before the command, the cargo arguments after it. `env` answers for
/// `DEVECO_HOME` and `HDC_REMOTE`, which stand in for options not given.
pub fn parse_request(args: &[String], env: impl Fn(&str) -> Option<String>) -> Result<Request, String> {
    let mut targets = Vec::new();
    let mut deveco_home = None;
    let mut hdc_remote = None;
    let mut bundle_name = None;
    let mut app_label = None;
    let mut signing_config = None;
    let mut forward_launch_parameters = false;

    let mut command_at = args.len();
    for (i, arg) in args.iter().enumerate() {
        if let Some(home) = arg.strip_prefix("--deveco-home=") {
            deveco_home = Some(PathBuf::from(home));
        } else if let Some(archs) = arg.strip_prefix("--arch=") {
            for arch in archs.split(',') {
                let target = OpenHarmonyTarget::from_arch(arch)?;
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
        } else if let Some(remote) = arg.strip_prefix("--remote=") {
            hdc_remote = Some(remote.to_string());
        } else if let Some(name) = arg.strip_prefix("--bundle-name=") {
            if !is_bundle_name(name) {
                return Err(format!("Invalid --bundle-name argument: '{name}'"));
            }
            bundle_name = Some(name.to_string());
        } else if let Some(label) = arg.strip_prefix("--app-label=") {
            if label.is_empty() {
                return Err("--app-label is empty".to_string());
            }
            app_label = Some(label.to_string());
        } else if let Some(path) = arg.strip_prefix("--signing-config=") {
            signing_config = Some(PathBuf::from(path));
        } else if arg == "--forward-launch-parameters" {
            forward_launch_parameters = true;
        } else if arg.starts_with('-') {
            return Err(format!("{arg} is not a valid ohos option"));
        } else {
            command_at = i;
            break;
        }
    }
    let Some(name) = args.get(command_at) else {
        return Err("not enough arguments; expected an ohos command".to_string());
    };
    let command =
        Command::from_name(name).ok_or_else(|| format!("{name} is not a valid ohos command"))?;

    // What only one command acts on is refused by the others, not dropped.
    if (bundle_name.is_some() || app_label.is_some()) && command != Command::Deveco {
        return Err(
            "--bundle-name and --app-label name the project that `deveco` creates; pass them to it"
                .to_string(),
        );
    }
    if signing_config.is_some() && !matches!(command, Command::Build | Command::Run) {
        return Err("--signing-config signs the HAP that `build` or `run` assembles".to_string());
    }
    if forward_launch_parameters && !matches!(command, Command::Deveco | Command::Build | Command::Run) {
        return Err(
            "--forward-launch-parameters applies to the project that `deveco`, `build` or `run` stages"
                .to_string(),
        );
    }

    if targets.is_empty() {
        // (the phones; an emulator on an Intel host asks for x86_64)
        targets.push(OpenHarmonyTarget::Aarch64);
    }
    Ok(Request {
        command,
        cargo_args: args[command_at + 1..].to_vec(),
        targets,
        deveco_home: deveco_home.or_else(|| env("DEVECO_HOME").map(PathBuf::from)),
        hdc_remote: hdc_remote.or_else(|| env("HDC_REMOTE")),
        bundle_name,
        app_label,
        signing_config,
        forward_launch_parameters,
    })
}

pub fn handle_open_harmony(args: &[String]) -> Result<(), String> {
    let request = parse_request(args, |name| {
        std::env::var(name).ok().filter(|value| !value.is_empty())
    })?;
    if request.command == Command::InstallToolchain {
        return sdk::rustup_toolchain_install(&request.targets);
    }
    let Some(home) = &request.deveco_home else {
        return Err("--deveco-home is not specified (or set DEVECO_HOME)".to_string());
    };
    let deveco = sdk::DevEco::new(home, HostOs::current()?);
    match request.command {
        Command::InstallToolchain => Ok(()),
        Command::Deveco => compile::deveco(&deveco, &request),
        Command::Build => compile::build(&deveco, &request),
        Command::Run => compile::run(&deveco, &request),
        Command::Cdylib => compile::cdylib(&deveco, &request),
        Command::Hilog => compile::hilog(&deveco, &request),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| arg.to_string()).collect()
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn options_come_before_the_command_and_cargo_args_after() {
        let request = parse_request(
            &args(&["--deveco-home=/deveco", "--arch=aarch64", "build", "-p", "app", "--release"]),
            no_env,
        )
        .unwrap();
        assert_eq!(request.command, Command::Build);
        assert_eq!(request.cargo_args, args(&["-p", "app", "--release"]));
        assert_eq!(request.targets, vec![OpenHarmonyTarget::Aarch64]);
        assert_eq!(request.deveco_home, Some(PathBuf::from("/deveco")));
        assert!(!request.forward_launch_parameters);
    }

    #[test]
    fn the_phone_target_is_the_default() {
        let request = parse_request(&args(&["deveco", "-p", "app"]), no_env).unwrap();
        assert_eq!(request.targets, vec![OpenHarmonyTarget::Aarch64]);
        assert_eq!(request.targets[0].abi(), "arm64-v8a");
    }

    #[test]
    fn arch_takes_a_list_once_each() {
        let request = parse_request(
            &args(&["--arch=x86_64,aarch64", "--arch=X86_64", "cdylib", "-p", "app"]),
            no_env,
        )
        .unwrap();
        assert_eq!(
            request.targets,
            vec![OpenHarmonyTarget::X86_64, OpenHarmonyTarget::Aarch64]
        );
        assert!(parse_request(&args(&["--arch=riscv64", "build"]), no_env).is_err());
    }

    #[test]
    fn the_environment_stands_in_for_missing_options_only() {
        let env = |name: &str| match name {
            "DEVECO_HOME" => Some("/from-env".to_string()),
            "HDC_REMOTE" => Some("env-host:1".to_string()),
            _ => None,
        };
        let request = parse_request(&args(&["hilog"]), env).unwrap();
        assert_eq!(request.deveco_home, Some(PathBuf::from("/from-env")));
        assert_eq!(request.hdc_remote.as_deref(), Some("env-host:1"));

        let request = parse_request(
            &args(&["--deveco-home=/given", "--remote=given-host:2", "hilog"]),
            env,
        )
        .unwrap();
        assert_eq!(request.deveco_home, Some(PathBuf::from("/given")));
        assert_eq!(request.hdc_remote.as_deref(), Some("given-host:2"));
    }

    #[test]
    fn a_cargo_argument_after_the_command_is_not_an_option() {
        let request = parse_request(
            &args(&["run", "-p", "app", "--forward-launch-parameters"]),
            no_env,
        )
        .unwrap();
        assert!(!request.forward_launch_parameters);
        assert_eq!(
            request.cargo_args,
            args(&["-p", "app", "--forward-launch-parameters"])
        );
    }

    #[test]
    fn launch_parameters_are_forwarded_only_when_asked() {
        for command in ["deveco", "build", "run"] {
            let request =
                parse_request(&args(&["--forward-launch-parameters", command, "-p", "app"]), no_env)
                    .unwrap();
            assert!(request.forward_launch_parameters);
            let request = parse_request(&args(&[command, "-p", "app"]), no_env).unwrap();
            assert!(!request.forward_launch_parameters);
        }
        assert!(parse_request(&args(&["--forward-launch-parameters", "hilog"]), no_env).is_err());
    }

    #[test]
    fn unknown_options_and_commands_are_errors() {
        assert!(parse_request(&args(&["--devco-home=/x", "build"]), no_env).is_err());
        assert!(parse_request(&args(&["package", "-p", "app"]), no_env).is_err());
        assert!(parse_request(&args(&["--arch=aarch64"]), no_env).is_err());
        assert!(parse_request(&[], no_env).is_err());
    }

    #[test]
    fn legacy_command_names_still_work() {
        for name in ["install-toolchain", "toolchain-install"] {
            let request = parse_request(&args(&[name]), no_env).unwrap();
            assert_eq!(request.command, Command::InstallToolchain);
        }
    }

    #[test]
    fn identity_options_belong_to_deveco() {
        let request = parse_request(
            &args(&["--bundle-name=dev.makepad.app_2", "--app-label=My App", "deveco", "-p", "app"]),
            no_env,
        )
        .unwrap();
        assert_eq!(request.bundle_name.as_deref(), Some("dev.makepad.app_2"));
        assert_eq!(request.app_label.as_deref(), Some("My App"));
        assert!(parse_request(&args(&["--bundle-name=dev.makepad.app", "build"]), no_env).is_err());
        assert!(parse_request(&args(&["--app-label=App", "run"]), no_env).is_err());
    }

    #[test]
    fn bundle_names_are_checked() {
        for bad in ["app", "dev..app", "dev.1app", "dev.app-x", "dev.app\"", ".dev.app", ""] {
            let option = format!("--bundle-name={bad}");
            assert!(
                parse_request(&args(&[&option, "deveco"]), no_env).is_err(),
                "{bad:?} was accepted"
            );
        }
    }

    #[test]
    fn signing_belongs_to_the_commands_that_assemble() {
        for command in ["build", "run"] {
            let request =
                parse_request(&args(&["--signing-config=/keys/signing.json", command]), no_env).unwrap();
            assert_eq!(
                request.signing_config,
                Some(PathBuf::from("/keys/signing.json"))
            );
        }
        assert!(parse_request(&args(&["--signing-config=/keys/signing.json", "deveco"]), no_env).is_err());
    }
}
