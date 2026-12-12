//! Where a DevEco Studio installation keeps the tools a HAP is built with. Nothing is
//! downloaded here: the OpenHarmony SDK, hvigor, node, the Java runtime and hdc are DevEco's.
use super::{HostOs, OpenHarmonyTarget};
use crate::makepad_shell::*;
use std::path::{Path, PathBuf};

/// The Rust toolchain an OpenHarmony library is built with. The targets are tier 2, so the
/// stable channel has them; naming it keeps a crate's own toolchain file out of the build.
pub const RUST_CHANNEL: &str = "stable";

/// One DevEco Studio installation (`--deveco-home`; on macOS the app's `Contents`).
pub struct DevEco {
    home: PathBuf,
    host_os: HostOs,
}

impl DevEco {
    pub fn new(home: &Path, host_os: HostOs) -> Self {
        Self {
            home: home.to_path_buf(),
            host_os,
        }
    }

    fn host_file(&self, name: &str, windows_extension: &str) -> String {
        match self.host_os {
            HostOs::Windows => format!("{name}.{windows_extension}"),
            HostOs::Macos | HostOs::Linux => name.to_string(),
        }
    }

    /// What hvigor reads as `DEVECO_SDK_HOME`.
    pub fn deveco_sdk_home(&self) -> PathBuf {
        self.home.join("sdk")
    }

    /// The OpenHarmony SDK: its clang links the app's library, its hdc reaches the device.
    pub fn sdk_home(&self) -> PathBuf {
        self.deveco_sdk_home().join("default").join("openharmony")
    }

    fn llvm_bin(&self) -> PathBuf {
        self.sdk_home().join("native").join("llvm").join("bin")
    }

    /// The SDK's clang for `target`, which is the linker too. On Windows the SDK names its
    /// wrappers `.cmd`.
    pub fn clang(&self, target: OpenHarmonyTarget) -> PathBuf {
        self.llvm_bin()
            .join(self.host_file(&format!("{}-clang", target.triple()), "cmd"))
    }

    pub fn clangpp(&self, target: OpenHarmonyTarget) -> PathBuf {
        self.llvm_bin()
            .join(self.host_file(&format!("{}-clang++", target.triple()), "cmd"))
    }

    pub fn llvm_ar(&self) -> PathBuf {
        self.llvm_bin().join(self.host_file("llvm-ar", "exe"))
    }

    pub fn llvm_ranlib(&self) -> PathBuf {
        self.llvm_bin().join(self.host_file("llvm-ranlib", "exe"))
    }

    pub fn hdc(&self) -> PathBuf {
        self.sdk_home()
            .join("toolchains")
            .join(self.host_file("hdc", "exe"))
    }

    fn tools(&self) -> PathBuf {
        match self.host_os {
            // (the Linux command line tools have no `tools` level of their own)
            HostOs::Linux => self.home.clone(),
            HostOs::Macos | HostOs::Windows => self.home.join("tools"),
        }
    }

    pub fn node_home(&self) -> PathBuf {
        match self.host_os {
            HostOs::Linux => self.home.join("tool").join("node"),
            HostOs::Macos | HostOs::Windows => self.tools().join("node"),
        }
    }

    pub fn node(&self) -> PathBuf {
        match self.host_os {
            HostOs::Windows => self.node_home().join("node.exe"),
            HostOs::Macos | HostOs::Linux => self.node_home().join("bin").join("node"),
        }
    }

    pub fn hvigor(&self) -> PathBuf {
        self.tools().join("hvigor").join("bin").join("hvigorw.js")
    }

    /// DevEco's own Java runtime, which hvigor signs a HAP with.
    pub fn java_home(&self) -> PathBuf {
        match self.host_os {
            HostOs::Macos => self.home.join("jbr").join("Contents").join("Home"),
            HostOs::Linux | HostOs::Windows => self.home.join("jbr"),
        }
    }

    pub fn java(&self) -> PathBuf {
        self.java_home()
            .join("bin")
            .join(self.host_file("java", "exe"))
    }
}

/// `path` when it is a file, or the error that says which tool of DevEco's is missing.
pub fn existing_file(path: PathBuf, what: &str) -> Result<PathBuf, String> {
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "{what} not found at {}; check --deveco-home",
            path.display()
        ))
    }
}

pub fn rustup_toolchain_install(targets: &[OpenHarmonyTarget]) -> Result<(), String> {
    let cwd = std::env::current_dir().unwrap();
    for target in targets {
        let triple = target.triple();
        println!("Adding the Rust target '{triple}' to the {RUST_CHANNEL} toolchain...");
        shell_env(
            &[],
            &cwd,
            "rustup",
            &["target", "add", triple, "--toolchain", RUST_CHANNEL],
        )?;
    }
    println!("Finished installing the OpenHarmony (ohos) Rust targets.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_tools_sit_under_the_app_contents() {
        let deveco = DevEco::new(Path::new("/deveco"), HostOs::Macos);
        let target = OpenHarmonyTarget::Aarch64;
        assert_eq!(
            deveco.clang(target),
            Path::new("/deveco/sdk/default/openharmony/native/llvm/bin/aarch64-unknown-linux-ohos-clang")
        );
        assert_eq!(
            deveco.hdc(),
            Path::new("/deveco/sdk/default/openharmony/toolchains/hdc")
        );
        assert_eq!(deveco.node(), Path::new("/deveco/tools/node/bin/node"));
        assert_eq!(
            deveco.hvigor(),
            Path::new("/deveco/tools/hvigor/bin/hvigorw.js")
        );
        assert_eq!(
            deveco.java(),
            Path::new("/deveco/jbr/Contents/Home/bin/java")
        );
    }

    #[test]
    fn linux_and_windows_layouts_differ_where_devecos_do() {
        let linux = DevEco::new(Path::new("/deveco"), HostOs::Linux);
        assert_eq!(linux.node(), Path::new("/deveco/tool/node/bin/node"));
        assert_eq!(linux.hvigor(), Path::new("/deveco/hvigor/bin/hvigorw.js"));
        assert_eq!(linux.java(), Path::new("/deveco/jbr/bin/java"));

        let windows = DevEco::new(Path::new("deveco"), HostOs::Windows);
        let target = OpenHarmonyTarget::X86_64;
        assert!(windows
            .clang(target)
            .ends_with("x86_64-unknown-linux-ohos-clang.cmd"));
        assert!(windows.llvm_ar().ends_with("llvm-ar.exe"));
        assert!(windows.hdc().ends_with("hdc.exe"));
        assert!(windows.node().ends_with("node.exe"));
    }

    #[test]
    fn a_missing_tool_names_what_was_looked_for() {
        let error = existing_file(PathBuf::from("/nonexistent/hdc"), "hdc").unwrap_err();
        assert!(error.contains("hdc not found at /nonexistent/hdc"));
    }
}
