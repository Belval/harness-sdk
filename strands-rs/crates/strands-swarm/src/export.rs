//! Moving a run to another machine: `--export DIR` writes everything the swarm needs into one
//! directory, `--import DIR` puts it back on the new machine (`swarmctl export` / `import` wrap
//! both into one file and one command each).
//!
//! - `state.tar.gz`: the run's directory (agents, conversations, mail, jobs, schedules, args, env,
//!   the binary).
//! - `manifest.json`: each live agent's working directory, repo, branch, HEAD and dirty files;
//!   each repo's remotes.
//! - `repos/<n>.bundle`: every branch of each repo the agents use, so import can clone it.
//! - `worktrees/<agent>.patch` and `<agent>-untracked.tar.gz`: uncommitted work.
//! - `HOWTO.md`: how to bring the agents back ([`HOWTO`]).
//! - `memory.md`: the user's memory (`remember`), which lives outside the run's directory.
//! - `claude-code/`: each live agent's conversation as a Claude Code session
//!   ([`crate::claude_code`]), resumable with `claude --resume`.
//! - `rustfactory/`: the live work and rules in a rustfactory product's layout
//!   ([`crate::rustfactory`]).
//!
//! - `config/`: the swarm's config directory (`~/.config/strands-swarm`: MCP config,
//!   instructions, AWS config), backups left out.
//!
//! Agents keep absolute paths, so the new machine needs the same directory layout, or
//! `--import-rename /home/old=/home/new` to rewrite them in the state, history and config on the
//! way in.
//! Working directories outside git can be any size (a terabyte here): import copies them from the
//! old machine with rsync when given its host, skipping build output and the worktrees it
//! recreates from the bundles.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::state::SwarmState;

/// One live agent's place on disk.
#[derive(Debug, Serialize, Deserialize)]
pub struct AgentPlace {
    /// Agent id.
    pub id: String,
    /// Agent name.
    pub name: Option<String>,
    /// Where it works.
    pub dir: PathBuf,
    /// The repo's shared git dir (one for all its worktrees); `None` outside git.
    pub repo: Option<PathBuf>,
    /// The checkout (worktree) `dir` is in.
    pub top: Option<PathBuf>,
    /// Its checked-out branch (`HEAD` when detached).
    pub branch: Option<String>,
    /// Its HEAD commit.
    pub head: Option<String>,
    /// Lines of `git status --porcelain`.
    pub dirty: usize,
    /// What was saved of its uncommitted work, relative to the export.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub saved: Vec<String>,
}

/// One repo: its bundle and remotes.
#[derive(Debug, Serialize, Deserialize)]
pub struct Repo {
    /// The bundle, relative to the export; `None` when bundling failed (see `note`).
    pub bundle: Option<String>,
    /// `name url` per remote.
    #[serde(default)]
    pub remotes: Vec<(String, String)>,
    /// Why there is no bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// What `manifest.json` holds.
#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    /// Run name.
    pub run: String,
    /// When, RFC 3339.
    pub exported_at: String,
    /// The exporting binary.
    pub version: String,
    /// Live agents.
    pub agents: Vec<AgentPlace>,
    /// Shared git dir → its bundle.
    pub repos: BTreeMap<PathBuf, Repo>,
    /// Working directories outside git, outermost only, copied whole (but for build output and
    /// the checkouts inside them).
    pub not_in_git: Vec<PathBuf>,
    /// Working directories outside git that hold other agents' directories and whole repos (an
    /// agent at the workspace root): only their top-level files are copied.
    #[serde(default)]
    pub hubs: Vec<PathBuf>,
    /// Where `--export-dirs-to` uploaded the directories outside git (`s3://…`); import pulls
    /// them from there when given no source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirs_in: Option<String>,
}

/// Options of [`export`].
#[derive(Debug, Default, Clone)]
pub struct ExportOptions {
    /// Upload the directories outside git under this `s3://` prefix.
    pub dirs_to: Option<String>,
    /// More globs to leave out of them (`*/corpus/*`), as `aws s3 sync --exclude` takes.
    pub dirs_exclude: Vec<String>,
    /// The swarm's config directory to carry along ([`config_dir`]); `None` carries none.
    pub config: Option<PathBuf>,
}

/// The swarm's config directory, `~/.config/strands-swarm` (where the memory lives).
pub fn config_dir() -> Option<PathBuf> {
    crate::memory::Memory::default_path().and_then(|path| path.parent().map(Path::to_path_buf))
}

/// How to bring the agents back, in every export (`docs/moving.md`).
const HOWTO: &str = include_str!("../docs/moving.md");

fn io(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// Export the run in `run_dir` (saved as `saved`) into `dest`, which must not exist or be empty.
/// Returns a line per step for the user.
pub fn export(
    run_dir: &Path,
    saved: &SwarmState,
    dest: &Path,
    options: &ExportOptions,
) -> Result<Vec<String>, String> {
    if dest.exists() && std::fs::read_dir(dest).map_err(io)?.next().is_some() {
        return Err(format!("{} is not empty", dest.display()));
    }
    for sub in ["repos", "worktrees"] {
        std::fs::create_dir_all(dest.join(sub)).map_err(io)?;
    }
    let mut lines = Vec::new();
    let run = run_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent = run_dir.parent().ok_or("the run directory has no parent")?;
    let state = dest.join("state.tar.gz");
    // 1: "some files changed while being read", expected of a live run.
    let tar = Command::new("tar")
        .arg("-C")
        .arg(parent)
        .args(["--warning=no-file-changed", "--exclude=*.tmp*", "-czf"])
        .arg(&state)
        .arg(&run)
        .status()
        .map_err(|e| format!("tar: {e}"))?;
    if !matches!(tar.code(), Some(0 | 1)) {
        return Err(format!("tar of {} failed: {tar}", run_dir.display()));
    }
    lines.push(format!("state: {} ({})", state.display(), size(&state)));

    let live = saved.agents.iter().filter(|agent| agent.status != "cancelled");
    let mut agents: Vec<AgentPlace> = live
        .map(|a| place(&a.id, a.name.clone(), a.workdir.as_ref().unwrap_or(&a.cwd)))
        .collect();
    let mut repos = BTreeMap::new();
    let shared: BTreeSet<PathBuf> = agents.iter().filter_map(|a| a.repo.clone()).collect();
    for (n, repo) in shared.into_iter().enumerate() {
        let file = format!("repos/{n}.bundle");
        let remotes = git(&repo, &["remote", "-v"]).unwrap_or_default();
        let remotes: BTreeSet<(String, String)> = remotes
            .lines()
            .filter_map(|line| {
                let mut words = line.split_whitespace();
                Some((words.next()?.to_owned(), words.next()?.to_owned()))
            })
            .collect();
        let entry = match bundle(&repo, &dest.join(&file)) {
            Ok(()) => {
                lines.push(format!(
                    "repo {}: {file} ({})",
                    repo.display(),
                    size(&dest.join(&file))
                ));
                Repo {
                    bundle: Some(file),
                    remotes: remotes.into_iter().collect(),
                    note: None,
                }
            }
            Err(why) => {
                lines.push(format!("repo {}: {why}", repo.display()));
                Repo {
                    bundle: None,
                    remotes: remotes.into_iter().collect(),
                    note: Some(why),
                }
            }
        };
        repos.insert(repo, entry);
    }
    for agent in agents.iter_mut().filter(|a| a.dirty > 0) {
        let Some(top) = agent.top.clone() else { continue };
        agent.saved = save_uncommitted(&top, &agent.id, dest);
        lines.push(format!(
            "{} ({}): {} uncommitted, saved {:?}",
            agent.id,
            top.display(),
            agent.dirty,
            agent.saved
        ));
    }
    let plain: BTreeSet<PathBuf> = agents
        .iter()
        .filter(|a| a.repo.is_none())
        .map(|a| a.dir.clone())
        .collect();
    let mains: BTreeSet<PathBuf> = repos.keys().map(|repo| main_checkout(repo)).collect();
    let (hubs, whole): (Vec<PathBuf>, Vec<PathBuf>) =
        plain.iter().cloned().partition(|dir| is_hub(dir, &plain, &mains));
    let mut manifest = Manifest {
        run,
        exported_at: chrono::Utc::now().to_rfc3339(),
        version: crate::version::display().to_owned(),
        not_in_git: outermost(whole.into_iter()),
        hubs,
        dirs_in: None,
        agents,
        repos,
    };
    if let Some(prefix) = &options.dirs_to {
        let prefix = prefix.trim_end_matches('/').to_owned();
        for (dir, shallow) in manifest.copies() {
            let skip = skips(&dir, &manifest.inner_checkouts(), shallow, &options.dirs_exclude);
            let mut sync = Command::new("aws");
            sync.args(["s3", "sync", "--only-show-errors"]).args(skip);
            sync.arg(format!("{}/", dir.display()))
                .arg(format!("{prefix}{}/", dir.display()));
            self::run(&mut sync).map_err(|e| format!("aws s3 sync {}: {e}", dir.display()))?;
            lines.push(format!("uploaded {} to {prefix}{}", dir.display(), dir.display()));
        }
        manifest.dirs_in = Some(prefix);
    }
    let json = serde_json::to_string_pretty(&manifest).map_err(io)?;
    std::fs::write(dest.join("manifest.json"), json).map_err(io)?;
    std::fs::write(dest.join("HOWTO.md"), HOWTO).map_err(io)?;
    // The user's memory lives outside the run's directory, in the config home.
    let memory = crate::memory::Memory::default_path()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .unwrap_or_default();
    std::fs::write(dest.join("memory.md"), &memory).map_err(io)?;
    if let Some(config) = &options.config {
        let copied = copy_config(config, &dest.join("config"))?;
        lines.push(format!("config: {copied} files from {}", config.display()));
    }
    let journal = std::fs::read_to_string(run_dir.join("journal.jsonl")).unwrap_or_default();
    let rf = dest.join("rustfactory");
    let line = crate::rustfactory::write(&rf, &manifest.run, saved, &manifest.agents, &journal, &memory)
        .map_err(|e| format!("rustfactory: {e}"))?;
    lines.push(line);
    let agents: Vec<(String, String, PathBuf)> = (manifest.agents.iter())
        .map(|a| {
            (
                a.id.clone(),
                a.name.clone().unwrap_or_else(|| a.id.clone()),
                a.dir.clone(),
            )
        })
        .collect();
    let sessions = crate::claude_code::write(&dest.join("claude-code"), run_dir, &agents)
        .map_err(|e| format!("claude-code: {e}"))?;
    lines.push(format!(
        "claude-code: {} sessions ({} messages); claude-code/SESSIONS.md says how to resume each",
        sessions.len(),
        sessions.iter().map(|s| s.messages).sum::<usize>()
    ));
    lines.push(format!(
        "{} live agents, {} repos; outside git (import copies them with --import-from): {}",
        manifest.agents.len(),
        manifest.repos.len(),
        manifest
            .not_in_git
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    Ok(lines)
}

/// Whether `dir` (outside git) holds other agents' directories and whole repos: an agent at the
/// workspace root, whose directory is everything (7 TB once), not its own work.
fn is_hub(dir: &Path, plain: &BTreeSet<PathBuf>, mains: &BTreeSet<PathBuf>) -> bool {
    let holds = |other: &PathBuf| other.as_path() != dir && other.starts_with(dir);
    plain.iter().any(holds) && mains.iter().any(holds)
}

impl Manifest {
    /// Each directory outside git to copy, and whether only its top-level files (a hub).
    pub fn copies(&self) -> Vec<(PathBuf, bool)> {
        let whole = self.not_in_git.iter().map(|d| (d.clone(), false));
        whole.chain(self.hubs.iter().map(|d| (d.clone(), true))).collect()
    }

    /// The checkouts (worktrees and main ones) import recreates from the bundles, so a copy of a
    /// directory around them leaves them out.
    fn inner_checkouts(&self) -> BTreeSet<PathBuf> {
        let tops = self.agents.iter().filter_map(|a| a.top.clone());
        tops.chain(self.repos.keys().map(|repo| main_checkout(repo)))
            .collect()
    }
}

/// `aws s3 sync --exclude` globs for copying `dir`: build output, the checkouts inside it, `more`,
/// and with `shallow` everything below its top level.
/// `aws s3 sync --exclude` globs for a denylist file (`--export-dirs-exclude-from`): one
/// gitignore-like glob per line (`#` comments and blank lines skipped), matching at any depth and
/// covering everything below a match. An aws glob's `*` spans `/`, so `x/**`, `**/x` and `x` all
/// become the four forms of `x`: itself, below it, and both under any directory.
pub fn exclude_globs(denylist: &str) -> Vec<String> {
    denylist
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .flat_map(|line| {
            let glob = line
                .trim_start_matches("**/")
                .trim_end_matches("/**")
                .trim_matches('/');
            let glob = glob.replace("**", "*");
            [
                glob.clone(),
                format!("{glob}/*"),
                format!("*/{glob}"),
                format!("*/{glob}/*"),
            ]
        })
        .collect()
}

fn skips(dir: &Path, checkouts: &BTreeSet<PathBuf>, shallow: bool, more: &[String]) -> Vec<String> {
    let mut globs: Vec<String> = [
        "target/*",
        "*/target/*",
        "target-*/*",
        "*/target-*/*",
        "node_modules/*",
        "*/node_modules/*",
    ]
    .map(String::from)
    .into();
    for top in checkouts {
        if let Ok(inner) = top.strip_prefix(dir) {
            if !inner.as_os_str().is_empty() {
                globs.push(format!("{}/*", inner.display()));
            }
        }
    }
    if shallow {
        globs.push("*/*".to_owned());
    }
    globs.extend(more.iter().cloned());
    globs
        .into_iter()
        .flat_map(|glob| ["--exclude".to_owned(), glob])
        .collect()
}

/// `dirs` without those inside another of them.
fn outermost(dirs: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let all: BTreeSet<PathBuf> = dirs.collect();
    let inside = |dir: &PathBuf| all.iter().any(|other| other != dir && dir.starts_with(other));
    all.iter().filter(|dir| !inside(dir)).cloned().collect()
}

/// Put an export back: the repos (cloned from their bundles where missing, else fetched into),
/// the agents' worktrees with their uncommitted work, the directories outside git (rsynced from
/// `from`, the old machine's ssh host, when given) and the run's state under `state_parent`.
///
/// `renames` (`from`, `to`) rewrite path prefixes in the manifest, the state, the memory and the
/// config, for a machine whose user or home differs; empty for the same layout. The export's
/// config files go into `config` ([`config_dir`]) unless already there.
pub fn import(
    src: &Path,
    state_parent: &Path,
    from: Option<&str>,
    renames: &[(String, String)],
    config: Option<&Path>,
) -> Result<Vec<String>, String> {
    // Absolute: git runs from the repos' directories, where a relative bundle path is wrong.
    let src = &std::fs::canonicalize(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let bytes = std::fs::read(src.join("manifest.json")).map_err(io)?;
    let bytes = rename_bytes(&bytes, renames).unwrap_or(bytes);
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(io)?;
    let run_dir = state_parent.join(&manifest.run);
    if run_dir.exists() {
        return Err(format!(
            "{} exists: this machine already has run {}",
            run_dir.display(),
            manifest.run
        ));
    }
    let mut lines = Vec::new();
    let checkouts = manifest.inner_checkouts();
    if let Some(source) = from.or(manifest.dirs_in.as_deref()) {
        for (dir, shallow) in manifest.copies() {
            lines.push(copy_dir(source, &dir, &checkouts, shallow)?);
        }
    }
    for (repo, entry) in &manifest.repos {
        lines.push(restore_repo(src, repo, entry)?);
    }
    for agent in &manifest.agents {
        let (Some(repo), Some(top)) = (&agent.repo, &agent.top) else {
            continue;
        };
        if !top.exists() {
            let main = main_checkout(repo);
            let target = top.to_string_lossy();
            let made = match agent.branch.as_deref() {
                Some("HEAD") | None => {
                    let head = agent.head.as_deref().unwrap_or("HEAD");
                    run_git(&main, &["worktree", "add", "--detach", &target, head])
                }
                Some(branch) => run_git(&main, &["worktree", "add", &target, branch]),
            };
            made.map_err(|e| format!("worktree {}: {e}", top.display()))?;
            lines.push(format!(
                "worktree {} on {}",
                top.display(),
                agent.branch.as_deref().unwrap_or("HEAD")
            ));
        }
        for file in &agent.saved {
            let path = src.join(file);
            let done = match file.ends_with(".patch") {
                true => run_git(top, &["apply", "--whitespace=nowarn", &path.to_string_lossy()]),
                false => run(Command::new("tar").arg("-C").arg(top).arg("-xzf").arg(&path)),
            };
            done.map_err(|e| format!("{}: restoring {file}: {e}", agent.id))?;
            lines.push(format!("{}: restored {file}", agent.id));
        }
    }
    let memory = src.join("memory.md");
    let memory_text = std::fs::read_to_string(&memory).map(|text| rename_text(&text, renames));
    if let (Some(path), Ok(text)) = (crate::memory::Memory::default_path(), memory_text) {
        match path.exists() {
            true => lines.push(format!(
                "memory: {} kept; the old machine's is {}",
                path.display(),
                memory.display()
            )),
            false if !text.is_empty() => {
                std::fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).map_err(io)?;
                std::fs::write(&path, text).map_err(io)?;
                lines.push(format!("memory: {}", path.display()));
            }
            false => {}
        }
    }
    let sessions = src.join("claude-code/projects");
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if let (true, Some(home)) = (sessions.is_dir(), home) {
        let projects = home.join(".claude/projects");
        std::fs::create_dir_all(&projects).map_err(io)?;
        // `/.` copies the contents; `-n` keeps any session of the same name already there.
        let mut cp = Command::new("cp");
        cp.arg("-rn").arg(sessions.join(".")).arg(&projects);
        run(&mut cp).map_err(|e| format!("claude-code sessions: {e}"))?;
        lines.push(format!(
            "claude-code: sessions in {}; {} says how to resume each",
            projects.display(),
            src.join("claude-code/SESSIONS.md").display()
        ));
    }
    std::fs::create_dir_all(state_parent).map_err(io)?;
    run(Command::new("tar")
        .arg("-C")
        .arg(state_parent)
        .arg("-xzf")
        .arg(src.join("state.tar.gz")))
    .map_err(|e| format!("state: {e}"))?;
    lines.push(format!("state: {}", run_dir.display()));
    if let Some(line) = install_binary(&src.join("strands-swarm"), &run_dir.join("bin"))? {
        lines.push(line);
    }
    if !renames.is_empty() {
        let files = rewrite_tree(&run_dir, renames, true)?;
        let pairs: Vec<String> = renames.iter().map(|(a, b)| format!("{a} → {b}")).collect();
        lines.push(format!("renamed {} in {files} state files", pairs.join(", ")));
    }
    if let (true, Some(config)) = (src.join("config").is_dir(), config) {
        lines.extend(restore_config(&src.join("config"), config, renames)?);
    }
    if from.is_none() && manifest.dirs_in.is_none() && !manifest.copies().is_empty() {
        let dirs: Vec<String> = manifest
            .copies()
            .iter()
            .map(|(d, _)| d.display().to_string())
            .collect();
        lines.push(format!(
            "not copied (no --import-from host or s3:// prefix): {}",
            dirs.join(", ")
        ));
    }
    Ok(lines)
}

/// Make the export's binary (`binary`, the one that exported the run) the run's `current` in
/// `bin`, the state's own kept as `previous` for a rollback: the state carries the binary the run
/// last started with, which may be days older. `None` when the export has no binary or it is
/// already current.
fn install_binary(binary: &Path, bin: &Path) -> Result<Option<String>, String> {
    let Ok(bytes) = std::fs::read(binary) else {
        return Ok(None);
    };
    let current = bin.join("current");
    if std::fs::read(&current).is_ok_and(|old| old == bytes) {
        return Ok(None);
    }
    std::fs::create_dir_all(bin).map_err(io)?;
    if current.exists() {
        std::fs::rename(&current, bin.join("previous")).map_err(io)?;
    }
    let fresh = bin.join("current.new");
    std::fs::write(&fresh, &bytes).map_err(io)?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fresh, std::fs::Permissions::from_mode(0o755)).map_err(io)?;
    std::fs::rename(&fresh, &current).map_err(io)?;
    Ok(Some(format!(
        "binary: the export's, in {} (the run's own kept as previous)",
        current.display()
    )))
}

/// Copy the files of the config directory `config` (not its backups, nor the memory, written
/// beside it) into `dest`; how many.
fn copy_config(config: &Path, dest: &Path) -> Result<usize, String> {
    let Ok(entries) = std::fs::read_dir(config) else {
        return Ok(0);
    };
    std::fs::create_dir_all(dest).map_err(io)?;
    let mut copied = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let skip = name == "memory.md" || name.contains(".bak") || name.ends_with('~');
        if skip || !entry.file_type().map_err(io)?.is_file() {
            continue;
        }
        std::fs::copy(entry.path(), dest.join(&name)).map_err(io)?;
        copied += 1;
    }
    Ok(copied)
}

/// Put an export's config files into `config`, renamed, keeping any already there; the files
/// with a `credential_process` are named, since the new user may need their own credentials.
fn restore_config(src: &Path, config: &Path, renames: &[(String, String)]) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(config).map_err(io)?;
    let mut lines = Vec::new();
    for entry in std::fs::read_dir(src).map_err(io)?.flatten() {
        let target = config.join(entry.file_name());
        if target.exists() {
            lines.push(format!("config: {} kept", target.display()));
            continue;
        }
        std::fs::copy(entry.path(), &target).map_err(io)?;
        let text = std::fs::read(&target).map_err(io)?;
        if let Some(renamed) = rename_bytes(&text, renames) {
            std::fs::write(&target, renamed).map_err(io)?;
        }
        lines.push(format!("config: {}", target.display()));
        let text = std::fs::read_to_string(&target).unwrap_or_default();
        for line in text.lines().filter(|line| line.contains("credential_process")) {
            lines.push(format!(
                "check credentials: {} says `{}`; change it if this user can't use them",
                target.display(),
                line.trim()
            ));
        }
    }
    Ok(lines)
}

/// Whether `byte` can continue a path component (a rename's `from` must end at a boundary).
fn continues_name(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

/// Whether `rest`, what follows a rename's `from`, continues its last path component: a name
/// character, or a `.` followed by one (`/home/a.bak`, not the end of a sentence `/home/a.`).
fn continues_component(rest: &[u8]) -> bool {
    match rest {
        [b'.', next, ..] => continues_name(*next) || *next == b'.',
        [first, ..] => continues_name(*first),
        [] => false,
    }
}

/// `data` with every `from` of `renames` that ends at a name boundary replaced by its `to`, in
/// one pass, the longest `from` first (`/local/home/a` before `/home/a`); `None` when nothing
/// matched.
pub fn rename_bytes(data: &[u8], renames: &[(String, String)]) -> Option<Vec<u8>> {
    let mut order: Vec<&(String, String)> = renames.iter().filter(|(from, _)| !from.is_empty()).collect();
    order.sort_by_key(|(from, _)| std::cmp::Reverse(from.len()));
    let firsts: BTreeSet<u8> = order.iter().map(|(from, _)| from.as_bytes()[0]).collect();
    let (mut out, mut at, mut changed) = (Vec::new(), 0, false);
    while at < data.len() {
        let found = firsts.contains(&data[at]).then(|| {
            order.iter().find(|(from, _)| {
                let end = at + from.len();
                data[at..].starts_with(from.as_bytes()) && !continues_component(&data[end.min(data.len())..])
            })
        });
        match found.flatten() {
            Some((from, to)) => {
                out.extend_from_slice(to.as_bytes());
                at += from.len();
                changed = true;
            }
            None => {
                out.push(data[at]);
                at += 1;
            }
        }
    }
    changed.then_some(out)
}

fn rename_text(text: &str, renames: &[(String, String)]) -> String {
    rename_bytes(text.as_bytes(), renames)
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_else(|| text.to_owned())
}

/// Rewrite `renames` in the text files under `dir` (with `top`, not its `bin/`, the binaries);
/// a file with a NUL in its first 8 KiB is binary and left alone, except `args*` and `env*`,
/// whose arguments are NUL-separated. Returns how many files changed.
fn rewrite_tree(dir: &Path, renames: &[(String, String)], top: bool) -> Result<usize, String> {
    let mut changed = 0;
    for entry in std::fs::read_dir(dir).map_err(io)?.flatten() {
        let kind = entry.file_type().map_err(io)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if kind.is_dir() {
            if !(top && name == "bin") {
                changed += rewrite_tree(&entry.path(), renames, false)?;
            }
            continue;
        }
        if !kind.is_file() {
            continue;
        }
        let data = std::fs::read(entry.path()).map_err(io)?;
        let listed = top && (name.starts_with("args") || name.starts_with("env"));
        if !listed && data[..data.len().min(8192)].contains(&0) {
            continue;
        }
        if let Some(renamed) = rename_bytes(&data, renames) {
            std::fs::write(entry.path(), renamed).map_err(io)?;
            changed += 1;
        }
    }
    Ok(changed)
}

/// The rsync excludes for copying `dir`: build output, the checkouts inside it (recreated from
/// the bundles, since their `.git` files point into the old clone), and with `shallow` every
/// subdirectory.
fn excludes(dir: &Path, checkouts: &BTreeSet<PathBuf>, shallow: bool) -> Vec<String> {
    let mut list: Vec<String> = ["target/", "target-*/", "node_modules/"]
        .map(|p| format!("--exclude={p}"))
        .into();
    for top in checkouts {
        if let Ok(inner) = top.strip_prefix(dir) {
            if !inner.as_os_str().is_empty() {
                list.push(format!("--exclude=/{}/", inner.display()));
            }
        }
    }
    if shallow {
        list.push("--exclude=*/".to_owned());
    }
    list
}

/// Copy `dir` from `source`: an `s3://` prefix it was uploaded under, or the old machine's ssh
/// host.
fn copy_dir(
    source: &str,
    dir: &Path,
    checkouts: &BTreeSet<PathBuf>,
    shallow: bool,
) -> Result<String, String> {
    std::fs::create_dir_all(dir).map_err(io)?;
    let mut copy = match source.starts_with("s3://") {
        true => {
            let mut sync = Command::new("aws");
            sync.args(["s3", "sync", "--only-show-errors"])
                .args(skips(dir, checkouts, shallow, &[]));
            sync.arg(format!("{source}{}/", dir.display()));
            sync
        }
        false => {
            let mut rsync = Command::new("rsync");
            rsync.arg("-a").args(excludes(dir, checkouts, shallow));
            rsync.arg(format!("{source}:{}/", dir.display()));
            rsync
        }
    };
    copy.arg(format!("{}/", dir.display()));
    run(&mut copy).map_err(|e| format!("copying {}: {e}", dir.display()))?;
    Ok(format!("copied {} from {source}", dir.display()))
}

/// Where `repo` (a shared git dir) is checked out: its parent for `<dir>/.git`.
fn main_checkout(repo: &Path) -> PathBuf {
    match repo.file_name().is_some_and(|name| name == ".git") {
        true => repo.parent().unwrap_or(repo).to_owned(),
        false => repo.to_owned(),
    }
}

fn restore_repo(src: &Path, repo: &Path, entry: &Repo) -> Result<String, String> {
    let Some(bundle) = &entry.bundle else {
        return Ok(format!(
            "repo {}: no bundle ({})",
            repo.display(),
            entry.note.as_deref().unwrap_or("")
        ));
    };
    let bundle = src.join(bundle).to_string_lossy().into_owned();
    let main = main_checkout(repo);
    if repo.exists() {
        // Branches this machine lacks or that fast-forward; a diverged one is reported.
        let fetched = run_git(
            &main,
            &["fetch", "--update-head-ok", &bundle, "refs/heads/*:refs/heads/*"],
        );
        return Ok(format!(
            "repo {}: fetched branches ({})",
            main.display(),
            fetched.err().unwrap_or_else(|| "ok".into())
        ));
    }
    std::fs::create_dir_all(&main).map_err(io)?;
    run_git(&main, &["init", "-q"])?;
    run_git(
        &main,
        &[
            "fetch",
            "-q",
            "--update-head-ok",
            &bundle,
            "+refs/heads/*:refs/heads/*",
        ],
    )?;
    for (name, url) in &entry.remotes {
        let _ = run_git(&main, &["remote", "add", name, url]);
    }
    // The bundle's HEAD branch, else any.
    let heads = run_out(&main, &["bundle", "list-heads", &bundle]).unwrap_or_default();
    let head = heads
        .lines()
        .find(|l| l.ends_with(" HEAD"))
        .map(|l| l.split(' ').next().unwrap_or(""));
    let branch = heads
        .lines()
        .filter_map(|l| l.split_once(' '))
        .find(|(sha, name)| Some(*sha) == head && name.starts_with("refs/heads/"))
        .or_else(|| {
            heads
                .lines()
                .filter_map(|l| l.split_once(' '))
                .find(|(_, n)| n.starts_with("refs/heads/"))
        })
        .map(|(_, name)| name.trim_start_matches("refs/heads/").to_owned());
    if let Some(branch) = &branch {
        run_git(&main, &["checkout", "-q", branch])?;
    }
    Ok(format!(
        "repo {}: cloned from its bundle, on {}",
        main.display(),
        branch.as_deref().unwrap_or("?")
    ))
}

fn run(command: &mut Command) -> Result<(), String> {
    let out = command.output().map_err(io)?;
    match out.status.success() {
        true => Ok(()),
        false => Err(String::from_utf8_lossy(&out.stderr).trim().to_owned()),
    }
}

fn run_git(dir: &Path, args: &[&str]) -> Result<(), String> {
    run(Command::new("git").arg("-C").arg(dir).args(args))
}

fn run_out(dir: &Path, args: &[&str]) -> Option<String> {
    git(dir, args)
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim_end().to_owned())
}

fn place(id: &str, name: Option<String>, dir: &Path) -> AgentPlace {
    let common = git(dir, &["rev-parse", "--path-format=absolute", "--git-common-dir"]);
    let top = git(dir, &["rev-parse", "--show-toplevel"]);
    let dirty = top.as_ref().and_then(|_| git(dir, &["status", "--porcelain"]));
    AgentPlace {
        id: id.to_owned(),
        name,
        dir: dir.to_owned(),
        repo: common.map(PathBuf::from),
        top: top.map(PathBuf::from),
        branch: git(dir, &["rev-parse", "--abbrev-ref", "HEAD"]),
        head: git(dir, &["rev-parse", "HEAD"]),
        dirty: dirty.map_or(0, |status| status.lines().count()),
        saved: Vec::new(),
    }
}

/// Bundle every branch of `repo`, so the new machine can clone it without the network.
fn bundle(repo: &Path, file: &Path) -> Result<(), String> {
    let file = file.to_string_lossy();
    let out = Command::new("git")
        .arg("--git-dir")
        .arg(repo)
        .args(["bundle", "create", &file, "--branches", "HEAD"])
        .output()
        .map_err(io)?;
    match out.status.success() {
        true => Ok(()),
        false => Err(format!(
            "git bundle failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )),
    }
}

/// Save `top`'s uncommitted changes: a binary diff against HEAD and a tarball of its untracked
/// (not ignored) files. Returns what was written, relative to `dest`.
fn save_uncommitted(top: &Path, id: &str, dest: &Path) -> Vec<String> {
    let mut saved = Vec::new();
    if let Some(diff) = git(top, &["diff", "--binary", "HEAD"]).filter(|d| !d.is_empty()) {
        let file = format!("worktrees/{id}.patch");
        if std::fs::write(dest.join(&file), diff + "\n").is_ok() {
            saved.push(file);
        }
    }
    let untracked = git(top, &["ls-files", "-z", "--others", "--exclude-standard"]).unwrap_or_default();
    if !untracked.is_empty() {
        let file = format!("worktrees/{id}-untracked.tar.gz");
        let list = dest.join(format!("worktrees/{id}-untracked.list"));
        let tarred = std::fs::write(&list, &untracked).is_ok()
            && run(Command::new("tar")
                .arg("-C")
                .arg(top)
                .args(["--null", "-czf"])
                .arg(dest.join(&file))
                .arg("-T")
                .arg(&list))
            .is_ok();
        let _ = std::fs::remove_file(&list);
        if tarred {
            saved.push(file);
        }
    }
    saved
}

fn size(path: &Path) -> String {
    let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
    format!("{:.1} MB", bytes as f64 / 1e6)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(dir: &Path, script: &str) {
        let ok = Command::new("sh")
            .arg("-c")
            .arg(script)
            .current_dir(dir)
            .status()
            .unwrap();
        assert!(ok.success(), "{script}");
    }

    const COMMIT: &str = "git -c user.email=a@b -c user.name=a commit -q";

    #[test]
    fn a_run_exported_and_deleted_comes_back_with_its_branches_worktrees_and_work() {
        let root = tempfile::tempdir().unwrap();
        let (repo, tree, plain) = (
            root.path().join("repo"),
            root.path().join("tree"),
            root.path().join("notes"),
        );
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        sh(
            &repo,
            &format!(
                "git init -q -b main && echo x > tracked && git add tracked && {COMMIT} -m one \
                 && git worktree add -q -b feature ../tree && cd ../tree && echo f > f && git add f \
                 && {COMMIT} -m feat && echo y >> tracked && echo new > untracked"
            ),
        );
        let state = root.path().join("state");
        let run = state.join("run1");
        std::fs::create_dir_all(run.join("sessions")).unwrap();
        std::fs::write(run.join("swarm.json"), "{}").unwrap();
        let agent = |id: &str, dir: &Path, status: &str| serde_json::json!({"id": id, "parent": "user", "cwd": dir, "task": "t", "status": status, "mailbox": []});
        let saved: SwarmState = serde_json::from_value(serde_json::json!({
            "run_id": "r", "cwd": root.path(), "next_id": 4,
            "agents": [agent("a1", &repo, "idle"), agent("a2", &tree, "idle"),
                       agent("a3", &plain, "running"), agent("a4", &plain, "cancelled")],
        }))
        .unwrap();
        let dest = root.path().join("export");

        let lines = export(&run, &saved, &dest, &ExportOptions::default()).unwrap();
        assert!(
            export(&run, &saved, &dest, &ExportOptions::default()).is_err(),
            "a non-empty destination is refused"
        );
        let manifest: Manifest =
            serde_json::from_slice(&std::fs::read(dest.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(
            manifest.agents.len(),
            3,
            "cancelled agents are left out: {lines:?}"
        );
        assert_eq!(manifest.not_in_git, vec![plain.clone()]);

        std::fs::remove_dir_all(&repo).unwrap();
        std::fs::remove_dir_all(&tree).unwrap();
        std::fs::remove_dir_all(&state).unwrap();
        // Given relative to the current directory, as `--import x/run.export` is.
        let cwd = std::env::current_dir().unwrap();
        let up = "../".repeat(cwd.components().count() - 1);
        let relative = PathBuf::from(up).join(dest.strip_prefix("/").unwrap());
        assert!(relative.is_relative());
        let lines = import(&relative, &state, None, &[], None).unwrap();

        assert!(state.join("run1/swarm.json").exists(), "{lines:?}");
        assert_eq!(
            git(&repo, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap(),
            "main"
        );
        assert_eq!(
            git(&tree, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap(),
            "feature"
        );
        assert_eq!(std::fs::read_to_string(tree.join("tracked")).unwrap(), "x\ny\n");
        assert_eq!(std::fs::read_to_string(tree.join("untracked")).unwrap(), "new\n");
        assert!(tree.join("f").exists());
        assert!(
            import(&dest, &state, None, &[], None).is_err(),
            "an existing run is not overwritten"
        );
    }

    #[test]
    fn a_rename_rewrites_whole_path_prefixes_longest_first_in_one_pass() {
        let renames = [
            ("/home/old".to_owned(), "/home/new".to_owned()),
            ("/local/home/old".to_owned(), "/local/home/new".to_owned()),
        ];
        let text = "cd /local/home/old/w && ls /home/old; /home/older /home/old-x \"/home/old\" /home/old.bak /home/old.";
        let renamed = String::from_utf8(rename_bytes(text.as_bytes(), &renames).unwrap()).unwrap();
        assert_eq!(
            renamed,
            "cd /local/home/new/w && ls /home/new; /home/older /home/old-x \"/home/new\" /home/old.bak /home/new."
        );
        // A `to` holding a `from` is not renamed again; no match is `None`.
        let swap = [("/a".to_owned(), "/a/a".to_owned())];
        assert_eq!(rename_bytes(b"/a/b", &swap).unwrap(), b"/a/a/b");
        assert_eq!(rename_bytes(b"nothing here", &renames), None);
    }

    #[test]
    fn a_renamed_import_lands_under_the_new_home_with_its_state_and_config_rewritten() {
        let root = tempfile::tempdir().unwrap();
        let (old, new) = (root.path().join("old"), root.path().join("new"));
        let repo = old.join("w/repo");
        std::fs::create_dir_all(&repo).unwrap();
        sh(
            &repo,
            &format!("git init -q -b main && echo x > f && git add f && {COMMIT} -m one && echo y > f"),
        );
        let state = root.path().join("state");
        let run = state.join("run1");
        std::fs::create_dir_all(run.join("bin")).unwrap();
        let cwd = repo.display().to_string();
        std::fs::write(run.join("swarm.json"), format!("{{\"cwd\": \"{cwd}\"}}")).unwrap();
        std::fs::write(run.join("args"), format!("--cwd\0{cwd}\0")).unwrap();
        std::fs::write(run.join("bin/current"), format!("\0ELF{cwd}")).unwrap();
        let saved: SwarmState = serde_json::from_value(serde_json::json!({
            "run_id": "r", "cwd": repo, "next_id": 2,
            "agents": [{"id": "a1", "parent": "user", "cwd": repo, "task": "t", "status": "idle", "mailbox": []}],
        }))
        .unwrap();
        let dest = root.path().join("export");
        let old_config = old.join(".config/strands-swarm");
        std::fs::create_dir_all(&old_config).unwrap();
        let creds = format!("credential_process = {}/bin/creds\n", old.display());
        std::fs::write(old_config.join("aws-config"), creds).unwrap();
        std::fs::write(old_config.join("mcp.json.bak"), "{}").unwrap();
        let options = ExportOptions {
            config: Some(old_config),
            ..ExportOptions::default()
        };
        export(&run, &saved, &dest, &options).unwrap();
        assert!(!dest.join("config/mcp.json.bak").exists(), "backups stay behind");
        std::fs::write(dest.join("strands-swarm"), "\0ELF newer").unwrap();
        std::fs::remove_dir_all(&state).unwrap();

        let renames = [(old.display().to_string(), new.display().to_string())];
        let config = root.path().join("config");
        let lines = import(&dest, &state, None, &renames, Some(&config)).unwrap();
        let moved = new.join("w/repo");
        assert_eq!(
            std::fs::read_to_string(moved.join("f")).unwrap(),
            "y\n",
            "{lines:?}"
        );
        let swarm = std::fs::read_to_string(state.join("run1/swarm.json")).unwrap();
        assert!(swarm.contains(&moved.display().to_string()), "{swarm}");
        let args = std::fs::read(state.join("run1/args")).unwrap();
        assert_eq!(args, format!("--cwd\0{}\0", moved.display()).into_bytes());
        // The export's binary runs the run; the state's own, kept for a rollback, is not renamed.
        let binary = std::fs::read(state.join("run1/bin/current")).unwrap();
        assert_eq!(binary, b"\0ELF newer");
        assert!(
            lines.iter().any(|l| l.starts_with("binary: the export's")),
            "{lines:?}"
        );
        let previous = std::fs::read(state.join("run1/bin/previous")).unwrap();
        assert_eq!(
            previous,
            format!("\0ELF{cwd}").into_bytes(),
            "binaries are left alone"
        );

        let aws = std::fs::read_to_string(config.join("aws-config")).unwrap();
        assert_eq!(aws, format!("credential_process = {}/bin/creds\n", new.display()));
        assert!(
            lines.iter().any(|l| l.starts_with("check credentials:")),
            "{lines:?}"
        );
        assert!(restore_config(&dest.join("config"), &config, &renames).unwrap()[0].ends_with("kept"));
    }

    #[test]
    fn a_denylist_becomes_aws_globs_at_any_depth() {
        let globs = exclude_globs("# private\n\nff-ledger/repros/**\n**/*.pdf\n  a/**/out  \n");
        assert_eq!(
            globs,
            [
                "ff-ledger/repros",
                "ff-ledger/repros/*",
                "*/ff-ledger/repros",
                "*/ff-ledger/repros/*",
                "*.pdf",
                "*.pdf/*",
                "*/*.pdf",
                "*/*.pdf/*",
                "a/*/out",
                "a/*/out/*",
                "*/a/*/out",
                "*/a/*/out/*",
            ]
        );
    }

    #[test]
    fn copying_a_directory_skips_build_output_and_the_worktrees_inside_it() {
        let dir = Path::new("/w/target-dir");
        let tops = BTreeSet::from([dir.join("a94-pinch"), PathBuf::from("/w/repo")]);
        let list = excludes(dir, &tops, false);
        assert!(list.contains(&"--exclude=target/".to_owned()));
        assert!(list.contains(&"--exclude=/a94-pinch/".to_owned()), "{list:?}");
        assert_eq!(list.len(), 4);
        assert!(excludes(dir, &tops, true).contains(&"--exclude=*/".to_owned()));
        let globs = skips(dir, &tops, true, &["*/corpus/*".to_owned()]);
        for glob in ["*/target/*", "a94-pinch/*", "*/*", "*/corpus/*"] {
            assert!(
                globs.windows(2).any(|w| w[0] == "--exclude" && w[1] == glob),
                "{glob}: {globs:?}"
            );
        }
        let nested = outermost(
            [
                PathBuf::from("/w/t/x"),
                PathBuf::from("/w/t"),
                PathBuf::from("/w/u"),
            ]
            .into_iter(),
        );
        assert_eq!(nested, vec![PathBuf::from("/w/t"), PathBuf::from("/w/u")]);
    }

    /// An agent at the workspace root holds the other agents' directories and whole repos: it
    /// is a hub (top-level files only), not a directory to copy whole.
    #[test]
    fn a_directory_around_other_agents_and_repos_is_a_hub() {
        let plain = BTreeSet::from([
            PathBuf::from("/w"),
            PathBuf::from("/w/t"),
            PathBuf::from("/w/t/x"),
        ]);
        let mains = BTreeSet::from([PathBuf::from("/w/repo")]);
        assert!(is_hub(Path::new("/w"), &plain, &mains));
        assert!(
            !is_hub(Path::new("/w/t"), &plain, &mains),
            "holds agents but no repo"
        );
        assert!(!is_hub(Path::new("/w/t/x"), &plain, &mains));
    }
}
