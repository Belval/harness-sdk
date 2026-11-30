//! `--export DIR`: everything needed to move a run to another machine, in one directory.
//!
//! - `state.tar.gz`: the run's directory (agents, conversations, mail, jobs, schedules, args, env).
//! - `manifest.json`: each live agent's working directory, repo, branch, HEAD and dirty files.
//! - `repos/<n>.bundle`: per repo the agents use, its local branches not on any remote.
//! - `worktrees/<agent>.patch` and `<agent>-untracked.tar.gz`: uncommitted work.
//! - `IMPORT.md`: the steps on the new machine.
//!
//! Agents keep absolute paths, so the new machine needs the same user and directory layout.
//! Working directories outside git are listed, not copied: they can be any size.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::state::SwarmState;

/// One live agent's place on disk.
#[derive(Debug, Serialize)]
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
    /// Its checked-out branch.
    pub branch: Option<String>,
    /// Its HEAD commit.
    pub head: Option<String>,
    /// Lines of `git status --porcelain`.
    pub dirty: usize,
    /// What was saved of its uncommitted work, relative to the export.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub saved: Vec<String>,
}

/// What `manifest.json` holds.
#[derive(Debug, Serialize)]
pub struct Manifest {
    /// Run name.
    pub run: String,
    /// When, RFC 3339.
    pub exported_at: String,
    /// The exporting binary.
    pub version: String,
    /// Live agents.
    pub agents: Vec<AgentPlace>,
    /// Repo git dir → its bundle (relative), or why there is none.
    pub repos: BTreeMap<PathBuf, String>,
    /// Working directories outside git: to copy by hand.
    pub not_in_git: Vec<PathBuf>,
}

/// Export the run in `run_dir` (saved as `saved`) into `dest`, which must not exist or be empty.
/// Returns a line per step for the user.
pub fn export(run_dir: &Path, saved: &SwarmState, dest: &Path) -> Result<Vec<String>, String> {
    if dest.exists()
        && std::fs::read_dir(dest)
            .map_err(|e| e.to_string())?
            .next()
            .is_some()
    {
        return Err(format!("{} is not empty", dest.display()));
    }
    for sub in ["repos", "worktrees"] {
        std::fs::create_dir_all(dest.join(sub)).map_err(|e| e.to_string())?;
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

    let mut agents: Vec<AgentPlace> = saved
        .agents
        .iter()
        .filter(|agent| agent.status != "cancelled")
        .map(|agent| {
            place(
                &agent.id,
                agent.name.clone(),
                agent.workdir.as_ref().unwrap_or(&agent.cwd),
            )
        })
        .collect();
    let mut repos = BTreeMap::new();
    for (n, repo) in agents
        .iter()
        .filter_map(|a| a.repo.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .enumerate()
    {
        let file = format!("repos/{n}.bundle");
        let outcome = match bundle(&repo, &dest.join(&file)) {
            Ok(()) => file,
            Err(why) => why,
        };
        lines.push(format!("repo {}: {outcome}", repo.display()));
        repos.insert(repo, outcome);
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
    let mut not_in_git: Vec<PathBuf> = agents
        .iter()
        .filter(|a| a.repo.is_none())
        .map(|a| a.dir.clone())
        .collect();
    not_in_git.sort();
    not_in_git.dedup();
    let manifest = Manifest {
        run: run.clone(),
        exported_at: chrono::Utc::now().to_rfc3339(),
        version: crate::version::display().to_owned(),
        agents,
        repos,
        not_in_git,
    };
    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(dest.join("manifest.json"), json).map_err(|e| e.to_string())?;
    std::fs::write(dest.join("IMPORT.md"), import_steps(&manifest, parent)).map_err(|e| e.to_string())?;
    lines.push(format!(
        "{} live agents, {} repos; outside git, copy by hand: {}",
        manifest.agents.len(),
        manifest.repos.len(),
        manifest
            .not_in_git
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    lines.push(format!(
        "next: copy {} to the new machine and follow its IMPORT.md",
        dest.display()
    ));
    Ok(lines)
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

/// Bundle `repo`'s local branches that no remote has (all of them without a remote). `Err`
/// says why there is no bundle.
fn bundle(repo: &Path, file: &Path) -> Result<(), String> {
    let remotes = git(repo, &["remote"]).unwrap_or_default();
    let mut args = vec!["bundle", "create"];
    let file = file.to_string_lossy();
    args.push(&file);
    args.push("--branches");
    if !remotes.is_empty() {
        args.extend(["--not", "--remotes"]);
    }
    let out = Command::new("git")
        .arg("--git-dir")
        .arg(repo)
        .args(&args)
        .output()
        .map_err(|e| e.to_string())?;
    match out.status.success() {
        true => Ok(()),
        false if String::from_utf8_lossy(&out.stderr).contains("empty bundle") => {
            Err("every branch is on a remote; nothing to bundle".to_owned())
        }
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
            && Command::new("tar")
                .arg("-C")
                .arg(top)
                .args(["--null", "-czf"])
                .arg(dest.join(&file))
                .arg("-T")
                .arg(&list)
                .status()
                .is_ok_and(|s| s.success());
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

/// The agents working in one checkout, and what was saved of its uncommitted work.
type Checkout<'a> = (Vec<&'a str>, Vec<&'a str>);

fn import_steps(manifest: &Manifest, state_parent: &Path) -> String {
    let mut text = format!(
        "# Importing run `{run}` (exported {at}, strands-swarm {version})\n\n\
         The agents keep absolute paths: use the same user and directory layout as the old machine.\n\n\
         1. Copy the working directories outside git (they were not exported):\n",
        run = manifest.run,
        at = manifest.exported_at,
        version = manifest.version
    );
    for dir in &manifest.not_in_git {
        text += &format!("   - `{}`\n", dir.display());
    }
    text += "2. Clone each repo to its old path, then fetch its unpushed branches from the bundle:\n";
    for (repo, bundle) in &manifest.repos {
        match bundle.ends_with(".bundle") {
            true => {
                text += &format!(
                    "   - `{}`: `git fetch $EXPORT/{bundle} 'refs/heads/*:refs/heads/*'`\n",
                    repo.display()
                )
            }
            false => text += &format!("   - `{}`: {bundle}\n", repo.display()),
        }
    }
    text += "3. Recreate each agent's worktree on its branch (`git worktree add <dir> <branch>`) unless \
             it is the repo's main checkout, and restore uncommitted work:\n";
    // One line per checkout, with every agent working in it.
    let mut checkouts: BTreeMap<(&Path, &str), Checkout> = BTreeMap::new();
    for agent in &manifest.agents {
        if let (Some(top), Some(branch)) = (&agent.top, &agent.branch) {
            let entry = checkouts.entry((top.as_path(), branch.as_str())).or_default();
            entry.0.push(&agent.id);
            entry.1.extend(agent.saved.iter().map(String::as_str));
        }
    }
    for ((top, branch), (ids, saved)) in checkouts {
        text += &format!("   - `{}` on `{branch}` ({})", top.display(), ids.join(", "));
        for file in saved {
            text += &match file.ends_with(".patch") {
                true => format!(", then `git -C {} apply $EXPORT/{file}`", top.display()),
                false => format!(", then `tar -C {} -xzf $EXPORT/{file}`", top.display()),
            };
        }
        text += "\n";
    }
    text += &format!(
        "4. Restore the run state: `mkdir -p {parent} && tar -C {parent} -xzf $EXPORT/state.tar.gz`.\n\
         5. Install strands-swarm, set up credentials (`mwinit`, the AWS profile in `env`), and \
         `swarmctl resume {run}`: agents resume where they were.\n",
        parent = state_parent.display(),
        run = manifest.run
    );
    text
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

    #[test]
    fn exports_state_unpushed_branches_and_uncommitted_work() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("repo");
        let plain = root.path().join("notes");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        sh(
            &repo,
            "git init -q -b main && git -c user.email=a@b -c user.name=a commit -q --allow-empty -m one \
             && echo x > tracked && git add tracked && git -c user.email=a@b -c user.name=a commit -q -m two \
             && echo y >> tracked && echo new > untracked",
        );
        let run = root.path().join("state/run1");
        std::fs::create_dir_all(run.join("sessions")).unwrap();
        std::fs::write(run.join("swarm.json"), "{}").unwrap();
        let agent = |id: &str, dir: &Path, status: &str| serde_json::json!({"id": id, "parent": "user", "cwd": dir, "task": "t", "status": status, "mailbox": []});
        let saved: SwarmState = serde_json::from_value(serde_json::json!({
            "run_id": "r", "cwd": root.path(), "next_id": 4,
            "agents": [agent("a1", &repo, "idle"), agent("a2", &plain, "running"), agent("a3", &plain, "cancelled")],
        }))
        .unwrap();
        let dest = root.path().join("export");

        let lines = export(&run, &saved, &dest).unwrap();

        assert!(dest.join("state.tar.gz").exists(), "{lines:?}");
        sh(&dest, "tar -tzf state.tar.gz | grep -q run1/swarm.json");
        assert!(dest.join("repos/0.bundle").exists(), "{lines:?}");
        sh(
            &dest,
            "git bundle list-heads repos/0.bundle | grep -q refs/heads/main",
        );
        let patch = std::fs::read_to_string(dest.join("worktrees/a1.patch")).unwrap();
        assert!(patch.contains("+y"), "{patch}");
        sh(
            &dest,
            "tar -tzf worktrees/a1-untracked.tar.gz | grep -q untracked",
        );
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dest.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(
            manifest["agents"].as_array().unwrap().len(),
            2,
            "cancelled agents are left out"
        );
        assert_eq!(manifest["agents"][0]["branch"], "main");
        assert_eq!(manifest["not_in_git"][0], plain.to_string_lossy().as_ref());
        let steps = std::fs::read_to_string(dest.join("IMPORT.md")).unwrap();
        assert!(
            steps.contains("git fetch $EXPORT/repos/0.bundle") && steps.contains("swarmctl resume run1"),
            "{steps}"
        );
        assert!(
            export(&run, &saved, &dest).is_err(),
            "a non-empty destination is refused"
        );
    }
}
