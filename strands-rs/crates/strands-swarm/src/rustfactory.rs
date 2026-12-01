//! The `rustfactory/` part of an export: the run's live work and standing rules in the layout a
//! [rustfactory](https://github.com/pedram-aws/rustfactory) product keeps them, so that a
//! factory's session can take the work over.
//!
//! - `ops/product/STATE.md`: "Running work", one entry per live agent (task, status, checkout,
//!   last report).
//! - `ops/product/memory/swarm-*.md` and `MEMORY.md`: one rule file per line of the swarm's
//!   memory (the user's standing instructions), with the package's frontmatter and index form.
//! - `issues.jsonl` and `file-issues.sh`: one issue per live root task, for `gh issue create`.
//! - `README.md`: how to bring it into a factory.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::export::AgentPlace;
use crate::state::SwarmState;

/// Longest task or report quoted in STATE.md; issues quote the whole task.
const QUOTE_CHARS: usize = 600;

fn cut(text: &str, max: usize) -> String {
    let text = text.trim();
    match text.char_indices().nth(max) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_owned(),
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Each agent's last reply in `journal` (JSON lines): its time and text.
pub fn last_replies(journal: &str) -> BTreeMap<String, (String, String)> {
    let mut last = BTreeMap::new();
    for line in journal.lines() {
        let Ok(entry) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if entry["kind"] != "reply" {
            continue;
        }
        if let (Some(from), Some(ts), Some(text)) = (
            entry["from"].as_str(),
            entry["ts"].as_str(),
            entry["text"].as_str(),
        ) {
            last.insert(from.to_owned(), (ts.to_owned(), text.to_owned()));
        }
    }
    last
}

/// A rule file's name for `text`: `swarm-` and its first words, unique among `taken`.
fn rule_name(text: &str, taken: &mut BTreeSet<String>) -> String {
    let words: Vec<String> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty() && !w.chars().all(|c| c.is_ascii_digit()))
        .take(6)
        .map(str::to_lowercase)
        .collect();
    let base = format!("swarm-{}", words.join("-"));
    let name = (1..).map(|n| match n {
        1 => base.clone(),
        n => format!("{base}-{n}"),
    });
    let name = name.into_iter().find(|n| !taken.contains(n)).unwrap_or(base);
    taken.insert(name.clone());
    name
}

/// The memory file's rules: `- DATE: text` lines, the date dropped, duplicates once.
pub fn rules(memory: &str) -> Vec<(String, String)> {
    let mut seen = BTreeSet::new();
    let mut rules = Vec::new();
    for line in memory.lines() {
        let Some(rest) = line.strip_prefix("- ") else {
            continue;
        };
        let (date, text) = match rest.split_once(": ") {
            Some((date, text)) if date.len() == 10 && date.as_bytes()[4] == b'-' => (date, text),
            _ => ("", rest),
        };
        // Some lines repeat their date inside the text ("2026-11-19: 2026-11-19: …").
        let text = text.strip_prefix(&format!("{date}: ")).unwrap_or(text).trim();
        if !text.is_empty() && seen.insert(text.to_lowercase()) {
            rules.push((date.to_owned(), text.to_owned()));
        }
    }
    rules
}

/// Write `out` (the export's `rustfactory/` directory).
pub fn write(
    out: &Path,
    run: &str,
    saved: &SwarmState,
    places: &[AgentPlace],
    journal: &str,
    memory: &str,
) -> std::io::Result<String> {
    let product = out.join("ops/product");
    std::fs::create_dir_all(product.join("memory"))?;
    let replies = last_replies(journal);
    let live: Vec<_> = saved.agents.iter().filter(|a| a.status != "cancelled").collect();
    let label = |id: &str| match live.iter().find(|a| a.id == id) {
        Some(a) => format!("{} ({id})", a.name.as_deref().unwrap_or(id)),
        None => id.to_owned(),
    };
    let now = chrono::Utc::now().format("%Y-%m-%d %H:%M UTC");

    let mut state = format!(
        "# Factory state\n\nSnapshot: {now}, moved from the strands-swarm run `{run}` \
         ({} live agents). Each entry below was one agent's work there: take it over as a builder \
         would, from its checkout and its last report. The owner's standing rules came over as \
         `memory/swarm-*.md`.\n\n## Running work\n\n",
        live.len()
    );
    for agent in &live {
        let place = places.iter().find(|p| p.id == agent.id);
        state += &format!(
            "- **{}**, for {}: {}.",
            label(&agent.id),
            label(&agent.parent),
            agent.status
        );
        if let Some(p) = place {
            state += &format!(" `{}`", p.dir.display());
            if let (Some(branch), Some(head)) = (&p.branch, &p.head) {
                state += &format!(" on `{branch}` at {}", &head[..head.len().min(10)]);
            }
            if p.dirty > 0 {
                state += &format!(", {} uncommitted files (saved in the export)", p.dirty);
            }
            state += ".";
        }
        if let Some(goal) = &agent.goal {
            state += &format!(" Done when: {}", one_line(&cut(goal, QUOTE_CHARS)));
        }
        state += &format!("\n  - Task: {}\n", one_line(&cut(&agent.task, QUOTE_CHARS)));
        if let Some((ts, text)) = replies.get(&agent.id) {
            state += &format!("  - Last report ({ts}): {}\n", one_line(&cut(text, QUOTE_CHARS)));
        }
    }
    std::fs::write(product.join("STATE.md"), state)?;

    let mut taken = BTreeSet::new();
    let mut index = String::new();
    let rules = rules(memory);
    for (date, text) in &rules {
        let name = rule_name(text, &mut taken);
        let description = cut(text, 160).replace('"', "'");
        let said = match date.is_empty() {
            true => String::new(),
            false => format!(" (recorded {date})"),
        };
        let body = format!(
            "---\nname: {name}\ndescription: \"{description}\"\nmetadata:\n  type: feedback\n---\n\n\
             {text}\n\n**Why:** the owner's standing instruction to the strands-swarm run `{run}`{said}, \
             carried over when the work moved to this factory.\n"
        );
        std::fs::write(product.join(format!("memory/{name}.md")), body)?;
        index += &format!("- [{}](memory/{name}.md) — {}\n", name, one_line(&cut(text, 120)));
    }
    std::fs::write(product.join("memory/MEMORY.md"), index.replace("(memory/", "("))?;

    let mut issues = String::new();
    let roots: Vec<_> = live.iter().filter(|a| a.parent == crate::runtime::USER).collect();
    for root in &roots {
        let children: Vec<String> = live
            .iter()
            .filter(|a| a.parent == root.id)
            .map(|a| format!("- {}: {}", label(&a.id), one_line(&cut(&a.task, 200))))
            .collect();
        let mut body = format!(
            "Moved from the strands-swarm run `{run}`, agent {}.\n\n## Task\n\n{}\n",
            label(&root.id),
            root.task.trim()
        );
        if let Some(goal) = &root.goal {
            body += &format!("\n## Done when\n\n{goal}\n");
        }
        if let Some((ts, text)) = replies.get(&root.id) {
            body += &format!("\n## Last report ({ts})\n\n{}\n", cut(text, 4000));
        }
        if !children.is_empty() {
            body += &format!("\n## Its live sub-agents\n\n{}\n", children.join("\n"));
        }
        let title = format!(
            "{}: {}",
            root.name.as_deref().unwrap_or(&root.id),
            cut(&one_line(&root.task), 80)
        );
        let issue =
            serde_json::json!({"title": title, "body": body, "labels": ["feature", "priority:medium"]});
        issues += &format!("{issue}\n");
    }
    std::fs::write(out.join("issues.jsonl"), issues)?;
    std::fs::write(out.join("file-issues.sh"), FILE_ISSUES)?;
    std::fs::write(out.join("README.md"), README.replace("{run}", run))?;
    Ok(format!(
        "rustfactory: {} running-work entries, {} rules, {} issues in {}",
        live.len(),
        rules.len(),
        roots.len(),
        out.display()
    ))
}

const FILE_ISSUES: &str = r#"#!/bin/sh
# File issues.jsonl as issues of the factory's repository: sh file-issues.sh <owner>/<repo>
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <owner>/<repo>" >&2; exit 1; }
cd "$(dirname "$0")"
python3 - "$1" <<'EOF'
import json, subprocess, sys
for line in open("issues.jsonl"):
    issue = json.loads(line)
    args = ["gh", "issue", "create", "-R", sys.argv[1], "--title", issue["title"], "--body", issue["body"]]
    for label in issue["labels"]:
        args += ["--label", label]
    subprocess.run(args, check=True)
EOF
"#;

const README: &str = "# The strands-swarm run `{run}`, for a rustfactory product

1. In the factory's repository (a product of the template), copy `ops/product/` over its own:
   `STATE.md` replaces the state, and `memory/` adds the `swarm-*.md` rules; append this
   `memory/MEMORY.md` to the product's index rather than replacing it.
2. Commit and push it to main (state and memory are doc-only).
3. `sh file-issues.sh <owner>/<repo>` files one issue per piece of work the run had going.
4. The code: the agents' repositories and uncommitted work are in the export's `repos/` bundles
   and `worktrees/` (see `manifest.json`); `git fetch <bundle> 'refs/heads/*:refs/heads/*'` brings
   a repository's branches into a clone.
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_lines_become_rules_once_without_their_dates() {
        let memory =
            "- 2026-11-19: 2026-11-19: Use PT for times.\n- 2026-11-20: Use PT for times.\n- Plain rule\n";
        assert_eq!(
            rules(memory),
            vec![
                ("2026-11-19".into(), "Use PT for times.".into()),
                (String::new(), "Plain rule".into())
            ]
        );
        let mut taken = BTreeSet::new();
        assert_eq!(
            rule_name("Use PT for times.", &mut taken),
            "swarm-use-pt-for-times"
        );
        assert_eq!(
            rule_name("Use PT for times!", &mut taken),
            "swarm-use-pt-for-times-2"
        );
    }

    #[test]
    fn state_memory_and_issues_are_written_in_the_factory_s_layout() {
        let dir = tempfile::tempdir().unwrap();
        let agent = |id: &str, parent: &str, status: &str| serde_json::json!({"id": id, "name": format!("n{id}"), "parent": parent, "cwd": "/w", "task": format!("task of {id}"), "status": status, "mailbox": []});
        let saved: SwarmState = serde_json::from_value(serde_json::json!({
            "run_id": "r", "cwd": "/w", "next_id": 4,
            "agents": [agent("a1", "user", "idle"), agent("a2", "a1", "running"), agent("a3", "a1", "cancelled")],
        }))
        .unwrap();
        let journal = r#"{"ts":"t1","from":"a1","kind":"reply","text":"first"}
{"ts":"t2","from":"a1","kind":"reply","text":"latest report"}"#;
        write(
            dir.path(),
            "run1",
            &saved,
            &[],
            journal,
            "- 2026-11-18: Publish CRs.\n",
        )
        .unwrap();

        let state = std::fs::read_to_string(dir.path().join("ops/product/STATE.md")).unwrap();
        assert!(
            state.contains("## Running work") && state.contains("**na2 (a2)**, for na1 (a1): running."),
            "{state}"
        );
        assert!(
            state.contains("Last report (t2): latest report") && !state.contains("a3"),
            "{state}"
        );
        let rule =
            std::fs::read_to_string(dir.path().join("ops/product/memory/swarm-publish-crs.md")).unwrap();
        assert!(
            rule.starts_with("---\nname: swarm-publish-crs\n") && rule.contains("type: feedback"),
            "{rule}"
        );
        let index = std::fs::read_to_string(dir.path().join("ops/product/memory/MEMORY.md")).unwrap();
        assert_eq!(
            index,
            "- [swarm-publish-crs](swarm-publish-crs.md) — Publish CRs.\n"
        );
        let issues = std::fs::read_to_string(dir.path().join("issues.jsonl")).unwrap();
        assert_eq!(issues.lines().count(), 1, "one issue per live root");
        let issue: serde_json::Value = serde_json::from_str(issues.lines().next().unwrap()).unwrap();
        assert!(
            issue["body"].as_str().unwrap().contains("na2 (a2): task of a2"),
            "{issue}"
        );
    }
}
