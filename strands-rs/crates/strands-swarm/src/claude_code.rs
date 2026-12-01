//! The `claude-code/` part of an export: each live agent's conversation as a Claude Code session
//! (`~/.claude/projects/<dir>/<session>.jsonl`), so `claude --resume <session>` in the agent's
//! directory picks the work up with its whole history.
//!
//! Text, tool calls and tool results carry over; reasoning does not (its signatures are tied to
//! the provider that made them), and images become a note. The swarm's system prompt, which
//! Claude Code replaces with its own, opens the first message so the agent keeps its role and
//! rules. A trailing call that has no result yet (a batch in flight) is dropped.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// Claude Code's project directory name for `cwd`: every character but ASCII letters and digits
/// becomes `-` (`/local/home/x` → `-local-home-x`).
pub fn project_dir(cwd: &Path) -> String {
    let path = cwd.to_string_lossy();
    path.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// A saved strands content block as Claude Code's (Anthropic's) block; `None` to drop it.
fn block(block: &Value) -> Option<Value> {
    if let Some(text) = block.get("text").and_then(Value::as_str) {
        return (!text.is_empty()).then(|| json!({"type": "text", "text": text}));
    }
    if let Some(call) = block.get("toolUse") {
        return Some(json!({
            "type": "tool_use",
            "id": call["toolUseId"],
            "name": call["name"],
            "input": call.get("input").cloned().unwrap_or_else(|| json!({})),
        }));
    }
    if let Some(result) = block.get("toolResult") {
        let parts: Vec<String> = (result["content"].as_array().into_iter().flatten())
            .map(
                |item| match (item.get("text"), item.get("json"), item.get("image")) {
                    (Some(Value::String(text)), _, _) => text.clone(),
                    (_, Some(value), _) => value.to_string(),
                    (_, _, Some(_)) => "[an image, not carried over]".to_owned(),
                    _ => String::new(),
                },
            )
            .collect();
        return Some(json!({
            "type": "tool_result",
            "tool_use_id": result["toolUseId"],
            "content": parts.join("\n"),
            "is_error": result["status"] == "error",
        }));
    }
    None
}

/// One session file's lines for `messages` (saved strands messages), with the system prompt
/// first.
pub fn session_lines(session: &str, cwd: &Path, system: &str, messages: &[Value], when: &str) -> Vec<String> {
    let mut messages: Vec<&Value> = messages.iter().collect();
    // A call with no result yet cannot be resumed.
    while messages.last().is_some_and(|m| {
        m["role"] == "assistant"
            && m["content"]
                .as_array()
                .is_some_and(|c| c.iter().any(|b| b.get("toolUse").is_some()))
    }) {
        messages.pop();
    }
    let mut lines = Vec::new();
    let mut parent = Value::Null;
    for (n, message) in messages.iter().enumerate() {
        let role = message["role"].as_str().unwrap_or("user");
        let mut content: Vec<Value> = (message["content"].as_array().into_iter().flatten())
            .filter_map(block)
            .collect();
        if n == 0 && !system.is_empty() {
            let intro = format!(
                "[Moved from a strands-swarm run. Its system prompt for you was:]\n\n{system}\n\n[End of that prompt; your conversation follows.]"
            );
            content.insert(0, json!({"type": "text", "text": intro}));
        }
        if content.is_empty() {
            content.push(json!({"type": "text", "text": "[reasoning, not carried over]"}));
        }
        let uuid = uuid::Uuid::new_v4().to_string();
        let body = match role {
            "assistant" => json!({
                "id": format!("msg_swarm_{n}"),
                "type": "message",
                "role": "assistant",
                "model": "strands-swarm-export",
                "content": content,
                "stop_reason": if content.iter().any(|b| b["type"] == "tool_use") { "tool_use" } else { "end_turn" },
                "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }),
            _ => json!({"role": "user", "content": content}),
        };
        let line = json!({
            "parentUuid": parent,
            "isSidechain": false,
            "type": if role == "assistant" { "assistant" } else { "user" },
            "message": body,
            "uuid": uuid,
            "timestamp": when,
            "userType": "external",
            "entrypoint": "cli",
            "cwd": cwd,
            "sessionId": session,
            "version": "strands-swarm-export",
        });
        lines.push(line.to_string());
        parent = Value::String(uuid);
    }
    lines
}

/// What one exported session is.
pub struct Exported {
    /// Agent id.
    pub id: String,
    /// Where to resume it.
    pub cwd: PathBuf,
    /// The session id for `claude --resume`.
    pub session: String,
    /// Messages carried.
    pub messages: usize,
}

/// Write the sessions of `agents` (id, name, working directory), read from `run_dir`'s saved
/// snapshots, under `out/projects/`, with a `SESSIONS.md` listing how to resume each.
pub fn write(
    out: &Path,
    run_dir: &Path,
    agents: &[(String, String, PathBuf)],
) -> std::io::Result<Vec<Exported>> {
    let when = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let mut done = Vec::new();
    let mut index = String::from(
        "# Claude Code sessions of the exported agents\n\nCopy `projects/` into `~/.claude/projects/` \
         (`swarmctl import` does), then resume an agent from its directory:\n\n",
    );
    for (id, name, cwd) in agents {
        let snapshot = run_dir.join(format!(
            "sessions/{id}/scopes/agent/{id}/snapshots/snapshot_latest.json"
        ));
        let Ok(text) = std::fs::read_to_string(&snapshot) else {
            continue;
        };
        let Ok(saved) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(messages) = saved["data"]["messages"].as_array() else {
            continue;
        };
        let system = saved["data"]["systemPrompt"].as_str().unwrap_or("");
        let session = uuid::Uuid::new_v4().to_string();
        let lines = session_lines(&session, cwd, system, messages, &when);
        if lines.is_empty() {
            continue;
        }
        let dir = out.join("projects").join(project_dir(cwd));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("{session}.jsonl")), lines.join("\n") + "\n")?;
        index += &format!(
            "- {name} ({id}): `cd {} && claude --resume {session}`\n",
            cwd.display()
        );
        done.push(Exported {
            id: id.clone(),
            cwd: cwd.clone(),
            session,
            messages: lines.len(),
        });
    }
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("SESSIONS.md"), index)?;
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_becomes_a_resumable_chain_without_reasoning_or_a_dangling_call() {
        let messages = vec![
            json!({"role": "user", "content": [{"text": "do it"}]}),
            json!({"role": "assistant", "content": [{"reasoning": {"text": "hm"}}, {"toolUse": {"toolUseId": "t1", "name": "shell", "input": {"command": "ls"}}}]}),
            json!({"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "error", "content": [{"text": "no"}, {"json": {"a": 1}}]}}]}),
            json!({"role": "assistant", "content": [{"text": "done"}]}),
            json!({"role": "user", "content": [{"text": "again"}]}),
            json!({"role": "assistant", "content": [{"toolUse": {"toolUseId": "t2", "name": "shell", "input": {}}}]}),
        ];
        let lines = session_lines(
            "s1",
            Path::new("/w/x"),
            "be good",
            &messages,
            "2026-12-01T00:00:00.000Z",
        );
        let lines: Vec<Value> = lines.iter().map(|l| serde_json::from_str(l).unwrap()).collect();

        assert_eq!(lines.len(), 5, "the call with no result is dropped");
        assert_eq!(lines[0]["parentUuid"], Value::Null);
        for pair in lines.windows(2) {
            assert_eq!(pair[1]["parentUuid"], pair[0]["uuid"]);
        }
        let first = lines[0]["message"]["content"].as_array().unwrap();
        assert!(first[0]["text"].as_str().unwrap().contains("be good") && first[1]["text"] == "do it");
        let call = &lines[1]["message"];
        assert_eq!(
            call["content"].as_array().unwrap().len(),
            1,
            "reasoning is dropped"
        );
        assert_eq!(
            (call["content"][0]["type"].as_str(), call["stop_reason"].as_str()),
            (Some("tool_use"), Some("tool_use"))
        );
        let result = &lines[2]["message"]["content"][0];
        assert_eq!(
            (result["tool_use_id"].as_str(), result["is_error"].as_bool()),
            (Some("t1"), Some(true))
        );
        assert_eq!(result["content"], "no\n{\"a\":1}");
        assert!(lines.iter().all(|l| l["sessionId"] == "s1" && l["cwd"] == "/w/x"));
        assert_eq!(project_dir(Path::new("/local/home/b/.q")), "-local-home-b--q");
    }

    #[test]
    fn sessions_are_written_per_project_and_listed() {
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path().join("run");
        let snap = run.join("sessions/a1/scopes/agent/a1/snapshots");
        std::fs::create_dir_all(&snap).unwrap();
        let saved = json!({"data": {"systemPrompt": "p", "messages": [{"role": "user", "content": [{"text": "hi"}]}]}});
        std::fs::write(snap.join("snapshot_latest.json"), saved.to_string()).unwrap();
        let out = dir.path().join("cc");
        let agents = vec![
            ("a1".into(), "lead".into(), PathBuf::from("/w/x")),
            ("a2".into(), "gone".into(), PathBuf::from("/w")),
        ];

        let done = write(&out, &run, &agents).unwrap();

        assert_eq!(done.len(), 1, "an agent without a saved conversation is skipped");
        assert!(out
            .join(format!("projects/-w-x/{}.jsonl", done[0].session))
            .exists());
        let index = std::fs::read_to_string(out.join("SESSIONS.md")).unwrap();
        assert!(
            index.contains(&format!("cd /w/x && claude --resume {}", done[0].session)),
            "{index}"
        );
    }
}
