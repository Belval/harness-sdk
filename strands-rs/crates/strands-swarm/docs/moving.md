# How to bring exported agents back

An export (`swarmctl export self-improve`) is one file, `self-improve.export.tar`. You can bring the agents back in three ways. Pick one per agent; don't run the same agent in two places at once.

## A. The whole swarm on another machine (strands-swarm)

Use this to move everything as it was: all agents, their mail, jobs, schedules and memory.

1. On the new machine, log in as the same user, so the paths match (`/local/home/belvae/workplace/...`): agents store absolute paths. As another user, add `--rename /local/home/belvae=/local/home/$USER --rename /home/belvae=$HOME` to the import in step 4: it rewrites those paths in the repos' places, the state, every conversation, the memory and the config. The swarm's config (`~/.config/strands-swarm`: MCP config, instructions, AWS config) comes along, with files already there kept. The import names each `credential_process` it restored: point those at an account the new user can use (Bedrock and any MCP credentials are the user's own).
2. Copy over `self-improve.export.tar` and `swarmctl-for-new-desktop` (the script).
3. `mwinit`
4. Run:

   ```
   bash swarmctl-for-new-desktop import self-improve.export.tar <old-host>
   ```

   It clones the repos from the bundles and recreates each agent's worktree on its branch, with its uncommitted work. It then rsyncs the non-git directories (quickpdf-target, quickpdf-quickwork) from `<old-host>` over ssh, skipping build output. Finally it restores the state and your memory, and starts the run with the binary that made the export. Without `<old-host>`, copy those directories yourself first.
5. `swarmctl attach self-improve` opens the TUI. Every agent resumes where it was.
6. On the old machine, run `swarmctl stop self-improve` so the agents don't run twice.

## B. One agent in Claude Code

Use this to keep working with a single agent, with its full history, in Claude Code instead of the swarm.

1. Copy the sessions in, if `swarmctl import` hasn't already:

   ```
   tar -xf self-improve.export.tar
   cp -rn self-improve.export/claude-code/projects/. ~/.claude/projects/
   ```

2. Find the agent's line in `self-improve.export/claude-code/SESSIONS.md` and run it, for example:

   ```
   cd /local/home/belvae/workplace/quickpdf-target && claude --resume 7242d89a-...
   ```

   You can also run `claude --resume` with no id in that directory to pick the session from a list.
3. Tell it what to do next. It has its task, its swarm system prompt and every message, tool call and result.

What changes in Claude Code:
- It now uses Claude Code's tools (Bash, Read, Edit, Write…). Swarm tools such as `send_message`, `spawn_agent`, `wait` and `run_background` appear in its history but no longer exist. Tell it: "you are now in Claude Code; use Bash instead of shell, and Task for sub-agents".
- Its reasoning and images were not carried over.
- A tool call that was still running when you exported is not in the session. Ask it to check that step again.
- Its working directory must exist, so for a git worktree, do step A.4 or `git worktree add` first.

## C. The work in a rustfactory factory

Use this to have a factory take the work over as issues and builders.

1. In the factory's repository (a product of the rustfactory template):

   ```
   cp -r self-improve.export/rustfactory/ops/product/STATE.md        ops/product/STATE.md
   cp    self-improve.export/rustfactory/ops/product/memory/swarm-*.md ops/product/memory/
   cat   self-improve.export/rustfactory/ops/product/memory/MEMORY.md >> ops/product/memory/MEMORY.md
   ```

   Then commit and push to main (state and memory are doc-only).
2. File one issue per piece of running work:

   ```
   sh self-improve.export/rustfactory/file-issues.sh <owner>/<repo>
   ```

3. For the code, bring an agent's branches into a clone of its repository:

   ```
   git fetch self-improve.export/repos/<n>.bundle 'refs/heads/*:refs/heads/*'
   ```

   `manifest.json` says which bundle is which repository.

   Note: rustfactory only works on a private GitHub repository. QuickPDF and AWSQuickWork live on code.amazon.com, so they need a GitHub mirror or the CRUX adapter first.

## What is in the export

| Path | What it is |
|---|---|
| `state.tar.gz` | The swarm's run: agents, conversations, mail, jobs, schedules, args, env |
| `strands-swarm` | The binary that made the export; it runs the run after import |
| `manifest.json` | Each live agent's directory, repository, branch, HEAD and uncommitted files |
| `repos/<n>.bundle` | Every branch of each repository the agents use |
| `worktrees/` | Uncommitted work: `<agent>.patch` and `<agent>-untracked.tar.gz` |
| `memory.md` | Your swarm memory (the `remember` rules) |
| `claude-code/` | One Claude Code session per agent, and `SESSIONS.md` with each agent's resume line |
| `rustfactory/` | STATE.md, memory rules and issues in rustfactory's layout |
