//! When to summarize an agent's older turns: by default at 85% of its model's window (850k
//! tokens of a 1M window), or at a fixed token count (`--compact-at`, `spawn_agent`'s
//! `compact_at`) when that is smaller.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::dashboard::{ContextControl, SUMMARY_KEEPS};
use async_trait::async_trait;
use futures::StreamExt;
use strands_agents::context_manager::strategies::{
    flatten_messages_to_content, format_summarized, CHARS_PER_TOKEN, SUMMARIZATION_SYSTEM_PROMPT,
    SUMMARIZED_PREFIX,
};
use strands_agents::context_manager::{ContextState, ContextStrategy, AUTO_SUMMARIZE_UTILIZATION};
use strands_agents::models::{
    estimate_tokens_heuristic, AgentMetadata, AggregatedItem, CountTokensOptions, StreamOptions,
    DEFAULT_CONTEXT_WINDOW_LIMIT,
};
use strands_agents::types::{ContentBlock, Message, Role, SystemPrompt};
use strands_agents::{Agent, Error, Model, Result};

/// The input size (tokens) at which older turns are summarized: the context manager's own 85%
/// mark of `window`, or `compact_at` when given and smaller, and never so high that the input
/// plus `max_output` (the model's `max_tokens`, which providers count against the window) would
/// no longer fit: a 200k window with 64k of output takes 136k of input, below 85%.
pub fn compaction_point(window: u64, max_output: u64, compact_at: Option<u64>) -> u64 {
    let auto = (window as f64 * AUTO_SUMMARIZE_UTILIZATION) as u64;
    // Never below a quarter of the window, however large the output claims to be.
    let fits = window.saturating_sub(max_output).max(window / 4);
    let auto = auto.min(fits);
    compact_at.map_or(auto, |at| auto.min(at)).max(1)
}

/// The utilization (share of `window`) at which to summarize: [`compaction_point`] over `window`.
pub fn compaction_utilization(window: u64, max_output: u64, compact_at: Option<u64>) -> f64 {
    compaction_point(window, max_output, compact_at) as f64 / window.max(1) as f64
}

/// [`compaction_point`] for `model`'s window and output limit.
pub fn point_of(model: &dyn Model, compact_at: Option<u64>) -> u64 {
    compaction_point(
        window_of(model),
        model.max_output_tokens().unwrap_or(0),
        compact_at,
    )
}

/// The window the context manager assumes for `model`: its own, else the same default.
pub fn window_of(model: &dyn Model) -> u64 {
    model
        .context_window_limit()
        .filter(|window| *window > 0)
        .unwrap_or(DEFAULT_CONTEXT_WINDOW_LIMIT)
}

/// Most summarize passes in one model call: a second runs only when the first left the context
/// above the compaction point (a summary much longer than expected, say).
const MAX_PASSES: usize = 2;

/// After a compaction that changed nothing (the summarizer failed, or nothing could be cut), the
/// automatic retries wait until the input has grown by this share of what it was then…
const RETRY_GROWTH: f64 = 0.10;
/// …or this many model calls have passed. Overflow and `context` requests retry at once.
const RETRY_CALLS: u32 = 10;

/// Most of the summarizer's window one summarizer call's slice of the transcript may take,
/// leaving the rest for the prompt, the summary so far and the output. At 850k of a 1M window the
/// ~425k tokens to summarize go in one call; a 200k-window summarizer gets 100k slices.
const SLICE_SHARE: f64 = 0.5;
/// Smallest slice, in estimated tokens.
const MIN_SLICE: u64 = 1_000;
/// How often a slice the summarizer rejects as too long is halved before compaction fails.
const MAX_HALVINGS: u32 = 4;
/// Tries of one summarizer call that fails transiently, the first included…
const SUMMARY_ATTEMPTS: u32 = 3;
/// …the first retry after this, each next one after twice the last.
const SUMMARY_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(5);

/// The SDK's summarizer prompt (so [`crate::cost::SidePurpose`] still tells the call apart),
/// plus the promises still open: a summary that keeps the facts but drops "the clip by 11 AM"
/// leaves the agent nothing to keep it.
fn summary_prompt() -> String {
    format!("{SUMMARIZATION_SYSTEM_PROMPT}\n\n{COMMITMENTS}")
}

/// What a summary ends with, beyond the SDK's prompt.
const COMMITMENTS: &str = "End with a list of every commitment still open: what was promised, to \
     whom, and by when (the time as written), and whether anything (a schedule, job, child or todo) \
     will bring it back.";

/// What the SDK's summarizer prompt asks a summary to keep, without its role and its `<content>`
/// framing: the asks of a [`Fork`]'s instruction.
fn summary_asks() -> &'static str {
    let asks = SUMMARIZATION_SYSTEM_PROMPT;
    let asks = asks
        .strip_prefix("You are a summarization assistant. ")
        .unwrap_or(asks);
    asks.split("\nOutput only").next().unwrap_or(asks).trim_end()
}

/// The request a summary sends when it forks the agent's own: the agent's system prompt, tools
/// and session, so the history it shares with the agent's last call is a prompt-cache read
/// (0.1x input) instead of fresh input. The cache point goes where the agent's calls put it, at
/// the end of the history: the instruction appended after it is the one trailing block.
struct Fork {
    options: StreamOptions,
}

impl Fork {
    /// `agent`'s request, when its side calls run on its own model (an `--side-model` that differs
    /// shares no cache with it) and its tools can be listed as its calls list them.
    fn of(agent: &Agent) -> Option<Self> {
        let own = agent.model().model_id()?;
        if agent.aux_model().model_id()? != own {
            return None;
        }
        let mut tool_specs: Vec<_> = agent.tools().iter().map(|t| t.spec().clone()).collect();
        if let Some(background) = agent.background_tasks() {
            tool_specs = background.rewrite_tool_specs(tool_specs).ok()?;
        }
        Some(Self {
            options: StreamOptions {
                system_prompt: agent.system_prompt(),
                tool_specs,
                dynamic_trailing_blocks: Some(1),
                agent_metadata: agent.session_manager().map(|manager| AgentMetadata {
                    session_id: Some(manager.session_id().to_owned()),
                }),
                ..Default::default()
            },
        })
    }

    /// The summary of `messages[1..cut]`, asked of `model` after the whole of `messages` as the
    /// agent sends them, when the request fits `model`'s window: `tokens` is the projected input
    /// of the history, `scale` real tokens per estimated one. `None` (the caller then takes the
    /// sliced path) when it does not fit, or the reply has a tool call or no text, or the request
    /// failed for good; a cancel and a transient error that outlasts the retries are errors.
    async fn summarize(
        &self,
        model: &Arc<dyn Model>,
        messages: &[Message],
        cut: usize,
        earlier: bool,
        tokens: u64,
        scale: f64,
    ) -> Result<Option<String>> {
        let Some(last) = messages.last().filter(|m| m.role == Role::User) else {
            return Ok(None);
        };
        let instruction = ContentBlock::Text(fork_instruction(messages, cut, earlier));
        let added = (heuristic_blocks(std::slice::from_ref(&instruction)) as f64 * scale) as u64;
        let room = window_of(model.as_ref()).saturating_sub(model.max_output_tokens().unwrap_or(0));
        if tokens + added > room {
            return Ok(None);
        }
        let mut request = messages.to_vec();
        let mut content = last.content.clone();
        content.push(instruction);
        *request.last_mut().expect("a last message") = Message::new(Role::User, content);
        let call = with_retries(|| fork_once(model, &request, &self.options));
        match crate::cost::fork(crate::cost::SidePurpose::Summarizer, call).await {
            Ok(Some(summary)) => Ok(Some(summary)),
            Ok(None) => {
                tracing::warn!("the forked summary had a tool call or no text, summarizing in slices");
                Ok(None)
            }
            Err(error) if matches!(error, Error::Cancelled) || crate::retry::is_transient(&error) => {
                Err(error)
            }
            Err(error) => {
                tracing::warn!("error=<{error}> | the forked summary failed, summarizing in slices");
                Ok(None)
            }
        }
    }
}

/// The instruction a [`Fork`] appends to the last of `messages`: summarize messages 2 to `cut`
/// (counting from 1), folding in the summary of still older turns the first carries if `earlier`.
fn fork_instruction(messages: &[Message], cut: usize, earlier: bool) -> String {
    let total = messages.len();
    let ends = opening(&messages[cut - 1]);
    let earlier = match earlier {
        true => {
            " Message 1 also carries a summary of still older turns after the task: fold it into \
             yours, which replaces it."
        }
        false => "",
    };
    format!(
        "[Context summary, asked by the harness, not by the user]\nYour context is nearly full, so \
         older turns of this conversation are about to be replaced by a summary that you write now. \
         Summarize messages 2 to {cut} of its {total} messages: everything after the first message \
         (the task, which is kept verbatim: leave it out) up to and including message {cut}, which \
         starts with {ends}.{earlier} Messages {} to {total} stay as they are: leave them out too.\
         \n\n{asks}\n\n{COMMITMENTS}\n\nReply with the summary as plain text only: call no tools, \
         add no preamble, and do not go on with the task.",
        cut + 1,
        asks = summary_asks(),
    )
}

/// How `message` starts, quoted, for an instruction to point at it.
fn opening(message: &Message) -> String {
    let flat = flatten_messages_to_content(std::slice::from_ref(message));
    let words: Vec<&str> = flat
        .iter()
        .skip(1)
        .filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .flat_map(str::split_whitespace)
        .collect();
    let mut start: String = words.join(" ").chars().take(OPENING_CHARS).collect();
    if start.chars().count() == OPENING_CHARS {
        start.push('…');
    }
    match message.content.first() {
        Some(ContentBlock::ToolResult(result)) => {
            format!("the result of tool call `{}` (\"{start}\")", result.tool_use_id)
        }
        _ => format!("\"{start}\""),
    }
}

/// Characters of a message's start that [`opening`] quotes.
const OPENING_CHARS: usize = 80;

/// Why automatic compaction is holding off: the input it last failed at, and the calls left.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Backoff {
    tokens: u64,
    calls_left: u32,
}

/// What [`CompactAt`] reports when it summarized, or tried to and failed.
#[derive(Debug, Clone, PartialEq)]
pub enum Compaction {
    /// Older turns were summarized.
    Done {
        /// The call's projected input that set it off, before cache pruning trimmed any of it.
        before: u64,
        /// Estimated input tokens after.
        after: u64,
    },
    /// The summarizer failed; the context was left as it was.
    Failed {
        /// Projected input tokens, still to be sent.
        tokens: u64,
        /// The summarizer's error.
        error: String,
    },
}

/// Told each [`Compaction`], so a failure is seen rather than only logged.
pub type CompactedSink = Arc<dyn Fn(Compaction) + Send + Sync>;

/// Summarizes an agent's older turns once the projected input reaches the compaction point of
/// its current model (so a `/model` switch moves the point with the window), on overflow, or
/// when the agent asked through its `context` tool.
///
/// It summarizes down to half the point, choosing how many leading messages go into the
/// summary from their token counts, so the next calls have room to grow before compacting again
/// (a fixed "all but the last few" or a share would leave a big tail above the point). The
/// first message (the task) stays verbatim; the summary goes after it in the same message and is
/// folded into the next summary. On request it keeps only the latest [`SUMMARY_KEEPS`] messages.
pub struct CompactAt {
    compact_at: Option<u64>,
    control: Option<Arc<ContextControl>>,
    sink: Option<CompactedSink>,
    /// Set by [`CompactAt::arm`] to `Some(requested)`: run on this pipeline pass even if an
    /// earlier strategy brought the context under the point (as long as it is still above the
    /// target).
    armed: Mutex<Option<bool>>,
    /// Set when a compaction changed nothing; cleared by the next one that does.
    backoff: Mutex<Option<Backoff>>,
    /// Set by [`CompactAt::arm`]: real tokens per estimated token of the messages, from the
    /// pass's projection before any strategy edited them. See [`CompactAt::tokens`].
    scale: Mutex<Option<f64>>,
    /// Set by [`CompactAt::arm`]: the pass's projected input before any strategy edited it, so a
    /// report says the size that set compaction off, not what was left after pruning.
    reached: Mutex<Option<u64>>,
}

impl CompactAt {
    /// Compact at `compact_at` tokens, or at 85% of the window when `None` or smaller.
    pub fn new(compact_at: Option<u64>) -> Self {
        Self {
            compact_at,
            control: None,
            sink: None,
            armed: Mutex::new(None),
            backoff: Mutex::new(None),
            scale: Mutex::new(None),
            reached: Mutex::new(None),
        }
    }

    /// Also summarize once after each request made through `control`.
    pub fn on_request(mut self, control: Arc<ContextControl>) -> Self {
        self.control = Some(control);
        self
    }

    /// Report each compaction, and each failed one, to `sink`.
    pub fn on_compacted(mut self, sink: Option<CompactedSink>) -> Self {
        self.sink = sink;
        self
    }

    /// Whether this pipeline pass will compact; if so, it will even if an earlier strategy
    /// brings utilization back under the point. Takes a pending summarize request.
    pub fn arm(&self, ctx: &ContextState<'_>) -> bool {
        let window = window_of(ctx.agent.model().as_ref());
        let estimated = heuristic(ctx.messages).max(1);
        *self.scale.lock() = Some(input_tokens(ctx, window) as f64 / estimated as f64);
        let due = self.due(ctx);
        if let Some(requested) = due {
            *self.reached.lock() = Some(input_tokens(ctx, window));
            let mut armed = self.armed.lock();
            *armed = Some(requested || *armed == Some(true));
        }
        due.is_some()
    }

    /// `Some(requested)` when this pass is to compact: on request, overflow, or at the point
    /// unless a recent failure is being backed off from.
    fn due(&self, ctx: &ContextState<'_>) -> Option<bool> {
        let requested = self.control.as_ref().is_some_and(|c| c.take_summarize_request());
        let model = ctx.agent.model();
        let window = window_of(model.as_ref());
        let max_output = model.max_output_tokens().unwrap_or(0);
        let at_point = ctx.utilization >= compaction_utilization(window, max_output, self.compact_at)
            && !self.backing_off(input_tokens(ctx, window));
        (requested || ctx.overflow || at_point).then_some(requested)
    }

    fn backing_off(&self, tokens: u64) -> bool {
        self.backoff.lock().is_some_and(|backoff| {
            backoff.calls_left > 0 && (tokens as f64) < backoff.tokens as f64 * (1.0 + RETRY_GROWTH)
        })
    }

    /// One more model call towards the end of a backoff.
    fn tick(&self) {
        if let Some(backoff) = self.backoff.lock().as_mut() {
            backoff.calls_left = backoff.calls_left.saturating_sub(1);
        }
    }
}

#[async_trait]
impl ContextStrategy for CompactAt {
    fn name(&self) -> &str {
        "compact"
    }

    async fn apply(&self, ctx: &mut ContextState<'_>) -> Result<bool> {
        let compacted = self.compact(ctx).await;
        // After deciding, so `arm` and `apply` in one pass see the same backoff.
        self.tick();
        compacted
    }
}

impl CompactAt {
    fn report(&self, compaction: Compaction) {
        if let Some(sink) = &self.sink {
            sink(compaction);
        }
    }

    /// This pass's input in real tokens. The projection starts from the provider's count, but
    /// once a strategy edits the messages the SDK re-estimates them alone, by characters: no
    /// system prompt or tools, and code and JSON weigh more than four characters a token. That
    /// read 30-40% low (113k for a 186k-token input), so compaction stopped ~50k above its
    /// target. Scale the messages' estimate by the ratio seen before any edit instead.
    fn tokens(&self, ctx: &ContextState<'_>, window: u64) -> u64 {
        match self.scale.lock().take() {
            Some(scale) => (heuristic(ctx.messages) as f64 * scale).round() as u64,
            None => input_tokens(ctx, window),
        }
    }

    async fn compact(&self, ctx: &mut ContextState<'_>) -> Result<bool> {
        let armed = self.armed.lock().take();
        let due = self.due(ctx);
        if armed.is_none() && due.is_none() {
            return Ok(false);
        }
        let requested = armed == Some(true) || due == Some(true);
        let model = ctx.agent.model();
        let window = window_of(model.as_ref());
        let point = point_of(model.as_ref(), self.compact_at);
        let before = self.tokens(ctx, window);
        let reached = self.reached.lock().take().map_or(before, |r| r.max(before));
        let target = if requested { 0 } else { point / 2 };
        // Armed, but an earlier strategy (pruning) already took it under the target.
        if !requested && !ctx.overflow && before <= target {
            return Ok(false);
        }
        let model = ctx.agent.aux_model();
        // Only the first pass forks: after it the history no longer matches the cached one, and
        // a request over the window (an overflow) is sliced.
        let fork = (!ctx.overflow).then(|| Fork::of(ctx.agent)).flatten();
        let mut tokens = before;
        let mut passes = 0;
        let mut failure = None;
        while passes < MAX_PASSES && (passes == 0 || tokens >= point) {
            let fork = fork.as_ref().filter(|_| passes == 0);
            match summarize_down_to(ctx.messages, tokens, target, &model, fork).await {
                Ok(Some(after)) => tokens = after,
                Ok(None) => break,
                // A shutdown or reload cut the summary short: not a failure, nothing to back off.
                Err(Error::Cancelled) if passes == 0 => return Ok(false),
                Err(Error::Cancelled) => break,
                Err(error) => {
                    failure = Some(error.to_string());
                    break;
                }
            }
            passes += 1;
        }
        if let (0, Some(error)) = (passes, failure) {
            self.report(Compaction::Failed { tokens, error });
        }
        if passes == 0 {
            tracing::warn!(
                "tokens=<{before}>, retry_growth=<{RETRY_GROWTH}>, retry_calls=<{RETRY_CALLS}> | compaction changed nothing, backing off"
            );
            *self.backoff.lock() = Some(Backoff {
                tokens: before,
                calls_left: RETRY_CALLS,
            });
            return Ok(false);
        }
        *self.backoff.lock() = None;
        tracing::info!("before=<{before}>, after=<{tokens}>, passes=<{passes}> | compacted the context");
        self.report(Compaction::Done {
            before: reached,
            after: tokens,
        });
        Ok(true)
    }
}

/// The projected input of this pipeline pass, in tokens.
fn input_tokens(ctx: &ContextState<'_>, window: u64) -> u64 {
    (ctx.utilization * window as f64).round() as u64
}

/// One pass: summarize the leading messages (after the first) that bring `tokens` (the projected
/// input, system prompt and tools included) down to `target`, keeping at least the latest
/// [`SUMMARY_KEEPS`]. Returns the estimated input afterwards, `None` when nothing could be
/// summarized, or the summarizer's error; either way the context is then left as it was. With a
/// `fork`, the summary is first asked of the agent's own request ([`Fork`]).
async fn summarize_down_to(
    messages: &mut Vec<Message>,
    tokens: u64,
    target: u64,
    model: &Arc<dyn Model>,
    fork: Option<&Fork>,
) -> Result<Option<u64>> {
    let Some(first) = messages.first().filter(|m| m.role == Role::User) else {
        return Ok(None);
    };
    let (earlier, task): (Vec<ContentBlock>, Vec<ContentBlock>) = first
        .content
        .iter()
        .cloned()
        .partition(|block| is_summary(block) || is_carried(block));
    let (old_carried, earlier): (Vec<ContentBlock>, Vec<ContentBlock>) =
        earlier.into_iter().partition(is_carried);
    let sizes: Vec<u64> = messages
        .iter()
        .map(|m| heuristic(std::slice::from_ref(m)))
        .collect();
    // The projection counts the system prompt and tools too; scaling the per-message estimates
    // up to it overestimates what a message weighs, which errs towards summarizing more.
    let scale = tokens as f64 / sizes.iter().sum::<u64>().max(1) as f64;
    let excess = tokens.saturating_sub(target) as f64;
    let Some(last) = messages.len().checked_sub(SUMMARY_KEEPS) else {
        return Ok(None);
    };
    // `cut` is the first message kept after the summary; an assistant message, so the summary's
    // range ends with a user message and no tool call loses its result.
    let mut removed = heuristic_blocks(&earlier) as f64 * scale;
    let mut cut = None;
    for index in 2..=last {
        removed += sizes[index - 1] as f64 * scale;
        if messages[index].role == Role::Assistant && messages[index - 1].role == Role::User {
            cut = Some((index, removed));
            if removed >= excess {
                break;
            }
        }
    }
    let Some((cut, mut removed)) = cut else {
        return Ok(None);
    };
    // The request this turn answers stays verbatim: carried into message 0 when it falls in the
    // summarized range, still carried while no newer turn has started, dropped once one has.
    let carried = match turn_opener(messages) {
        Some(index) if index < cut => carry(&messages[index]),
        Some(_) => None,
        None => old_carried.first().cloned(),
    };
    removed += heuristic_blocks(&old_carried) as f64 * scale;
    let forked = match fork {
        Some(fork) => {
            fork.summarize(model, messages, cut, !earlier.is_empty(), tokens, scale)
                .await?
        }
        None => None,
    };
    let summary = match forked {
        Some(summary) => summary,
        None => summarize_in_slices(
            model,
            earlier,
            flatten_messages_to_content(&messages[1..cut]),
            scale,
        )
        .await
        .inspect_err(|error| {
            if !matches!(error, Error::Cancelled) {
                tracing::warn!("error=<{error}> | summarizing older turns failed");
            }
        })?,
    };
    let text = format_summarized(
        &format!("{} messages", cut - 1),
        removed.round() as u64,
        Some(&summary),
    );
    let mut added = vec![ContentBlock::Text(text)];
    added.extend(carried);
    let added_tokens = heuristic_blocks(&added) as f64 * scale;
    let mut kept = task;
    kept.extend(added);
    messages[0].content = kept;
    messages.drain(1..cut);
    Ok(Some(
        (tokens as f64 - removed + added_tokens).max(0.0).round() as u64
    ))
}

/// How the copy of the request a turn answers starts in message 0 ([`carry`]).
const CARRIED_PREFIX: &str = "[The message this turn answers, kept verbatim through summaries]";
/// Characters of that request [`carry`] keeps.
const CARRIED_CHARS: usize = 20_000;

fn is_carried(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::Text(text) if text.starts_with(CARRIED_PREFIX))
}

/// The latest user message after the first that holds no tool result: the mail or prompt the
/// current turn answers, whose text a summary would otherwise only paraphrase.
fn turn_opener(messages: &[Message]) -> Option<usize> {
    (1..messages.len()).rev().find(|&index| {
        let message = &messages[index];
        message.role == Role::User
            && !message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolResult(_)))
            && message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::Text(text) if !text.trim().is_empty()))
    })
}

/// `message`'s text as the block [`summarize_down_to`] keeps in message 0, cut at
/// [`CARRIED_CHARS`]; `None` when it has none.
fn carry(message: &Message) -> Option<ContentBlock> {
    let text = message.text();
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let mut kept: String = text.chars().take(CARRIED_CHARS).collect();
    let more = text.chars().count().saturating_sub(CARRIED_CHARS);
    if more > 0 {
        kept.push_str(&format!("\n[… {more} more characters, covered by the summary]"));
    }
    Some(ContentBlock::Text(format!("{CARRIED_PREFIX}\n{kept}")))
}

fn is_summary(block: &ContentBlock) -> bool {
    matches!(block, ContentBlock::Text(text) if text.starts_with(SUMMARIZED_PREFIX))
}

fn heuristic(messages: &[Message]) -> u64 {
    estimate_tokens_heuristic(messages, &CountTokensOptions::default())
}

fn heuristic_blocks(blocks: &[ContentBlock]) -> u64 {
    heuristic(&[Message::new(Role::User, blocks.to_vec())])
}

/// Summarizes `earlier` (the summary so far, if any) followed by `content` in calls that fit the
/// summarizer's window: each gets the summary so far and the next slice of `content`, of at most
/// [`SLICE_SHARE`] of that window, with `scale` real tokens per estimated one. A slice the
/// summarizer still rejects as too long is halved and sent again, up to [`MAX_HALVINGS`] times.
async fn summarize_in_slices(
    model: &Arc<dyn Model>,
    earlier: Vec<ContentBlock>,
    content: Vec<ContentBlock>,
    scale: f64,
) -> Result<String> {
    let window = window_of(model.as_ref()) as f64;
    let mut budget = ((window * SLICE_SHARE / scale.max(f64::EPSILON)) as u64).max(MIN_SLICE);
    let mut summary = earlier;
    let mut rest = VecDeque::from(content);
    let (mut halvings, mut summarized, mut calls) = (0, 0.0, 0);
    loop {
        let slice = take_slice(&mut rest, budget);
        let mut input = summary.clone();
        input.extend(slice.iter().cloned());
        match summarize(model, input).await {
            Ok(text) if rest.is_empty() => {
                if calls > 0 {
                    tracing::info!("calls=<{}>, budget=<{budget}> | summarized in slices", calls + 1);
                }
                return Ok(text);
            }
            Ok(text) => {
                calls += 1;
                summarized += heuristic_blocks(&slice) as f64 * scale;
                let header = format_summarized("the turns before", summarized.round() as u64, Some(&text));
                summary = vec![ContentBlock::Text(header)];
            }
            Err(Error::ContextWindowOverflow(error)) if halvings < MAX_HALVINGS => {
                tracing::warn!(
                    "budget=<{budget}>, error=<{error}> | summarizer input too long, halving the slice"
                );
                halvings += 1;
                budget = (budget / 2).max(MIN_SLICE);
                for block in slice.into_iter().rev() {
                    rest.push_front(block);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

/// Takes the leading blocks of `rest` that estimate at most `budget` tokens, at least one; a text
/// block that does not fit is split to fill the slice.
fn take_slice(rest: &mut VecDeque<ContentBlock>, budget: u64) -> Vec<ContentBlock> {
    let mut slice = Vec::new();
    let mut size = 0;
    while let Some(block) = rest.pop_front() {
        let weight = heuristic_blocks(std::slice::from_ref(&block));
        if size + weight <= budget {
            size += weight;
            slice.push(block);
            continue;
        }
        let room = (budget - size) as usize * CHARS_PER_TOKEN;
        match block {
            // `room` is at least one token's characters, so at least one character fits.
            ContentBlock::Text(text) if room > 0 => {
                let mut at = room.min(text.len());
                while !text.is_char_boundary(at) {
                    at -= 1;
                }
                slice.push(ContentBlock::Text(text[..at].to_owned()));
                if at < text.len() {
                    rest.push_front(ContentBlock::Text(text[at..].to_owned()));
                }
            }
            block if slice.is_empty() => slice.push(block),
            block => rest.push_front(block),
        }
        break;
    }
    slice
}

/// One summary of `content`, on the agent's auxiliary model. A call that fails transiently
/// (throttling, a dropped stream) is tried again, [`SUMMARY_ATTEMPTS`] times in all: the agent's
/// own calls are retried by its event loop, side calls are not, and a failed compaction holds off
/// for ten calls, each sent at the full size. A reply with no text (about one summary in a few
/// hundred) is asked for once more, at once.
async fn summarize(model: &Arc<dyn Model>, content: Vec<ContentBlock>) -> Result<String> {
    let mut blocks = vec![ContentBlock::text("<content>")];
    blocks.extend(content);
    blocks.push(ContentBlock::text("</content>"));
    let messages = [Message::new(Role::User, blocks)];
    if let Some(summary) = with_retries(|| summarize_once(model, &messages)).await? {
        return Ok(summary);
    }
    tracing::warn!("the summarizer returned no text, asking once more");
    with_retries(|| summarize_once(model, &messages))
        .await?
        .ok_or_else(|| Error::other("the summarizer returned no text"))
}

/// `call` until it succeeds or fails for good, [`SUMMARY_ATTEMPTS`] times at most.
async fn with_retries<T, F: std::future::Future<Output = Result<T>>>(call: impl Fn() -> F) -> Result<T> {
    let mut attempt = 1;
    loop {
        match call().await {
            Err(error) if attempt < SUMMARY_ATTEMPTS && crate::retry::is_transient(&error) => {
                let delay = SUMMARY_RETRY_DELAY * 2u32.pow(attempt - 1);
                tracing::warn!("attempt=<{attempt}>, delay=<{delay:?}>, error=<{error}> | summarizer call failed, retrying");
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            result => return result,
        }
    }
}

/// One forked summary ([`Fork`]): its text, `None` when the reply calls a tool or has no text.
async fn fork_once(
    model: &Arc<dyn Model>,
    messages: &[Message],
    options: &StreamOptions,
) -> Result<Option<String>> {
    let mut stream = model.stream_aggregated(messages, options);
    let mut reply = None;
    while let Some(item) = stream.next().await {
        if let AggregatedItem::Result(result) = item? {
            reply = Some(result.message);
        }
    }
    Ok(reply
        .filter(|message| message.tool_uses().next().is_none())
        .map(|message| message.text().trim().to_owned())
        .filter(|text| !text.is_empty()))
}

/// One summary: its text, `None` when the reply has none.
async fn summarize_once(model: &Arc<dyn Model>, messages: &[Message]) -> Result<Option<String>> {
    let options = StreamOptions {
        system_prompt: Some(SystemPrompt::Text(summary_prompt())),
        ..Default::default()
    };
    let mut stream = model.stream_aggregated(messages, &options);
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        if let AggregatedItem::Result(result) = item? {
            text = result.message.text();
        }
    }
    Ok(Some(text.trim().to_owned()).filter(|summary| !summary.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use strands_agents::context_manager::{ContextManager, ContextManagerConfig, ContextManagerOption};
    use strands_agents::models::ModelEventStream;
    use strands_agents::testing::{MockMessageModel, MockResponse};
    use strands_agents::types::{ToolResultBlock, ToolResultContent, ToolUseBlock};
    use strands_agents::Agent;

    /// A task, then `turns` tool calls with ~300-token results.
    fn tool_loop(turns: usize) -> Vec<Message> {
        tool_loop_of(turns, 300)
    }

    /// A task, then `turns` tool calls with results of about `tokens` tokens each.
    fn tool_loop_of(turns: usize, tokens: usize) -> Vec<Message> {
        let mut messages = vec![Message::user("the task")];
        for i in 0..turns {
            let id = format!("t{i}");
            let call = ToolUseBlock::new("shell", id.clone(), serde_json::json!({ "command": "ls" }));
            messages.push(Message::new(Role::Assistant, vec![ContentBlock::ToolUse(call)]));
            let output = ToolResultContent::Text(format!("output {i} {}", "x".repeat(tokens * 4)));
            messages.push(Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResultBlock::success(
                    id,
                    vec![output],
                ))],
            ));
        }
        messages
    }

    type Events = Arc<Mutex<Vec<Compaction>>>;

    fn compact(compact_at: Option<u64>, control: Option<Arc<ContextControl>>) -> (Arc<CompactAt>, Events) {
        let events: Events = Arc::default();
        let sink = Arc::clone(&events);
        let mut strategy = CompactAt::new(compact_at)
            .on_compacted(Some(Arc::new(move |compaction| sink.lock().push(compaction))));
        if let Some(control) = control {
            strategy = strategy.on_request(control);
        }
        (Arc::new(strategy), events)
    }

    fn pipeline(strategies: Vec<Arc<dyn ContextStrategy>>) -> Arc<ContextManager> {
        let config = ContextManagerConfig {
            strategies: Some(strategies),
            ..Default::default()
        };
        ContextManager::from(ContextManagerOption::Config(config)).unwrap()
    }

    fn manager(
        compact_at: Option<u64>,
        control: Option<Arc<ContextControl>>,
    ) -> (Arc<ContextManager>, Events) {
        let (compact, events) = compact(compact_at, control);
        (pipeline(vec![compact]), events)
    }

    /// One pipeline pass at a projected `tokens`; whether it changed the context.
    async fn pass(
        manager: &ContextManager,
        agent: &Agent,
        messages: &mut Vec<Message>,
        tokens: u64,
        overflow: bool,
    ) -> bool {
        manager
            .run_strategies_on(agent, messages, Some(tokens), overflow)
            .await
            .unwrap()
    }

    /// An agent whose summaries take the sliced path: its side calls run on the same mock under
    /// another model id, which shares no cache with the agent's (see [`forking`]).
    fn agent(summaries: &[&str]) -> (Agent, Arc<MockMessageModel>) {
        let (_, model) = forking(summaries);
        let side = Renamed(Arc::clone(&model));
        let agent = Agent::builder()
            .model(model.clone())
            .aux_model(side)
            .build()
            .unwrap();
        (agent, model)
    }

    /// An agent whose side calls run on its own model, so summaries fork its request.
    fn forking(summaries: &[&str]) -> (Agent, Arc<MockMessageModel>) {
        let responses = summaries
            .iter()
            .map(|text| MockResponse::message(Message::assistant(*text)))
            .collect();
        let model = MockMessageModel::shared(responses);
        (Agent::builder().model(model.clone()).build().unwrap(), model)
    }

    /// A mock under another model id.
    struct Renamed(Arc<MockMessageModel>);

    impl Model for Renamed {
        fn model_id(&self) -> Option<String> {
            Some("side-model".into())
        }

        fn stream<'a>(&'a self, messages: &'a [Message], options: &'a StreamOptions) -> ModelEventStream<'a> {
            self.0.stream(messages, options)
        }
    }

    fn assert_well_formed(messages: &[Message]) {
        assert_eq!(messages[0].role, Role::User);
        for pair in messages.windows(2) {
            assert_ne!(pair[0].role, pair[1].role, "roles alternate");
        }
        let calls: Vec<String> = messages
            .iter()
            .flat_map(|m| m.tool_uses())
            .map(|c| c.tool_use_id.clone())
            .collect();
        for result in messages.iter().flat_map(|m| m.tool_results()) {
            assert!(
                calls.contains(&result.tool_use_id),
                "result {} has its call",
                result.tool_use_id
            );
        }
    }

    #[tokio::test]
    async fn a_conversation_at_1_4x_the_point_ends_below_half_of_it_after_one_call() {
        let (agent, model) = agent(&["SUMMARY one"]);
        // The mock has no window, so 200k is assumed: the point is `compact_at`.
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let before = heuristic(&messages);
        assert!((13_500..15_500).contains(&before), "{before} tokens");

        let changed = pass(&manager, &agent, &mut messages, before, false).await;

        assert!(changed);
        assert_eq!(model.call_count(), 1);
        let after = heuristic(&messages);
        assert!(after <= 5_000, "{after} tokens left");
        assert!(after > 2_500, "only what is needed is summarized: {after}");
        assert_well_formed(&messages);
        assert!(
            messages[0].text().starts_with("the task"),
            "the task stays verbatim"
        );
        assert!(messages[0].text().contains("SUMMARY one"));
        let reported = events.lock().clone();
        assert!(
            matches!(reported[..], [Compaction::Done { before: b, after }] if b == before && after <= 5_000),
            "{reported:?}"
        );
        // The summarizer saw the turns as text: Bedrock refuses tool calls in a user message.
        let (input, _) = &model.calls()[0];
        assert!(input[0]
            .content
            .iter()
            .all(|b| matches!(b, ContentBlock::Text(_))));
        assert!(input[0].text().contains("[tool call shell]"));
    }

    #[tokio::test]
    async fn the_request_a_turn_answers_stays_verbatim_until_a_newer_turn_starts() {
        let (agent, _model) = agent(&["SUMMARY one", "SUMMARY two", "SUMMARY three"]);
        let (manager, _events) = manager(Some(10_000), None);
        let mut messages = tool_loop(2);
        messages.push(Message::user("please fix bug #42 in parser.rs"));
        messages.extend(tool_loop(45).into_iter().skip(1));
        let before = heuristic(&messages);
        assert!(pass(&manager, &agent, &mut messages, before, false).await);
        assert_well_formed(&messages);
        let first = messages[0].text();
        assert!(
            first.starts_with("the task") && first.contains("SUMMARY one"),
            "{first}"
        );
        assert!(
            first.contains(&format!("{CARRIED_PREFIX}\nplease fix bug #42 in parser.rs")),
            "{first}"
        );

        // Still the current turn at the next summary: carried again, once.
        messages.extend(tool_loop(45).into_iter().skip(1));
        let before = heuristic(&messages);
        assert!(pass(&manager, &agent, &mut messages, before, false).await);
        let first = messages[0].text();
        assert!(
            first.contains("SUMMARY two") && !first.contains("SUMMARY one"),
            "{first}"
        );
        assert_eq!(first.matches("please fix bug #42").count(), 1, "{first}");

        // A newer turn that the summary leaves alone retires the old copy.
        messages.push(Message::new(
            Role::Assistant,
            vec![ContentBlock::Text("done".into())],
        ));
        messages.push(Message::user("next: bug #43"));
        messages.extend(tool_loop(45).into_iter().skip(1));
        let before = heuristic(&messages);
        assert!(pass(&manager, &agent, &mut messages, before, false).await);
        let first = messages[0].text();
        assert!(!first.contains("bug #42"), "{first}");
        assert!(
            first.contains("next: bug #43") || messages.iter().skip(1).any(|m| m.text() == "next: bug #43")
        );
    }

    #[test]
    fn a_long_request_is_carried_cut_and_tool_results_open_no_turn() {
        let long = Message::user("y".repeat(CARRIED_CHARS + 5));
        let Some(ContentBlock::Text(text)) = carry(&long) else {
            panic!()
        };
        assert!(
            text.ends_with("[… 5 more characters, covered by the summary]"),
            "{}",
            &text[text.len() - 80..]
        );
        assert_eq!(turn_opener(&tool_loop(3)), None);
        assert_eq!(
            turn_opener(&[Message::user("task"), Message::user("mail")]),
            Some(1)
        );
    }

    /// Arms `compact` and then edits the context, like the swarm's cache pruning, so the SDK
    /// re-estimates it from the messages alone.
    struct ArmThenEdit(Arc<CompactAt>);

    #[async_trait]
    impl ContextStrategy for ArmThenEdit {
        fn name(&self) -> &str {
            "arm-then-edit"
        }

        async fn apply(&self, ctx: &mut ContextState<'_>) -> Result<bool> {
            self.0.arm(ctx);
            ctx.messages.last_mut().unwrap().content =
                vec![ContentBlock::ToolResult(ToolResultBlock::success(
                    format!("t{}", 44),
                    vec![ToolResultContent::Text("trimmed".into())],
                ))];
            Ok(true)
        }
    }

    #[tokio::test]
    async fn after_an_edit_it_still_counts_what_the_estimate_misses() {
        let (agent, _) = agent(&["SUMMARY one"]);
        let (compact, events) = compact(Some(10_000), None);
        let manager = pipeline(vec![Arc::new(ArmThenEdit(Arc::clone(&compact))), compact]);
        let mut messages = tool_loop(45);
        // The provider counts twice the characters' estimate (system prompt, tools, a tokenizer
        // that weighs code more), as a long-running swarm agent's calls do.
        let real = |messages: &[Message]| 2 * heuristic(messages);
        let projected = real(&messages);

        pass(&manager, &agent, &mut messages, projected, false).await;

        let reported = events.lock().clone();
        let [Compaction::Done { before, after }] = reported[..] else {
            panic!("{reported:?}");
        };
        assert!(before > projected * 9 / 10, "before={before}, real={projected}");
        assert!(
            real(&messages) <= 6_000,
            "half the point, in real tokens: {}",
            real(&messages)
        );
        assert!(
            after.abs_diff(real(&messages)) < 1_000,
            "after={after}, real={}",
            real(&messages)
        );
    }

    /// Arms `compact`, then trims the older half of the tool results, as cache pruning does.
    struct ArmThenPrune(Arc<CompactAt>);

    #[async_trait]
    impl ContextStrategy for ArmThenPrune {
        fn name(&self) -> &str {
            "arm-then-prune"
        }

        async fn apply(&self, ctx: &mut ContextState<'_>) -> Result<bool> {
            self.0.arm(ctx);
            let half = ctx.messages.len() / 2;
            for message in &mut ctx.messages[1..half] {
                for block in &mut message.content {
                    if let ContentBlock::ToolResult(result) = block {
                        result.content = vec![ToolResultContent::Text("pruned".into())];
                    }
                }
            }
            Ok(true)
        }
    }

    #[tokio::test]
    async fn a_report_gives_the_size_that_set_it_off_not_what_pruning_left() {
        let (agent, _) = agent(&["SUMMARY one"]);
        let (compact, events) = compact(Some(10_000), None);
        let manager = pipeline(vec![Arc::new(ArmThenPrune(Arc::clone(&compact))), compact]);
        let mut messages = tool_loop(45);
        let projected = heuristic(&messages);

        pass(&manager, &agent, &mut messages, projected, false).await;

        let reported = events.lock().clone();
        let [Compaction::Done { before, .. }] = reported[..] else {
            panic!("{reported:?}");
        };
        assert_eq!(before, projected);
    }

    #[tokio::test]
    async fn a_summary_on_the_agents_own_model_forks_its_request() {
        let model =
            MockMessageModel::shared(vec![MockResponse::message(Message::assistant("SUMMARY forked"))]);
        let shell = strands_agents::tools::FunctionTool::builder("shell")
            .description("run")
            .handler(|_, _| async { Ok("ok") });
        let agent = Agent::builder()
            .model(model.clone())
            .system_prompt("SYSTEM")
            .tools([Arc::new(shell) as strands_agents::tools::ToolRef])
            .build()
            .unwrap();
        let (manager, _) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let original = messages.clone();
        let tokens = heuristic(&messages);
        pass(&manager, &agent, &mut messages, tokens, false).await;

        let calls = model.calls();
        assert_eq!(calls.len(), 1);
        let (input, options) = &calls[0];
        assert_eq!(options.system_prompt, Some(SystemPrompt::Text("SYSTEM".into())));
        assert_eq!(
            options
                .tool_specs
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            ["shell"]
        );
        assert!(options.tool_choice.is_none() && !options.no_cache);
        assert_eq!(
            options.dynamic_trailing_blocks,
            Some(1),
            "the cache point ends the history"
        );
        let (last, history) = input.split_last().unwrap();
        assert_eq!(history, &original[..original.len() - 1]);
        let (instruction, own) = last.content.split_last().unwrap();
        assert_eq!(own, &original.last().unwrap().content[..]);
        let ContentBlock::Text(instruction) = instruction else {
            panic!("{instruction:?}");
        };
        let cut = original.len() - messages.len() + 1;
        assert!(
            instruction.contains(&format!("Summarize messages 2 to {cut} of its 91 messages"))
                && instruction.contains("every commitment still open")
                && instruction.contains("call no tools"),
            "{instruction}"
        );
        assert!(messages[0].text().contains("SUMMARY forked"));
        assert_well_formed(&messages);
    }

    #[test]
    fn only_a_side_model_with_the_agents_id_forks() {
        assert!(Fork::of(&forking(&[]).0).is_some());
        assert!(Fork::of(&agent(&[]).0).is_none());
    }

    #[tokio::test]
    async fn an_overflow_or_a_history_over_the_window_is_summarized_in_slices() {
        for (tokens, overflow) in [(None, true), (Some(250_000), false)] {
            let (agent, model) = forking(&["SUMMARY sliced"; 8]);
            let (manager, _) = manager(Some(10_000), None);
            let mut messages = tool_loop(45);
            let tokens = tokens.unwrap_or(heuristic(&messages));
            assert!(pass(&manager, &agent, &mut messages, tokens, overflow).await);
            for (input, options) in model.calls() {
                assert_eq!(input.len(), 1, "one flattened message");
                assert_eq!(options.system_prompt, Some(SystemPrompt::Text(summary_prompt())));
            }
        }
    }

    #[tokio::test]
    async fn a_fork_that_calls_a_tool_or_says_nothing_falls_back_to_slices() {
        let call = ToolUseBlock::new("shell", "x", serde_json::json!({}));
        let tool = MockResponse::message(Message::new(Role::Assistant, vec![ContentBlock::ToolUse(call)]));
        let empty = MockResponse::message(Message::assistant(" "));
        for reply in [tool, empty] {
            let sliced = MockResponse::message(Message::assistant("SUMMARY sliced"));
            let model = MockMessageModel::shared(vec![reply, sliced]);
            let agent = Agent::builder().model(model.clone()).build().unwrap();
            let (manager, _) = manager(Some(10_000), None);
            let mut messages = tool_loop(45);
            let tokens = heuristic(&messages);
            assert!(pass(&manager, &agent, &mut messages, tokens, false).await);
            assert_eq!(model.call_count(), 2);
            assert_eq!(model.calls()[1].0.len(), 1, "the sliced path");
            assert!(messages[0].text().contains("SUMMARY sliced"));
        }
    }

    #[tokio::test]
    async fn the_summarizer_is_asked_to_keep_open_commitments_and_still_counts_as_one() {
        let (agent, model) = agent(&["SUMMARY one"]);
        let (manager, _) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let before = heuristic(&messages);
        pass(&manager, &agent, &mut messages, before, false).await;
        let calls = model.calls();
        let Some(SystemPrompt::Text(prompt)) = &calls[0].1.system_prompt else {
            panic!("no system prompt");
        };
        assert!(prompt.contains("every commitment still open"), "{prompt}");
        assert_eq!(
            crate::cost::SidePurpose::of(Some(prompt)),
            crate::cost::SidePurpose::Summarizer
        );
    }

    #[tokio::test]
    async fn stays_out_of_the_way_below_the_point() {
        let (agent, model) = agent(&["unused"]);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(10);
        let changed = pass(&manager, &agent, &mut messages, 9_999, false).await;
        assert!(!changed);
        assert_eq!(model.call_count(), 0);
        assert!(events.lock().is_empty());
    }

    #[tokio::test]
    async fn a_second_pass_runs_when_the_first_summary_leaves_it_above_the_point() {
        let long = format!("LONG {}", "s".repeat(48_000));
        let (agent, model) = agent(&[&long, "SHORT"]);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let before = heuristic(&messages);

        pass(&manager, &agent, &mut messages, before, false).await;

        assert_eq!(model.call_count(), 2);
        // The first summary went into the second; one summary is left.
        assert!(model.calls()[1].0[0].text().contains("LONG"));
        let first = messages[0].text();
        assert!(
            first.contains("SHORT") && !first.contains("LONG"),
            "{}",
            &first[..200.min(first.len())]
        );
        assert!(heuristic(&messages) <= 5_000);
        assert_eq!(events.lock().len(), 1, "one event per compaction");
        assert_well_formed(&messages);
    }

    #[tokio::test]
    async fn a_failed_summary_leaves_the_context_alone_and_is_reported() {
        // A reply with no text is asked for once more; a second one fails the compaction.
        let (agent, model) = agent(&["", ""]);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let original = messages.clone();
        let before = heuristic(&messages);
        let changed = pass(&manager, &agent, &mut messages, before, false).await;
        assert!(!changed);
        assert_eq!(messages, original);
        assert_eq!(
            events.lock()[..],
            [Compaction::Failed {
                tokens: before,
                error: "the summarizer returned no text".into()
            }]
        );
        assert_eq!(model.call_count(), 2);
    }

    #[tokio::test]
    async fn one_reply_with_no_text_is_asked_for_again() {
        let (agent, model) = agent(&["  ", "SUMMARY on the second ask"]);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let tokens = heuristic(&messages);
        assert!(pass(&manager, &agent, &mut messages, tokens, false).await);
        assert_eq!(model.call_count(), 2);
        assert!(messages[0].text().contains("SUMMARY on the second ask"));
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    #[tokio::test]
    async fn nothing_to_summarize_is_not_a_failure() {
        let (agent, model) = agent(&["unused"]);
        let (manager, events) = manager(Some(100), None);
        let mut messages = tool_loop(1);
        let changed = pass(&manager, &agent, &mut messages, 5_000, false).await;
        assert!(!changed);
        assert_eq!(model.call_count(), 0);
        assert!(events.lock().is_empty());
    }

    #[tokio::test]
    async fn after_a_failed_summary_it_backs_off_until_the_input_grows_or_calls_pass() {
        let (agent, model) = agent(&["", "", "", "", "", "", "SUMMARY at last", "SUMMARY again"]);
        let control = ContextControl::new(Some(10_000));
        let (manager, events) = manager(Some(10_000), Some(Arc::clone(&control)));
        let mut messages = tool_loop(45);
        let tokens = heuristic(&messages);

        // The first attempt fails (two replies with no text); the next calls at about the same
        // size do not retry.
        assert!(!pass(&manager, &agent, &mut messages, tokens, false).await);
        assert_eq!(model.call_count(), 2);
        for _ in 1..RETRY_CALLS {
            pass(&manager, &agent, &mut messages, tokens + 100, false).await;
        }
        assert_eq!(model.call_count(), 2, "backing off");
        // The RETRY_CALLS-th call after the failure retries (and fails again).
        pass(&manager, &agent, &mut messages, tokens, false).await;
        assert_eq!(model.call_count(), 4);
        // Growth past RETRY_GROWTH retries at once (and fails again).
        let grown = (tokens as f64 * (1.0 + RETRY_GROWTH)) as u64 + 1;
        pass(&manager, &agent, &mut messages, grown, false).await;
        assert_eq!(model.call_count(), 6);
        pass(&manager, &agent, &mut messages, grown, false).await;
        assert_eq!(model.call_count(), 6, "backing off again");
        // A request goes through, here the one that succeeds.
        control.request_summary();
        assert!(pass(&manager, &agent, &mut messages, grown, false).await);
        assert_eq!(model.call_count(), 7);
        // Each failed attempt is reported once, the backed-off calls not at all.
        let reported = events.lock().clone();
        assert_eq!(reported.len(), 4, "{reported:?}");
        assert!(reported[..3]
            .iter()
            .all(|c| matches!(c, Compaction::Failed { .. })));
        assert!(matches!(reported[3], Compaction::Done { .. }));
        assert!(messages[0].text().contains("SUMMARY at last"));
        // Success ends the backoff: the next call at the point compacts again (on a fresh history,
        // the request left nothing to cut).
        let mut messages = tool_loop(45);
        assert!(pass(&manager, &agent, &mut messages, tokens, false).await);
        assert_eq!(model.call_count(), 8);
    }

    #[tokio::test]
    async fn a_cancelled_summary_is_no_failure_and_starts_no_backoff() {
        let (_, model) = agent(&["SUMMARY after the reload"]);
        let cut_short = Arc::new(CancelledOnce {
            inner: Arc::clone(&model),
            cancelled: std::sync::atomic::AtomicBool::new(false),
        });
        let agent = Agent::builder().model(cut_short).build().unwrap();
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let tokens = heuristic(&messages);

        assert!(!pass(&manager, &agent, &mut messages, tokens, false).await);
        assert!(events.lock().is_empty(), "{:?}", events.lock());
        // The next call at the same size retries at once.
        assert!(pass(&manager, &agent, &mut messages, tokens, false).await);
        assert_eq!(model.call_count(), 1);
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    /// A summarizer whose first call a shutdown cuts short (as the swarm's side model does), then
    /// `inner`.
    struct CancelledOnce {
        inner: Arc<MockMessageModel>,
        cancelled: std::sync::atomic::AtomicBool,
    }

    impl Model for CancelledOnce {
        fn model_id(&self) -> Option<String> {
            self.inner.model_id()
        }

        fn stream<'a>(&'a self, messages: &'a [Message], options: &'a StreamOptions) -> ModelEventStream<'a> {
            if self.cancelled.swap(true, std::sync::atomic::Ordering::SeqCst) {
                return self.inner.stream(messages, options);
            }
            Box::pin(futures::stream::iter([Err(Error::Cancelled)]))
        }
    }

    /// `inner` behind a context window, as a provider enforces it: a call whose input (system
    /// prompt included) estimates over `rejects_over` tokens fails with an overflow and uses no
    /// response. It reports `window` as its window, which may be larger than what it accepts, and
    /// like Bedrock rejects an input that with `max_output` does not fit the window.
    struct Windowed {
        inner: Arc<MockMessageModel>,
        window: u64,
        max_output: u64,
        rejects_over: u64,
        /// Each call's input, in estimated tokens, rejected or not.
        inputs: Mutex<Vec<u64>>,
    }

    impl Windowed {
        fn new(responses: &[&str], window: u64) -> Arc<Self> {
            Self::rejecting(responses, window, window)
        }

        fn with_output(responses: &[&str], window: u64, max_output: u64) -> Arc<Self> {
            let mut model = Self::build(responses, window, window);
            Arc::get_mut(&mut model).unwrap().max_output = max_output;
            model
        }

        fn rejecting(responses: &[&str], window: u64, rejects_over: u64) -> Arc<Self> {
            Self::build(responses, window, rejects_over)
        }

        fn build(responses: &[&str], window: u64, rejects_over: u64) -> Arc<Self> {
            let responses = responses
                .iter()
                .map(|text| MockResponse::message(Message::assistant(*text)))
                .collect();
            Arc::new(Self {
                inner: MockMessageModel::shared(responses),
                window,
                max_output: 0,
                rejects_over,
                inputs: Mutex::default(),
            })
        }

        fn inputs(&self) -> Vec<u64> {
            self.inputs.lock().clone()
        }
    }

    impl Model for Windowed {
        fn model_id(&self) -> Option<String> {
            self.inner.model_id()
        }

        fn context_window_limit(&self) -> Option<u64> {
            Some(self.window)
        }

        fn max_output_tokens(&self) -> Option<u64> {
            Some(self.max_output)
        }

        fn stream<'a>(&'a self, messages: &'a [Message], options: &'a StreamOptions) -> ModelEventStream<'a> {
            let count = CountTokensOptions {
                system_prompt: options.system_prompt.clone(),
                tool_specs: options.tool_specs.clone(),
            };
            let input = estimate_tokens_heuristic(messages, &count);
            self.inputs.lock().push(input);
            if input > self.rejects_over || input + self.max_output > self.window {
                let error = Error::ContextWindowOverflow(format!(
                    "Input is too long for requested model: {input} + {} > {}",
                    self.max_output,
                    self.rejects_over.min(self.window)
                ));
                return Box::pin(futures::stream::iter([Err(error)]));
            }
            self.inner.stream(messages, options)
        }
    }

    /// An agent on a 1M-window model whose side calls run on `summarizer`.
    fn agent_with_summarizer(summarizer: &Arc<Windowed>) -> Agent {
        Agent::builder()
            .model(Windowed::new(&[], 1_000_000))
            .aux_model(Arc::clone(summarizer))
            .build()
            .unwrap()
    }

    /// The default point of a 1M window (850k) in ~2k-token tool results.
    fn at_850k() -> Vec<Message> {
        let messages = tool_loop_of(425, 2_000);
        let tokens = heuristic(&messages);
        assert!((850_000..860_000).contains(&tokens), "{tokens}");
        messages
    }

    #[tokio::test]
    async fn at_850k_a_200k_summarizer_gets_slices_that_fit_its_window() {
        let summaries: Vec<String> = (1..=8).map(|i| format!("SUMMARY {i}")).collect();
        let summaries: Vec<&str> = summaries.iter().map(String::as_str).collect();
        let summarizer = Windowed::new(&summaries, 200_000);
        let agent = agent_with_summarizer(&summarizer);
        let (manager, events) = manager(None, None);
        let mut messages = at_850k();
        let before = heuristic(&messages);

        assert!(pass(&manager, &agent, &mut messages, before, false).await);

        let inputs = summarizer.inputs();
        assert!(inputs.len() > 1, "{inputs:?}");
        assert!(inputs.iter().all(|&input| input <= 200_000), "{inputs:?}");
        let after = heuristic(&messages);
        assert!((300_000..=425_000).contains(&after), "{after} tokens left");
        // Each slice's summary went into the next; the last one is what is kept.
        let calls = summarizer.inner.calls();
        assert!(calls[1].0[0].text().contains("SUMMARY 1"));
        let last = format!("SUMMARY {}", inputs.len());
        assert!(
            messages[0].text().contains(&last),
            "{}",
            &messages[0].text()[..200]
        );
        assert!(!messages[0].text().contains("SUMMARY 1\n"));
        assert_well_formed(&messages);
        assert!(matches!(events.lock()[..], [Compaction::Done { after: a, .. }] if a <= 425_000));
    }

    #[tokio::test]
    async fn a_summarizer_that_rejects_a_slice_gets_smaller_ones() {
        // It claims a 1M window but takes no more than 150k.
        let summaries: Vec<String> = (1..=8).map(|i| format!("SUMMARY {i}")).collect();
        let summaries: Vec<&str> = summaries.iter().map(String::as_str).collect();
        let summarizer = Windowed::rejecting(&summaries, 1_000_000, 150_000);
        let agent = agent_with_summarizer(&summarizer);
        let (manager, events) = manager(None, None);
        let mut messages = at_850k();
        let before = heuristic(&messages);

        assert!(pass(&manager, &agent, &mut messages, before, false).await);

        let inputs = summarizer.inputs();
        assert!(inputs[0] > 150_000, "the first try was too big: {inputs:?}");
        let accepted = summarizer.inner.call_count();
        assert!(accepted >= 3, "{inputs:?}");
        assert!(heuristic(&messages) <= 425_000);
        assert!(messages[0].text().contains(&format!("SUMMARY {accepted}")));
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    #[tokio::test]
    async fn an_agent_over_its_window_with_a_200k_summarizer_finishes_its_turn() {
        let summaries: Vec<String> = (1..=10).map(|i| format!("SUMMARY {i}")).collect();
        let summaries: Vec<&str> = summaries.iter().map(String::as_str).collect();
        let summarizer = Windowed::new(&summaries, 200_000);
        let model = Windowed::new(&["done"], 1_000_000);
        let (compact, events) = compact(None, None);
        let config = ContextManagerConfig {
            strategies: Some(vec![compact]),
            ..Default::default()
        };
        // Past the 1M window, as after a resume or a burst of big tool results.
        let mut history = tool_loop_of(520, 2_000);
        history.push(Message::assistant("next"));
        let agent = Agent::builder()
            .model(Arc::clone(&model))
            .aux_model(Arc::clone(&summarizer))
            .messages(history)
            .context_manager(ContextManagerOption::Config(config))
            .build()
            .unwrap();

        agent.invoke("go on").await.unwrap();

        // One call, under the window: no overflow, retry or truncation.
        let inputs = model.inputs();
        assert_eq!(inputs.len(), 1, "{inputs:?}");
        assert!(inputs[0] <= 500_000, "{inputs:?}");
        assert!(summarizer.inputs().iter().all(|&input| input <= 200_000));
        let messages = agent.messages();
        assert!(messages[0].text().starts_with("the task"));
        assert!(messages[0].text().contains("SUMMARY"));
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    /// An agent on `model` that summarizes with `summarizer`, over `history` and `compact`.
    fn agent_over(
        model: &Arc<Windowed>,
        summarizer: &Arc<Windowed>,
        history: Vec<Message>,
    ) -> (Agent, Events) {
        let (compact, events) = compact(None, None);
        let config = ContextManagerConfig {
            strategies: Some(vec![compact]),
            ..Default::default()
        };
        let agent = Agent::builder()
            .model(Arc::clone(model))
            .aux_model(Arc::clone(summarizer))
            .messages(history)
            .context_manager(ContextManagerOption::Config(config))
            .build()
            .unwrap();
        (agent, events)
    }

    #[tokio::test]
    async fn near_the_edge_it_compacts_before_the_output_would_not_fit() {
        // 200k window, 64k of output: 150k is under 85% (170k) but over the 136k that fits.
        let summarizer = Windowed::new(&["SUMMARY"], 1_000_000);
        let model = Windowed::with_output(&["done"], 200_000, 64_000);
        let mut history = tool_loop_of(70, 2_000);
        history.push(Message::assistant("next"));
        assert!((140_000..170_000).contains(&heuristic(&history)));
        let (agent, events) = agent_over(&model, &summarizer, history);

        agent.invoke("go on").await.unwrap();

        // One call, accepted: compaction came first and no overflow was needed.
        let inputs = model.inputs();
        assert_eq!(inputs.len(), 1, "{inputs:?}");
        assert!(inputs[0] + 64_000 <= 200_000, "{inputs:?}");
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    #[tokio::test]
    async fn a_too_long_error_compacts_and_retries_once() {
        // The model claims 200k but takes 100k: the point (170k) is not reached, the call fails.
        let summarizer = Windowed::new(&["SUMMARY"], 1_000_000);
        let model = Windowed::rejecting(&["done"], 200_000, 100_000);
        let mut history = tool_loop_of(60, 2_000);
        history.push(Message::assistant("next"));
        assert!((100_000..170_000).contains(&heuristic(&history)));
        let (agent, events) = agent_over(&model, &summarizer, history);

        agent.invoke("go on").await.unwrap();

        let inputs = model.inputs();
        assert_eq!(inputs.len(), 2, "{inputs:?}");
        assert!(inputs[0] > 100_000 && inputs[1] <= 100_000, "{inputs:?}");
        assert_eq!(summarizer.inner.call_count(), 1);
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
    }

    #[test]
    fn a_slice_splits_a_text_too_big_for_it_at_a_character() {
        let text = |s: &str| ContentBlock::Text(s.to_owned());
        let big = "é".repeat(30_000); // 60k bytes
        let mut rest = VecDeque::from([text("small"), text(&big), text("after")]);
        let budget = 5_000;
        let mut joined = String::new();
        let mut slices = 0;
        while !rest.is_empty() {
            let slice = take_slice(&mut rest, budget);
            assert!(!slice.is_empty());
            assert!(
                heuristic_blocks(&slice) <= budget + 10,
                "{}",
                heuristic_blocks(&slice)
            );
            for block in &slice {
                let ContentBlock::Text(part) = block else { panic!() };
                joined.push_str(part);
            }
            slices += 1;
        }
        assert_eq!(joined, format!("small{big}after"), "nothing lost or doubled");
        assert!((3..=5).contains(&slices), "{slices}");
        // A block that is not text goes alone when over the budget.
        let input = serde_json::json!({ "command": "x".repeat(40_000) });
        let call = ContentBlock::ToolUse(ToolUseBlock::new("shell", "id", input));
        let mut rest = VecDeque::from([call, text("after")]);
        assert_eq!(take_slice(&mut rest, 1_000).len(), 1);
        assert_eq!(rest.len(), 1);
    }

    /// `inner` behind `failures` throttled calls.
    struct Throttled {
        inner: Arc<MockMessageModel>,
        failures: Mutex<usize>,
    }

    impl Model for Throttled {
        fn model_id(&self) -> Option<String> {
            self.inner.model_id()
        }

        fn stream<'a>(&'a self, messages: &'a [Message], options: &'a StreamOptions) -> ModelEventStream<'a> {
            let throttle = {
                let mut failures = self.failures.lock();
                let throttle = *failures > 0;
                *failures = failures.saturating_sub(1);
                throttle
            };
            if throttle {
                let error = Error::ModelThrottled {
                    message: "Too many requests".into(),
                    source: None,
                };
                return Box::pin(futures::stream::iter([Err(error)]));
            }
            self.inner.stream(messages, options)
        }
    }

    fn throttled(failures: usize) -> (Agent, Arc<MockMessageModel>) {
        let (_, model) = agent(&["SUMMARY after throttling"]);
        let throttled = Throttled {
            inner: Arc::clone(&model),
            failures: Mutex::new(failures),
        };
        (Agent::builder().model(throttled).build().unwrap(), model)
    }

    #[tokio::test(start_paused = true)]
    async fn a_throttled_summarizer_is_tried_again_before_compaction_backs_off() {
        let (agent, model) = throttled(SUMMARY_ATTEMPTS as usize - 1);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let tokens = heuristic(&messages);
        let started = tokio::time::Instant::now();

        assert!(pass(&manager, &agent, &mut messages, tokens, false).await);

        assert_eq!(model.call_count(), 1);
        assert!(messages[0].text().contains("SUMMARY after throttling"));
        assert!(matches!(events.lock()[..], [Compaction::Done { .. }]));
        assert_eq!(started.elapsed(), SUMMARY_RETRY_DELAY * 3, "5 s, then 10 s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_summarizer_throttled_on_every_try_fails_the_compaction() {
        let (agent, model) = throttled(SUMMARY_ATTEMPTS as usize);
        let (manager, events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let original = messages.clone();
        let tokens = heuristic(&messages);

        assert!(!pass(&manager, &agent, &mut messages, tokens, false).await);

        assert_eq!(model.call_count(), 0);
        assert_eq!(messages, original);
        let reported = events.lock().clone();
        assert!(
            matches!(&reported[..], [Compaction::Failed { error, .. }] if error.contains("Too many requests")),
            "{reported:?}"
        );
    }

    #[tokio::test]
    async fn overflow_retries_during_a_backoff() {
        let (agent, model) = agent(&["", "", "SUMMARY"]);
        let (manager, _events) = manager(Some(10_000), None);
        let mut messages = tool_loop(45);
        let tokens = heuristic(&messages);
        pass(&manager, &agent, &mut messages, tokens, false).await;
        pass(&manager, &agent, &mut messages, tokens, false).await;
        assert_eq!(model.call_count(), 2);
        assert!(pass(&manager, &agent, &mut messages, tokens, true).await);
        assert_eq!(model.call_count(), 3);
    }

    #[tokio::test]
    async fn on_request_it_keeps_only_the_latest_messages() {
        let (agent, _model) = agent(&["SUMMARY on request"]);
        let control = ContextControl::new(Some(10_000));
        let (manager, events) = manager(Some(10_000), Some(Arc::clone(&control)));
        control.request_summary();
        let mut messages = tool_loop(10);
        let tokens = heuristic(&messages);
        let changed = pass(&manager, &agent, &mut messages, tokens, false).await;
        assert!(changed);
        assert!(
            messages.len() <= 1 + SUMMARY_KEEPS + 1,
            "{} messages",
            messages.len()
        );
        assert!(messages.len() > SUMMARY_KEEPS);
        assert_well_formed(&messages);
        assert_eq!(events.lock().len(), 1);
    }

    #[test]
    fn by_default_compacts_at_85_percent_of_the_window() {
        assert_eq!(compaction_point(1_000_000, 0, None), 850_000);
        assert!((compaction_utilization(1_000_000, 0, None) - AUTO_SUMMARIZE_UTILIZATION).abs() < 1e-9);
        assert_eq!(compaction_point(200_000, 0, None), 170_000);
        assert_eq!(compaction_point(0, 0, None), 1);
    }

    #[test]
    fn compacts_at_the_smaller_of_compact_at_and_85_percent() {
        assert_eq!(compaction_point(1_000_000, 0, Some(200_000)), 200_000);
        assert!((compaction_utilization(1_000_000, 0, Some(200_000)) - 0.2).abs() < 1e-9);
        assert_eq!(compaction_point(200_000, 0, Some(200_000)), 170_000);
        assert!(
            (compaction_utilization(200_000, 0, Some(200_000)) - AUTO_SUMMARIZE_UTILIZATION).abs() < 1e-9
        );
        assert_eq!(compaction_point(200_000, 0, Some(1_500_000)), 170_000);
        assert_eq!(compaction_point(1_000_000, 0, Some(50_000)), 50_000);
    }

    #[test]
    fn leaves_room_for_the_output_in_the_window() {
        // 1M with 128k of output: 85% (850k) + 128k fits, so the point stays.
        assert_eq!(compaction_point(1_000_000, 128_000, None), 850_000);
        // 200k with 64k of output takes at most 136k of input.
        assert_eq!(compaction_point(200_000, 64_000, None), 136_000);
        assert!((compaction_utilization(200_000, 64_000, None) - 0.68).abs() < 1e-9);
        // A smaller compact_at still wins; an output the size of the window leaves a quarter.
        assert_eq!(compaction_point(200_000, 64_000, Some(100_000)), 100_000);
        assert_eq!(compaction_point(200_000, 200_000, None), 50_000);
    }
}
