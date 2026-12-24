# Changelog

## Unreleased

### Terminal first, and models through an API
- **Changed:** `ratchet` now opens in the terminal; `ratchet web` opens the browser. Both use the same background server and the same chats. `ratchet run "<goal>"` does one goal and exits. A link or script that relied on `ratchet` opening the browser needs `ratchet web`.
- Models through API endpoints: `ratchet models add`, or Harnesses → Add API endpoint. OpenAI- and Anthropic-compatible, hosted or local, each its own model family for roles, failover and independent review. Ratchet runs the agent loop (shell, read, write, edit). Keys stay in a file only you can read.
- `ratchet team <role> <harness[:model]>` and `/team` set who plays a role from the terminal.
- Opening the page with a long history is about 2.5 times faster (1.2 s to 0.45 s with 26,000 events): the past arrives in batches.
- The page: fonts are served by Ratchet itself (the page's own security policy blocked the old ones), menus and lists line up, and it works on narrow windows and phones.

### Organisation mode
- Ratchet shutting down (ratchet stop, a restart, Ctrl+C) leaves running chats interrupted, not stopped, so the next start resumes them; before, a restart within seconds of another marked them stopped and they never came back.
- Writing to a stopped chat that has unfinished tickets resumes them (your message goes to the team) instead of planning a whole new cycle on top; the chat box says which it will do. Unfinished tickets of an earlier cycle are marked superseded when a new cycle starts, so they no longer count as in flight.
- Your messages to a busy team are answered promptly: the director's reply may use one slot over the cap instead of queueing behind the team's work.
- Progress that moves: the chat's bar is split into accepted, in review, working (animated), sent back, rejected and to do; agents' times tick every second; each working agent shows a dot for when it last did something (green: in the last minute; amber: quiet for 5 minutes or more, open it and Hand over if stuck).
- Agent panel: click a working agent (in the chat's live strip or under a ticket in the sidebar) to follow it on the right: account, model and effort, time, commands, tokens and cost, hand-overs, and its whole log with times, filtered by commands, messages or problems, following the end as it grows. **Hand over** stops a stuck agent and gives its work, with what it did so far, to another account. Copy log copies all of it.
- Stopping a chat pauses its unfinished tickets and workstreams (shown with a pause mark, counted as paused) instead of leaving them spinning; **Resume** shows for stopped chats too and carries on from there.
- While a chat runs, the send button is a spinning stop button (it turns back into send as soon as you type).
- One "rejected the model" note per account per chat, instead of one per model tried.
- The workspace switcher moves aside when it would run into the top bar's counters; a narrow chat column keeps only the key counts in its bar.
- Stop halts everything: every process an agent started (shell commands, test runs, builds, servers, even detached ones) carries a tag, and stopping, a timeout or the stall watchdog kills all of them, not just the CLI on top. `/stop all` stops every chat.
- Detection on its own finds only the plain CLIs (claude, codex, agy, opencode). Extra profiles come from `~/.ratchet/detect.json`: a list of accounts that replaces the default, or `{"all": true}` for every profile on the machine.
- Reviews fail closed (from Evidra): a criterion counts as met only with an anchor the reader can check (file:line, a command and its output, or a URL); an acceptance without one goes back for rework.
- Failures are classified: limits, crashes, timeouts and kills say nothing about the ticket and are retried (twice) without using up an attempt.
- Optimiser: a gain far beyond anything seen (more than 25%, or ten times the noise) is replicated with twice the usual confirmation runs before it can become champion.
- One git worktree per ticket (in a git workspace; `worktrees: false` turns it off): each ticket works and is reviewed in its own copy of the workspace, taken from it as it is (uncommitted and untracked work included). Accepted changes are applied to the workspace, with a three-way merge when another ticket changed the same file in the meantime; rejected work is thrown away when the chat ends (accepting it by hand before then still merges it). A real conflict never leaves markers in the workspace: the worktree is kept and the chat says where. Tickets no longer wait on each other's file locks.
- Edit files in the Files panel: Edit (or double-click the code) opens an editor; Ctrl/Cmd+S saves. Saves stay inside the workspace, never touch .git, skip binary and large files, and refuse if the file changed on disk since you opened it (an agent may have edited it).
- Notebooks (.ipynb) show as cells: markdown rendered, code with its outputs (text, errors, images). Double-click a cell to edit its source; saving keeps the outputs.
- Resume at ticket level: an interrupted chat keeps its accepted tickets and puts unfinished ones back in the queue with their history, without re-planning. Chats interrupted in the last day resume by themselves when Ratchet starts (`autoResume`); otherwise use Resume in the chat's bar, /resume, or just write to it.
- Desktop notifications when a plan needs approval, a chat finishes, or every account is limited: from the page when its tab is in the background, and through notify-send (osascript on macOS) when no page is open. /notify on|off.
- Cost estimate and budget: the chat box shows about how many agents and dollars a new chat will take (learned from the workspace's earlier chats), and a Budget cap per chat (/budget). A chat that reaches its budget stops and says so; writing to it continues with the same budget again.
- Work keeps moving through failures: an agent that stops partway (limit, crash, timeout, stall) hands its last actions, last message and the ticket's changes to the next account, which continues instead of starting over; a watchdog stops agents with no activity for 15 minutes (`stallMin`); a runner that throws counts as a failed attempt.
- A model the provider rejects for an account is remembered and the account retries on its default or another listed model; the chat says so once.
- Brief rate limits (429, too many requests) cool an account down for a minute and lower how many agents it runs for 15 minutes, instead of benching it for 30 minutes.
- Effort climbs with need: tickets start at an effort from their difficulty and go up one level per rework; the last attempt on Claude uses Opus when the role has no model set.
- Usage for every harness: Claude Code's 5-hour and 7-day windows from each call, Codex's from its session logs, Antigravity's from `agy usage`, OpenCode's token count; refreshed every 5 minutes and shown in a Usage view in the top bar (/usage) and in Harnesses. Accounts at 90% or more of a window are used last; a blocked window marks the account limited until it resets.
- Harnesses dialog groups accounts by harness with readiness, running count and quota bars per account. Team panel has an org chart with live counts, presets, and role cards that say how many accounts can play each role.
- The workspace switcher is centred over the chat column.
- When a role's harnesses run out of quota (or are signed out or failing), its work continues on the other harnesses instead of waiting, and the chat says so once; reviewers still come from a different model family than the author. Fixed: an account that hit its limit was saved as disabled and never came back after the reset; it now stays in use and returns by itself.
- README rewritten around organisation mode: the director's triage, roles by harness, model and effort, how work is checked, the chat box (@ paths, / commands), chat management, and the optimiser's trust features. Screenshots in docs/assets/screens.
- Composer commands: type / for a list (/new, /clear, /rename, /pin, /unpin, /delete, /stop, /mode, /size, /plan, /auto, /team, /model <role> <harness> <model>, /effort <role> <harness> <level>, /cd, /board, /report, /files, /harnesses, /copy, /help), with completion for their arguments, including the models each harness offers. Type @ anywhere for workspace files and folders; picking a folder keeps the list open so you can go deeper.
- Chats can be renamed (double-click the name or the chat title), pinned to the top, duplicated, have their goal copied, be stopped and deleted, from a ⋯ menu on each row or a right-click. Names and pins are kept in the run's meta.json; deleting removes the run's folder under .ratchet/runs.
- The director reads every message first, with a short prompt: conversation of any kind (greetings, reactions, questions about the workspace or the team) is answered directly, and only work goes on to planning and the team.
- Effort levels per role: Claude (`--effort`) and Codex (reasoning effort, with the levels each model supports) can be set next to the model in the Team editor or from the chat. Antigravity's effort is part of its model name.
- Conversation is answered directly: a greeting or a question about the workspace gets a reply from the director, with no plan, no workstreams and no cycle used. Only requests that need work start the team.
- Roles by harness and model: each role (director, lead, researcher, engineer, reviewer) lists which harnesses may play it and the model each runs, with models read from the CLIs (`agy models`, `opencode models`, Codex's model cache). By default Antigravity directs and leads, and Claude Code and Codex research, build and review. You can also change the team from the chat ("make Claude opus the reviewer").
- Chat box controls: a Team popover (role → harness → model), a Size setting (quick, standard or deep caps on workstreams, tickets, rework and cycles), and an @ file finder that inserts workspace paths into the message. `--model` now also reaches Antigravity and OpenCode.
- New main page: a three-pane workspace where you chat with a director that runs an organisation of agents. On the left are chats, the work tree and files; the centre holds the conversation with foldable org activity; the right has Ticket, Board, Team, Files and Report tabs. The previous dashboard moved to `/classic`.
- Roles: the director plans workstreams and signs off, project leads write tickets with acceptance criteria and review their workstream, researchers and engineers do the work, and reviewers from another model family accept it, send it back for rework or reject it.
- Ticket state machine with capped rework. The last attempt is rotated to another harness, and rejections escalate to the lead for re-scoping. Dependencies, file locks and drop-on-failed-dependency rules apply.
- Team roster (`~/.ratchet/org.json`): which accounts play each role, preferred harness, internal sub-agents, and limits on workstreams, tickets, rework, waves, cycles and parallelism.
- Human in the loop: plan approval (Independence: Approve plans), messages forwarded to the team with a director reply, ticket overrides, and follow-ups that start another cycle, including on interrupted runs.
- Harness detection: CLIs on PATH and in common install folders, wrapper scripts such as `claude2` (resolved to their config folder), extra config folders such as `~/.codex-account-2`, and binaries outside PATH such as OpenCode. Logins are registered on first start, and a Harnesses dialog connects, signs in, checks, toggles and removes accounts.
- Optimiser (`opt`), following NVIDIA cuOpt's algorithm-discovery skill and recent results (AlphaEvolve, ShinkaEvolve, METR and Stanford kernel work, Sakana's reward-hacking post-mortem): the baseline runs several times to measure noise and only gains beyond it count; apparent wins are re-run before they are accepted; each candidate states a hypothesis and prediction and gets a supported, contradicted or unresolved verdict; a reviewer from another model family audits every would-be champion's diff for hard-coding, special-cased inputs and timing tricks, with extra scrutiny for implausibly large jumps; a plateau switches candidates to new approaches; equally good but clearly shorter code wins; a reflection agent keeps `opt/insights.md`; every experiment gets a folder with its report and diff; the final report compares development and held-out scores. New `ratchet.json` keys: `baselineRuns`, `confirmRuns`, `minGain`, `audit`, `plateau`, `simplify`, `reflectEvery`, `suspectGain`.
- Main page: workspace switcher in the top bar; the sidebar lists the current workspace's chats, each opening into its live swarm; monochrome styling with line icons.
- Redesigned main page: workspaces with their chats in the sidebar (`/api/workspaces`, `dir forget`), a live swarm tree, a chat with checklist steps per ticket and a live agent strip, and a side panel that opens on demand. Switching workspace loads that workspace's earlier chats.
- Resizable columns and left-pane sections, remembered per browser. Workspace picker in the main page. Larger file tree with icons. Neutral palette shared with the classic view.
- `org` and `team` terminal commands; read-only workspace file API restricted to the workspace.

## 1.0.0

First production release.

### Modes and innovation
- Run modes with their own playbooks: research, math, kernel optimization, score improvement and build, from the terminal (`run -m <mode>`, shortcuts) and from a New run dialog.
- Every non-trivial plan includes literature, invention and falsification lines; researchers think first, read papers and build prototypes; claims are typed finding, hypothesis or invention.
- Optimiser explorers research and implement new method families; candidates state hypothesis, mechanism and source.
- autoresearch-style `program.md` research program, `results.tsv` experiment log fed to every candidate, and a git branch with every champion.

### Research swarm
- Effort scaling: the lead classifies each question (simple, comparison, complex) and sizes the swarm to it; every line of attack carries a difficulty that sets its tool-call budget and whether it may open sub-investigations.
- Structured delegation briefs with objective, non-goals, sibling lines, deliverable and stop condition, so researchers do not duplicate each other.
- Evidence-gated verification by a different model family: confirmations must quote evidence or they count as unclear.
- Integrity controls: isolation between researchers, strikes for reading peers' notes, citing missing files or fabricated evidence, and quarantine of a researcher's claims after two strikes.
- Tournament ranking: near-duplicate findings are merged and the rest are ordered by Elo from pairwise judging.
- Meta-review: each round's recurring weaknesses and best next lines feed the next round's plan.
- Rubric judge per round (accuracy, citations, completeness, sources, efficiency) and a `scores` command to compare rounds.
- Continuous rounds until stopped, follow-up instructions, resume after restart with finished agents restored.

### Optimise loop
- Novelty gate that rejects near-duplicate programs before evaluation.
- Parent sampling weighted by rank and by 1/(1 + offspring).
- UCB1 bandit over harnesses for mutations, alongside the strong-model cadence.
- Parent evaluation output fed back into mutation prompts.

### Production
- Per-run agent budget and cost budget, per-agent time limit.
- Token and cost accounting per agent, run and account (from Claude Code and Codex usage reports).
- `GET /api/health` and token-protected `GET /api/metrics`.
- Constant-time token comparison, content security policy and hardening headers.
- Rotating JSON-lines operations log at `~/.ratchet/ratchet.log`.
- GitHub Actions CI: syntax checks and the full test suite.

### Interface
- Calm three-column layout from a Superdesign draft: compact accounts, run header with Stop, Resume and Add instruction, readable agent cards in the graph, Activity first.
- Agents grouped by phase, and an inspector with the agent's account card, attempts timeline across accounts, claims, activity, result and prompt.
- Header meters for round, elapsed time, tokens and cost.
