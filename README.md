<h1 align="center">RATCHET</h1>

<p align="center"><b>An organisation of coding agents you can talk to.</b><br>
Point it at a folder and tell the director what you want. It plans the work, project leads write tickets, researchers and engineers do them, and reviewers from a different model family accept, send back or reject every result.<br>
Work fans out across every Claude Code, Codex, Antigravity and OpenCode login you own, and measurable targets are optimised by an evolutionary loop that only ever turns forward.</p>

<p align="center"><img src="docs/assets/screens/swarm.webp" alt="A chat with the director while three workstreams run. The sidebar shows the chat's live swarm: workstreams, tickets, and the agent on each with its account and current command." width="900"></p>

---

## Why

A single coding agent in a single account hits two walls: it runs out of quota, and it checks its own work. Ratchet is built around removing both.

- **An organisation, not a chatbot.** A director plans, leads break work into tickets with acceptance criteria, workers do it, and reviewers check it. Each role can run on a different harness and model; by default Antigravity directs and leads, and Claude Code and Codex do and review the work.
- **Many accounts, one pool.** Register as many Claude Code, Codex and Antigravity logins as you own. Ratchet spreads work across them, tracks which are limited, and fails a task over to another account when one runs dry.
- **Many harnesses, real cross-checking.** Different harnesses run different model families. Every claim a researcher makes is re-checked by an agent from a *different* harness, so a result is only as confirmed as an independent model could reproduce it.
- **A ratchet for measurable work.** For kernels and other things with a score, an AlphaEvolve-style loop mutates, evaluates and archives candidates. A change only becomes champion if it is valid, strictly better, and does not regress on a hidden holdout.

Ratchet is the wide, fast fan-out layer with a UI. It is the sister tool to [Evidra](../evidra), which is the durable, auditable controller for one campaign. Ratchet keeps a light claim ledger; heavyweight evidence gates belong in Evidra.

## Install

Requires **Node 22+** and something for the agents to run on: a harness CLI you are logged in to (`claude`, `codex` or `agy`), or a [model behind an API](#models-through-an-api).

```bash
curl -fsSL https://raw.githubusercontent.com/StarAtNyte/ratchet/main/install.sh | sh
ratchet --mock
```

The installer clones the repo, packs it, and installs `ratchet` as a global npm command (into the default npm prefix, or `~/.local` when that is not writable). Set `RATCHET_REF` to install a branch or tag. Or install straight from GitHub:

```bash
npm install --global https://github.com/StarAtNyte/ratchet.git
```

From a checkout instead:

```bash
git clone https://github.com/StarAtNyte/ratchet.git && cd ratchet && npm install && npm link
```

Update by re-running the same one-liner.

## Quick start

```bash
ratchet --mock                  # simulated agents, burns no quota: try it first
ratchet                         # open Ratchet in the browser (http://127.0.0.1:7777), in the current folder
ratchet cli                     # the same chats in the terminal (also: ratchet tui)
ratchet run "make the parser twice as fast"   # one goal, no prompt; prints the result and exits
```

The terminal and the browser are two views of one Ratchet in the background, so you can start a chat in one and follow it in the other. In the terminal, type a goal to start a chat and type again to talk to its lead. A line that starts with `/` is a command (`/help` lists them: `/chats`, `/status`, `/watch`, `/team`, `/yes`, `/stop`, `/web`, …) and one that starts with `!` runs in the shell. `/quit` leaves; the work goes on.

`ratchet run` takes `-m <mode>`, `--quick` or `--deep`, and `--budget <usd>` before the goal, reads the goal from stdin when none is given, and exits with 0 only when the chat finished. Ctrl+C stops the chat.

Run it from anywhere. With no folder it uses the current directory (`ratchet <folder>`, or `ratchet cli <folder>` in the terminal). Switch workspace at any time from the switcher in the middle of the top bar, with `/cd <folder>` in the chat, or with `dir <path>` in the Terminal. Recent workspaces are remembered in `~/.ratchet/state.json`. A **Mock** chip in the top bar shows when simulated agents are on.

Flags: `--port <n>`, `--mock`, and for `web` also `--no-open` and `--foreground`. The page URL carries a random token and the server binds to localhost only.

On first start Ratchet finds the logins already on the machine; the page opens **Harnesses** to confirm them. Then type what you want into the chat. A greeting or a question gets a direct answer; a request for work starts the team.

## Running in the background

`ratchet` and `ratchet cli` start one server detached from your terminal: closing the terminal or the browser tab does not stop it or its runs. Research runs keep going round after round, and the optimiser keeps mutating, until you stop them in the app (`stop run`, or `stop all`), run `ratchet stop`, or shut the computer down. `ratchet url` prints the link again; `ratchet --foreground` keeps it attached for debugging.

To have it start at every login and restart if it crashes:

```bash
ratchet service install      # systemd user service with a stable URL
ratchet service status | restart | logs | uninstall
loginctl enable-linger $USER # optional: keep running while logged out
```

After a restart Ratchet reloads the workspace's earlier runs. A run that was cut off shows as interrupted with a **resume** button: agents that already finished are restored from disk and only the rest run again.

## Organisation mode (the main page)

The page Ratchet opens is an organisation of agents that you talk to.

```
you ⇄ director ── reads every message: answers conversation itself, plans work, signs off each cycle
        └─ project lead (one per workstream) ── writes tickets with acceptance criteria, reviews the workstream, adds follow-ups
             └─ researcher / engineer ── works a ticket and submits evidence
                  └─ reviewer, from another model family ── accept · send back for rework · reject
```

### Talking to the director

Every message goes to the director first, with a short prompt that asks one thing: is this conversation or work? Greetings, reactions, questions about the workspace ("what is this?", "where do we stand?") and questions about the team are answered directly: no plan, no workstreams, no cycle used. Only a request that needs work done goes on to planning. Messages you send while the team works reach every agent that starts afterwards, and the director replies. Writing to a finished chat starts another cycle with your new direction.

### The team: roles, harnesses, models, effort

<p align="center"><img src="docs/assets/screens/team.webp" alt="The Team popover: each role lists the harnesses that may play it, and for each harness a model and an effort level." width="760"></p>

Each role lists which harnesses may play it and, for each harness, the model it runs and (for Claude Code and Codex) the reasoning effort. Model lists come from the CLIs themselves: `agy models`, `opencode models`, Codex's model cache, and Claude's model names. Effort is passed as `--effort` to Claude Code and as the reasoning effort to Codex, limited to the levels each model supports; Antigravity puts the effort in the model name (`gemini-4-neon-high`).

| Role | Default harnesses | Does |
| --- | --- | --- |
| Director | Antigravity | Reads every message, plans workstreams, signs off |
| Lead | Antigravity | Turns a workstream into tickets, reviews it |
| Researcher | Claude Code, Codex | Reads, analyses, experiments |
| Engineer | Claude Code, Codex | Builds and measures |
| Reviewer | Claude Code, Codex | Checks work, always from a different model family than its author |

Change it in the **Team** button of the chat box, in the **Team** panel (which also pins specific accounts and sets sub-agents and limits), with `/model director antigravity gemini-pro-orchestrator` or `/effort engineer codex high`, or just by asking the director ("make Claude opus the reviewer"). Changes are saved in `~/.ratchet/org.json` and apply to agents started from then on.

### How work is checked

<p align="center"><img src="docs/assets/screens/ticket.webp" alt="A ticket in the side panel: its brief, acceptance criteria checked off by the reviewer, and two attempts, the first sent back by a Codex reviewer and the second accepted by a Claude reviewer." width="900"></p>

- **Tickets and reviews.** Every ticket has acceptance criteria written before work starts. A reviewer from a different harness checks the submission against them, re-running commands and opening sources. *Accept* counts only if every criterion was confirmed met, each with an anchor you can check yourself (file:line, a command and its output, or a URL); otherwise it is downgraded to rework. A ticket sent back gets the feedback point by point. Its last rework attempt goes to a different harness. When it runs out of attempts, or is rejected, it is escalated to its lead, who can re-scope it in a follow-up wave.
- **A worktree per ticket.** In a git workspace each ticket works, and is reviewed, in its own git worktree, taken from the workspace as it is (uncommitted and untracked work included). Only accepted work reaches the workspace: applied as a patch, with a three-way merge when another ticket changed the same file meanwhile. Rejected work is thrown away when the chat ends; accepting it by hand before then still merges it. A real conflict never leaves markers in your files: the worktree is kept and the chat says where. Outside git, tickets declare the files they modify and tickets that touch the same file never run at the same time. Either way, dependencies (`after T2`) wait for acceptance, and if a dependency fails, the tickets that need it are dropped instead of running on bad input.
- **Work survives failures.** An agent that stops partway (a usage limit, a crash, a timeout, or no activity for 15 minutes) hands its last actions, last message and the ticket's changes to the next account, which continues instead of starting over. A model the provider rejects is remembered for that account and replaced by its default. A brief rate limit slows that account down for a while instead of benching it. When a role's own harnesses all run out, its work spills to the others. Failures of the machinery (limits, crashes, timeouts, kills) do not use up a ticket's attempts.
- **Effort where it is needed.** Tickets start at an effort that fits their difficulty and go up one level each time review sends them back; the last attempt on Claude uses Opus unless the role has a model set.
- **Restarts.** A chat cut off by a restart or crash picks up at ticket level: accepted tickets stay, unfinished ones run again with their history, nothing is re-planned. Chats interrupted in the last day resume by themselves when Ratchet starts; otherwise click **Resume**, type `/resume`, or just write to the chat.
- **Limits against cascades.** Workstreams per cycle, tickets per wave, rework attempts, follow-up waves, cycles per goal and parallel tickets are all capped, and **Size** in the chat box picks a preset per chat (*Quick*: one workstream, three tickets, one cycle; *Deep*: six workstreams, eight tickets, two cycles). The run's agent and cost budgets also apply.
- **You stay in the loop.** With **Independence: Approve plans** the director waits for you to approve each plan or reply with changes. In the ticket panel you can accept, rework or reject any ticket yourself. Desktop notifications tell you when a plan needs approval, a chat finishes, or every account is limited (from the page when its tab is in the background, otherwise from the system; `/notify off` turns them off).
- **Cost.** Before a chat starts, the chat box shows about how many agents and how many dollars it will take, learned from the workspace's earlier chats. **Budget** caps a chat's spend: it stops at the cap and says so, and writing to it continues with the same budget again (`/budget <dollars>` changes the cap of the open chat).

### The chat box

<p align="center"><img src="docs/assets/screens/commands.webp" alt="Typing / in the chat box lists commands such as /new, /clear, /rename, /pin and /delete with a short description of each." width="900"></p>

Type **@** anywhere for a list of the workspace's files and folders; picking a folder keeps the list open so you can go deeper. Type **/** at the start for commands; arguments complete as you type (roles, harnesses, the models a harness offers, effort levels, modes, recent workspaces). Arrow keys move, Tab or Enter picks, Esc closes.

| Command | Does |
| --- | --- |
| `/new`, `/clear` | Start a fresh chat in this workspace |
| `/rename <name>`, `/pin`, `/unpin` | Rename or pin the open chat |
| `/delete` | Delete the open chat (type it twice to confirm) |
| `/stop`, `/resume` | Stop the running chat; continue an interrupted one where it stopped |
| `/budget <dollars>` | Spending cap for the open chat, or the next one |
| `/usage`, `/notify on\|off` | Quota of every account; desktop notifications |
| `/mode <mode>`, `/size quick\|standard\|deep` | Mode and size for the next chat |
| `/plan`, `/auto` | Approve plans yourself, or let the team work without asking |
| `/model <role> <harness> <model>` | Model a harness runs for a role |
| `/effort <role> <claude\|codex> <level>` | Reasoning effort for a role |
| `/team`, `/harnesses`, `/board`, `/report`, `/files` | Open that dialog or panel |
| `/cd <folder>` | Switch workspace |
| `/copy`, `/help` | Copy the director's last message; list commands |

### The page

The page has a sidebar, the chat, and a side panel that stays closed until you open something in it. Every divider can be dragged (arrow keys nudge a focused divider, double-click resets it) and sizes are remembered.

- **Top bar:** the workspace switcher, centred over the chat, lists your workspaces, opens another folder, and can drop the others from the list. **Usage** on the right shows every account's quota: Claude Code's 5-hour and weekly windows, Codex's from its session logs, Antigravity's from `agy usage`, OpenCode's token count, each with when it resets. Accounts close to a limit are used last.
- **Sidebar:** the *Chats* of the current workspace, pinned ones first. Each chat opens into its live swarm: workstreams, their tickets, and the agent working on each ticket with its account, elapsed time and current command. Hover a chat for **⋯** (or right-click it) to rename, pin, duplicate, copy its goal, stop or delete it; double-click a name to rename it. Below the chats, the workspace *Files*.
- **Chat:** a new chat opens with the composer in the middle and a few suggestions. While the team works, its hand-offs fold into one block per stretch of work with a checklist row per ticket (who did it, how many commands it ran, how often review sent it back, the verdict) that expands into briefs, submissions, reviews and commands; a live strip shows what each running agent is doing right now. Ticket ids anywhere link to the ticket.
- **Side panel** (Board, Team and Report in the top bar, or click any ticket or file): *Ticket* (brief, criteria checked off by the reviewer, every attempt with its account, evidence and review, the live log, your override), *Board*, *Team*, *Files* (tabs; **Edit** or double-click to change a file, Ctrl/Cmd+S saves; notebooks show as cells with their outputs, and double-clicking a cell edits its source. Saves stay inside the workspace and refuse if the file changed on disk since you opened it) and *Report*. Esc closes it.

From the Terminal: `org [-m mode] [--approve] <goal>` and `team`. Everything is written to `<workspace>/.ratchet/runs/<id>/`: `meta.json` (goal, name, pin), `events.jsonl`, `org.json` (streams and tickets), `tickets/<id>/` for each ticket's notes, and `REPORT.md`. Deleting a chat removes that folder.

The original swarm dashboard, with the research swarm, the optimise loop, kernel campaigns, account sign-in and the shell, is at **Classic view** (`/classic`).

## The classic view

The screen is built to stay calm while dozens of agents run. Details appear only when you ask for them.

| Area | What it shows |
| --- | --- |
| Header | Workspace folder (click to change), and for the selected run: round, elapsed time, tokens and reported cost. Chips show mock mode, the permission level and the connection. |
| Accounts (left) | One compact row per account: provider colour, status (idle, working, limited, signed out), a load bar while it is busy and a countdown when it is limited. Drag a row to **Not using** to keep work off it. **+ Add** opens a two-step wizard: choose the provider, then sign in. |
| Run header and graph (centre) | The task, its status and one line of numbers (agents running, claims confirmed and refuted, quality score), with **Stop**, **Resume** and **Add instruction**. Below it the swarm as a tree of readable cards; scroll to zoom, drag to pan, **Fit** to see everything, click a card to inspect it. |
| Activity and Terminal (bottom) | **Activity** (the default) streams agent updates; tool calls are hidden until you ask. **Terminal** takes every command with suggestions and Tab completion, and **Open shell** gives a real shell in the workspace. |
| Agents, Claims, Report (right) | Agents grouped by phase (Plan, Research, Verify, Rank and report). Clicking one opens the **inspector**: its account card (provider, email, model, slots, jobs, sign-in state, limit reset), the attempts timeline across accounts, its claims with verdicts, activity, result and prompt. |

## Accounts and harnesses

An account is an isolated config folder plus a harness. Ratchet saves the account registry in `~/.ratchet/accounts.json` and isolated provider configuration in `~/.ratchet/accounts/`, so accounts are available across workspaces and restarts. Most accounts are found automatically (see below). To connect one by hand from the classic view:

1. In the **Accounts** panel click **+ Add** and pick a harness.
2. The account's details open. For Claude and Codex, sign-in starts automatically: click **open sign-in page**, approve in the browser, and for Claude paste the code it shows into the box (Codex shows a device code in the log). The account flips to *signed in*.
3. Click any account later to re-run **sign in**, **check login**, or **remove** it.

Antigravity (and other plain-text CLIs) cannot be signed in automatically; the drawer shows the exact command to run once in a terminal. The same actions exist as terminal commands:

```
account add claude | codex | antigravity
account login <id>         # codex device-code login
account probe              # which accounts are logged in
accounts                   # status, load, done/failed, reset times
account rm <id>
```

The first start registers the plain CLIs it finds on PATH and in common install folders, each with its own login: `claude`, `codex`, `agy` and `opencode` (including `~/.opencode/bin`). Extra profiles are not added on their own. To choose exactly which accounts are found, list them in `~/.ratchet/detect.json`; the list replaces the default:

```json
{ "accounts": [
  { "harness": "claude", "configDir": "~/.claude-2", "label": "claude2" },
  { "harness": "codex" }, { "harness": "antigravity" }, { "harness": "opencode" }
] }
```

`{ "all": true }` instead finds every profile on the machine: wrapper scripts such as `claude2` (`exec env CLAUDE_CONFIG_DIR=~/.claude-2 claude "$@"`), each registered as the folder it points at, extra config folders such as `~/.claude-3` or `~/.codex-account-2`, and `gemini`. **Harnesses** in the top bar runs the same detection at any time. It shows which logins are signed in, connects the ones you tick, signs accounts in (open the sign-in page, paste the code), checks them, includes or excludes them and removes them (click Remove twice to confirm). Whenever new logins appear on the machine, the dialog opens by itself. If a wrapper such as `claude2` points at a signed-in folder while an older Ratchet account of the same number points at an empty one, the account is moved to the wrapper's folder.

Each harness has its own model setting: Claude Code gets `--model` and `--effort`, Codex the SDK's model and reasoning effort, Antigravity and OpenCode `--model`. A model set for a role (above) wins over the account's own. A model a harness rejects for your plan (for example Codex reporting a model is not supported with a ChatGPT account) fails that attempt and the task moves to another account, so fix the model in the harness's own config or pick another in the Team editor.

| Harness | How Ratchet drives it | Per-account isolation |
| --- | --- | --- |
| `claude` | Claude Code headless: `claude -p --output-format stream-json` | `CLAUDE_CONFIG_DIR` |
| `codex` | The official [`@openai/codex-sdk`](https://www.npmjs.com/package/@openai/codex-sdk), one thread per task | `CODEX_HOME` |
| `antigravity` | `agy --print` (plain text) | `ANTIGRAVITY_GEMINI_DIR` (unverified) |
| `gemini`, `opencode` | Plain-text CLIs, built in | Best-guess env var (untested) |
| your own | Entries in `~/.ratchet/harnesses.json` | Your `envKey` |

Custom harness:

```json
{ "aider": { "cmd": "aider", "args": ["--message", "{prompt}", "--yes"], "yoloArgs": [], "envKey": "AIDER_HOME" } }
```

**Failover.** If a run fails with a usage or rate limit, the account is marked limited until its parsed reset time (30 minutes if none can be parsed) and the task is retried on another account; the account comes back by itself once the limit resets. Other failures retry on a different harness. In organisation mode, when every account a role may use is limited, signed out or failing (for example all Antigravity accounts while it is the director), that role's work continues on the other harnesses, spread over their free accounts, and the chat says so once. Reviewers still never review their own model family's work. Only when every account on the machine is limited does work wait.

**Terms of service.** Running several paid subscriptions side by side may conflict with a provider's terms on circumventing usage limits. Check each provider's terms; that call is yours.

## Models through an API

Any OpenAI-compatible (`/chat/completions`) or Anthropic-compatible (`/v1/messages`) endpoint can play a role, hosted or on your own machine:

```bash
ratchet models add                      # pick a provider, type the key (hidden), choose a model
ratchet models add openrouter           # also: openai, anthropic, google, deepseek, groq, mistral, xai, ollama, lmstudio, vllm
ratchet models add mine https://llm.example.com/v1 [--api openai|anthropic] [--key-env NAME] [--model id]
ratchet models                          # endpoints and their state
ratchet models openrouter qwen          # search what one offers
ratchet models use openrouter-1 <model> # change its default model
ratchet models key openrouter-1         # replace its key
ratchet team engineer openrouter:<model>,claude   # give it a role ("all" for every role)
```

In the browser: **Harnesses → Add API endpoint**, then pick it under **Team**.

- An API only returns text, so Ratchet runs the agent itself: the model gets a shell, file reading, writing and exact edits, and works until it gives its answer. It needs a model that can call tools.
- Each provider counts as its own model family, so its work is reviewed by another one, and work moves to and from it on limits like any other account. Adding the same provider twice gives it two keys to spread work over.
- Keys are kept in `~/.ratchet/keys.json`, readable only by you, or stay in the environment variable you name with `--key-env` (Ratchet's background process must have it). They are never sent to the page, logged, or put in the environment of the commands an agent runs. A key is only sent to the address you gave: redirects are refused, and plain `http` is accepted only for this machine and private networks.
- API calls are billed by the provider. Ratchet shows tokens for all of them, and cost only where the provider reports it (OpenRouter does), so a budget in dollars cannot stop the others.
- In `auto` mode the file tools stay inside the workspace, but shell commands are not sandboxed.
- Local servers often start with a small context window. Raise it (for Ollama, `OLLAMA_CONTEXT_LENGTH=32768` or more), or the model silently loses the start of its task.

## Add an agent by hand

Open the **Agents** tab and click **+ Add agent**: pick `auto`, `claude`, `codex` or another harness, optionally pin a specific account, name it, and describe the task. It runs on the workspace, joins the current run (or opens its own), shows on the graph, and its result and log are in its details. A pinned account is never swapped for another on failure.

## Modes

Every run has a mode. Start one from **New run** in the header (choose a mode card, describe the task, pick how many rounds) or from the Terminal:

```
run -m research <question>   # default: literature, invention and falsification lines, cross-model verification
run -m math <statement>      # known results, conjectures, proof attempts (formal where possible), counterexample search
run -m kernel <goal>         # profiling and roofline analysis, kernel literature, new kernels, correctness-gated benchmarks
run -m score <goal>          # benchmarks and competitions; with ratchet.json present it starts the optimise loop
run -m build <feature>       # design, implement, test and review a feature
math <statement>             # shortcuts: research, math, score, build
modes                        # what each mode does
```

A mode changes what the planner must include, the standards researchers work to, how verifiers check claims and how the report is written; the six-step round below is the same for all of them. For ForgeKernel task folders use `kernel run <task>` or **Kernel campaigns**.

**Steer every agent with `program.md`.** As in [autoresearch](https://github.com/karpathy/autoresearch), a `program.md` in the workspace is the research program: every agent in every mode reads it. `program init` writes a template with goal, constraints, ideas to try and things to avoid.

## Research swarm

```
run <your task>        # launch research; rounds continue until you stop them (set rounds <n> to cap)
follow <instruction>   # steer the agents that have not started yet, and later rounds
```

Each round runs six steps. The methods come from recent work on multi-agent research and are cited in `src/methods.mjs`.

1. **Plan with effort scaling.** The lead classifies the question as simple (1 to 2 lines of attack), comparison (2 to 4) or complex (up to `workers`), and gives every line an objective, non-goals, a deliverable, a stop condition, a preferred harness and a difficulty. Earlier dead ends, the previous round's report and its meta-review are fed in. (Anthropic, *How we built our multi-agent research system*.)
2. **Research with structured briefs.** Each researcher sees its siblings' titles so lines do not overlap, and gets a tool-call budget from its difficulty. Only high-difficulty lines may open sub-investigations (up to three). Researchers are told not to read each other's notes; a researcher whose tool calls touch another's notes gets a strike.
3. **Verify across model families, with evidence.** Each researcher's claims go to an agent from a different harness. A confirmation must quote its evidence (a source passage or a command and its decisive output) or it is downgraded to unclear. Cited local files that do not exist, or evidence a verifier marks as fabricated, give strikes; two strikes quarantine all of that researcher's claims. (Graduated sanctions from the 2026 study of cheating in research swarms, arXiv 2609.04170.)
4. **Rank in a tournament.** Near-duplicate findings are merged, then a judge compares surviving findings pairwise and Elo ratings order them. (Google AI co-scientist.)
5. **Synthesise with a meta-review.** The report leads with the highest-ranked confirmed findings, flags unverified ones and lists refuted ones as dead ends. A meta-review of recurring weaknesses and the best next lines goes to the next round's planner.
6. **Score the round.** A rubric judge rates accuracy, citations, completeness, sources and efficiency. `scores` lists every round so you can compare rounds and settings over time.

Everything is written under `<workspace>/.ratchet/runs/<id>/`: `events.jsonl`, `findings/`, `claims.json`, `REPORT.md`, `score.json`. Runs survive restarts: an interrupted run shows a **Resume** button, and agents that already finished are restored instead of re-run.

## Optimise loop: the ratchet

For targets with a number attached (kernel latency, a benchmark, a loss), modelled on [AlphaEvolve](https://arxiv.org/abs/2506.13131) and [KernelEvolve](https://arxiv.org/abs/2512.23236).

```
opt init       # write ratchet.json in the workspace
opt start      # evaluate the baseline, then run parallel mutate -> evaluate -> archive lanes
opt apply      # copy the champion's target files into the workspace
```

`ratchet.json`:

```json
{
  "objective": "make softmax faster",
  "targets": ["kernel.py"],
  "eval": ["python check.py", "python bench.py"],
  "holdout": "python holdout.py",
  "direction": "min",
  "parallel": 4,
  "strongEvery": 4,
  "maxIterations": 40,
  "budgetMinutes": 60,
  "timeoutSec": 300
}
```

`eval` is a command or a list of commands run in the workspace. The **last stdout line of the final command** must be `{"score": 1.23, "ok": true}` or a bare number; earlier commands only need to exit 0.

How it works:

- **Program archive.** Valid programs are kept in cells keyed by island and method family. Parents are sampled by rank (70% exploit, 30% explore) weighted by 1/(1 + offspring), so good but under-explored programs get chances (ShinkaEvolve). Prompts include inspirations from other families and the parent's own evaluation output.
- **The ratchet.** A candidate becomes champion only if it is valid and strictly better. If `holdout` is set, it must also not regress on it. Agents never see holdout scores.
- **Fixed evaluator.** Each mutation works in a private copy of the workspace. For scoring, only the declared `targets` are overlaid onto a clean copy, so edits to the evaluator, tests or data are ignored.
- **Evaluation cascade.** Cheap checks come first in `eval`; expensive stages run only if earlier ones pass. Evaluations run one at a time so benchmarks get exclusive hardware.
- **Novelty gate.** A candidate that is a near-copy of a recent program is rejected before it costs an evaluation, and the rejection is logged as a failed idea.
- **Model choice.** Every `strongEvery`-th mutation goes to the strong model; the rest are assigned by a UCB1 bandit over the available harnesses, rewarded when a child beats its parent.
- **Explorers.** Every third candidate, or whenever fewer than three method families exist, is an explorer: it must read papers and code for new algorithms and architectures and implement a fundamentally different method family, not a tweak. Every candidate states its hypothesis, mechanism and source.
- **Experiment log and memory.** Like autoresearch's results log, every attempt goes to `results.tsv` (generation, parent, family, score, keep / discard / crash / not-novel, idea) and the recent log is in every candidate's prompt. Failed ideas are fed back with their reason; parents currently being mutated are avoided.
- **Git ratchet.** In a git workspace every new champion is committed on branch `ratchet/<run>` with its idea and score, so the history is auditable and any step can be checked out.

Trust, following NVIDIA cuOpt's [algorithm-discovery skill](https://github.com/NVIDIA/cuopt/tree/main/skills/cuopt-mip-algorithm-discovery) and recent work on reward hacking in kernel search:

- **Noise-aware promotion.** The baseline runs `baselineRuns` times (default 3); its spread sets the margin a candidate must beat (`minGain` is a floor). Scores are medians of repeated runs.
- **Confirmation runs.** A candidate that looks like a win is re-run `confirmRuns` more times, and only then compared on the holdout. Passing once and failing on a re-run counts as flaky.
- **Hypothesis, prediction, verdict.** Every candidate states what it changes, why, and the score it predicts; the report records whether the result confirmed, refuted or did not test the hypothesis.
- **Audit.** Before a candidate becomes champion, a reviewer from another model family reads its diff for benchmark gaming (special-casing inputs, skipped work, cached results, weakened checks). Gains above `suspectGain` (default 50%) get extra scrutiny. A suspect audit rejects the candidate.
- **Simplicity.** A candidate whose code is at least 15% smaller and no worse is accepted (`simplify`).
- **Plateaus and reflection.** After `plateau` candidates without progress the loop switches to explorers. Every `reflectEvery` candidates (default 8) a reflection agent rewrites `opt/insights.md` (what works, what does not, what is untried), and every prompt includes it.

Output lives in `<workspace>/.ratchet/runs/<id>/opt/`: `archive.json`, `results.tsv` (with the verdict and prediction of every candidate), `insights.md`, `experiments/NNN-id/` (`report.json` and `change.diff` per candidate), `failures.jsonl`, `snap/<candidate>/`, and a `REPORT.md` comparing development and held-out scores, with measured noise, status counts, hypothesis verdicts and suspicious flags.

## Commands

| Command | Does |
| --- | --- |
| `org [-m mode] [--approve] <goal>` | Start an organisation run (director, leads, workers, reviewers) |
| `team` | Which accounts play each organisation role, and the limits |
| `run <task>` | Launch a research swarm |
| `follow <instruction>` | Queue instructions for subsequent agents and rounds |
| `resume <run>` | Re-run an interrupted research run, restoring finished agents |
| `scores` | Quality of each research round in this workspace |
| `opt init \| start [goal] \| apply` | Optimise loop |
| `kernel list \| check \| run` | Kernel optimisation campaigns |
| `dir [path\|n]`, `dir recent`, `dir mk <path>`, `dir forget <path>` | Show, change, list recent, create-and-switch, or drop a workspace from the list |
| `models`, `models add\|use\|rm`, `models <name> [text]` | API endpoints and the models they offer |
| `accounts`, `account add\|login\|probe\|enable\|disable\|rm` | Manage the pool |
| `runs`, `stop [id\|all]`, `report [id]` | Inspect and control runs |
| `mode yolo\|auto` | `yolo` (default) = full permissions; `auto` = workspace-write sandbox |
| `set slots\|workers\|timeout\|rounds\|budget\|cost\|cpus <n>` | Jobs per account, lines of attack, agent time limit in minutes, rounds per run (0 = until stopped), agents per run (default 80), USD per run (0 = no cap), CPU cores Ratchet may use |
| `clear` | Clear the dashboard view |

## Safety and operations

- The server listens on `127.0.0.1` only, checks the `Host` header and requires the per-launch token (compared in constant time) on every API and on the event stream. Pages carry a content security policy, `nosniff`, `no-referrer` and `frame-ancestors 'none'`.
- Agents run with **full permissions by default** (`yolo`): Codex with no sandbox and no approvals (the SDK equivalent of `codex --yolo`), Claude Code and Antigravity with `--dangerously-skip-permissions`. They can run any command and edit any file your user can. Type `mode auto` (or start with `RATCHET_MODE=auto`) for the sandboxed mode.
- CPU: Ratchet runs at the lowest CPU priority, numeric libraries in agent processes default to one thread, and Ratchet plus everything it starts is pinned to a core budget (default a quarter of the machine, at least 2; `RATCHET_CPUS` or `set cpus <n>` to change it live). Agents are told the budget and must not start large process pools. Evaluations run under `nice`.
- Budgets: every run stops opening agents after `set budget` agents (default 80) and stops entirely when reported cost reaches `set cost` dollars. Each agent is stopped after `set timeout` minutes (default 30).
- `GET /api/health` returns `{ok, version, uptimeSec}` without a token for service managers. `GET /api/metrics?t=<token>` returns runs, agents, token and cost totals and per-account state.
- `~/.ratchet/ratchet.log` is a JSON-lines operations log (run starts and ends, plans, scores, failovers, strikes, agent failures), rotated at 5 MB.

## Status

Version 1.0. Verified: every unit and integration test in CI; organisation runs end to end with mock agents (planning, tickets, reviews, rework, approvals, conversation answered without planning, team changes from chat, chat rename, pin and delete); the full research round (plan, research, verify, rank, synthesise, judge) and the optimise loop with mock agents; real Claude Code headless and Antigravity calls; a real multi-account research round; sign-in flows for Claude Code and Codex. API endpoints are tested against a stand-in server in both API styles, not yet against each provider listed. Not yet verified end to end: a real kernel optimisation on a GPU, `gemini` and `opencode` harnesses, and isolation of a second Antigravity account. Provider limit messages and reset times are parsed on a best-effort basis.

## Development

```bash
npm test          # node --test tests/*.test.mjs
npm run demo      # ratchet --mock
```

Plain ES modules with no build step. Layout: `src/harness.mjs` (CLI/SDK adapters), `src/accounts.mjs` (pool), `src/swarm.mjs` (research orchestration and failover), `src/org.mjs` (organisation mode: roles, tickets, reviews, the director's triage), `src/detect.mjs` (finds harness logins), `src/models.mjs` (models each harness offers), `src/archive.mjs` + `src/optimizer.mjs` (optimise loop), `src/endpoints.mjs` (models through an API: keys, the agent loop, its tools), `src/cli.mjs` + `src/client.mjs` (the terminal interface), `src/server.mjs` + `src/commands.mjs` (web terminal backend), `ui/` (frontend: `org.*` is the main page, `index.html` + `app.js` the classic view).

## Roadmap

- **Harness evolution.** Version the lead, worker and verifier prompts, compare each change against the previous version on a held-out question set with the rubric judge, and keep only changes that win (recursive harness self-improvement, arXiv 2607.15524; admission on fresh validation data, arXiv 2610.18813).
- **Embedding novelty.** Replace the word-shingle similarity in the novelty gate and duplicate merging with embeddings when a local embedding model is available.
- **Quota readouts.** Show provider quota where the CLIs expose it.
- **Fonts.** Bundle the interface fonts so the intended typography renders everywhere.

## Prior art

[karpathy/autoresearch](https://github.com/karpathy/autoresearch) for the keep-or-discard experiment loop, [Anthropic's multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) for effort scaling and delegation briefs, Google's AI co-scientist for tournament ranking and meta-review, [ShinkaEvolve](https://arxiv.org/abs/2509.19349) for novelty rejection and offspring-weighted sampling, arXiv 2609.04170 for quarantine and graduated sanctions, [AlphaEvolve](https://arxiv.org/abs/2506.13131) for the program database and model ensemble, and [KernelEvolve](https://arxiv.org/abs/2512.23236) for graph search with retrieval-augmented context.

## Kernel optimization campaigns

Ratchet includes its adapted ForgeKernel engine in `src/forgekernel` with its task templates, prompts, skills, and hardware knowledge base. Its code and resources are licensed under Apache 2.0; see `LICENSE-forgekernel` and `NOTICE-forgekernel`.

Use **Kernel** in the Agents panel to select a built-in task or enter your own task directory. You can also use the Terminal:

```
kernel list
kernel check builtin:muse_prefill_boundary
kernel run builtin:muse_prefill_boundary
kernel check --device modal:H200 /path/to/task
kernel run --device local:0 @/path/to/task
```

The existing `forge` commands remain available as aliases. `kernel run` accepts a task directory path, optionally prefixed with `@` (for example, `@/path/to/task` or `@tasks/my-task`). It requires a task directory containing `task.toml`, rather than an arbitrary project folder; tasks define the kernel, evaluator, and optimization budget.

The first check or campaign automatically prepares a Python virtual environment in `~/.ratchet/kernel-venv` and installs the Modal client. Python 3.11+ and the Claude CLI are required. Machine-specific Forge settings and credentials may be placed in `~/.ratchet/forge.env` using the format in `local.env.example`; the process environment takes precedence. Select **Use configured device**, a Modal GPU type, or a local CUDA device for each launch. Task directories specify architecture, shapes, reference, evaluator, and budgets. Match the task architecture to the selected GPU; a dry run checks configuration but does not validate GPU availability.

Each task runs an independent ForgeKernel campaign with an eligible Claude account reserved from Ratchet's account pool. Its selected model overrides the task's teacher and student models; leave the account model empty to use the task configuration. Campaign output appears in the graph and Activity, with artifacts and reports in the Ratchet run's `forge/` directory. ForgeKernel's GPU-job lock coordinates its own jobs. Remote-job cancellation, cross-host benchmark isolation, and end-to-end GPU execution have not yet been verified. `stop all` terminates local campaign processes; check your provider for any remote jobs they started.
