# Building Agentic AI Flows: From Zero to Autonomous Trading, Research, and Self-Improving Systems

> **Author:** Venkat Appineni  
> **GitHub:** [venkatneni01](https://github.com/venkatneni01)  
> **Stack:** Hermes Agent (Nous Research) + Python + Docker + Azure  
> **Status:** Production — 4 autonomous cron jobs, 94 active skills, Telegram delivery

---

## What This Book Covers

I built an AI agent system that runs autonomously on my macOS machine. It trades the German DAX 40 index, researches market and career trends across social media, delivers results to my phone via Telegram, learns from its mistakes, and remembers everything I tell it.

This book explains exactly how — architecture, code, and the lessons I learned from building agentic workflows in production. It's written for technical interviewers who want to understand what I built, and for engineers who want to build their own agent systems.

---

## Table of Contents

1. [The Big Picture: Three Autonomous Pipelines](#1-the-big-picture-three-autonomous-pipelines)
2. [Pipeline 1: DAX Trading Signal Engine](#2-pipeline-1-dax-trading-signal-engine)
3. [Pipeline 2: Social Media Research Engine](#3-pipeline-2-social-media-research-engine)
4. [Pipeline 3: Persistent Memory and Self-Improvement](#4-pipeline-3-persistent-memory-and-self-improvement)
5. [The Telegram Delivery Layer](#5-the-telegram-delivery-layer)
6. [The Skill System: Agents That Learn](#6-the-skill-system-agents-that-learn)
7. [Hard Lessons Learned](#7-hard-lessons-learned)
8. [Architecture Diagram](#8-architecture-diagram)

---

## 1. The Big Picture: Three Autonomous Pipelines

My system runs on [Hermes Agent](https://github.com/NousResearch/hermes-agent), an open-source AI agent framework by Nous Research. Hermes provides the conversation loop, tool execution, memory, cron scheduling, and multi-platform gateway. I built three autonomous pipelines on top of it:

```
┌──────────────────────────────────────────────────────────────────┐
│                       HERMES AGENT RUNTIME                         │
│                                                                    │
│  ┌─────────────────┐  ┌──────────────────┐  ┌──────────────────┐ │
│  │ DAX TRADING     │  │ SOCIAL MEDIA     │  │ MEMORY + SKILL   │ │
│  │ SIGNAL ENGINE   │  │ RESEARCH ENGINE  │  │ SELF-IMPROVEMENT │ │
│  │                 │  │                  │  │                  │ │
│  │ 8-layer model   │  │ 8 platforms      │  │ 94 skills        │ │
│  │ HMM statistical │  │ Reddit, YouTube  │  │ 20 local (built) │ │
│  │ Guardrail safety│  │ HN, X, GitHub    │  │ Auto-patching    │ │
│  │ Cron: 8:45 AM   │  │ On-demand query  │  │ Persistent memory│ │
│  └────────┬────────┘  └────────┬─────────┘  └────────┬─────────┘ │
│           │                    │                      │           │
│           └────────────────────┼──────────────────────┘           │
│                                ▼                                   │
│                    ┌──────────────────────┐                        │
│                    │   TELEGRAM GATEWAY   │                        │
│                    │   chat_id 7516687833 │                        │
│                    │   Voice + Text       │                        │
│                    └──────────────────────┘                        │
└──────────────────────────────────────────────────────────────────┘
```

All three pipelines share a common pattern: **Plan → Act → React**. The agent plans what to do, executes tools to do it, then reacts to failures, stale data, or new information by adjusting its approach.

---

## 2. Pipeline 1: DAX Trading Signal Engine

### Overview

Every market morning at 8:45 AM CET, a cron job fires. The agent wakes up, pulls live DAX futures data, runs an 8-layer weighted prediction model, and delivers a BUY/HOLD/SELL signal to my Telegram.

### The 8-Layer Signal Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                     DAX SIGNAL ENGINE v7                             │
│                                                                     │
│  LAYER              WEIGHT   DATA SOURCE           WHAT IT MEASURES │
│  ─────────────────  ──────   ───────────────────   ─────────────── │
│  HMM Model          38%      tvDatafeed (FDAX)     Market regime    │
│  Technicals         14%      TradingView scanner   RSI, MACD, EMA   │
│  Futures Gap        13%      FDAX 1-min bars       Overnight smart $│
│  Economic Surprise  11%      Google News RSS       GDP/CPI/PMI beat │
│  News Sentiment      8%      Reuters + Google      VADER headlines  │
│  Pivot Points        7%      FDAX daily OHLC       Support/Resist   │
│  Multi-Timeframe     5%      7 timeframe consensus Direction align  │
│  Weekday Bias        4%      10yr backtest         Day-of-week edge │
│                                                                     │
│  GUARDRAIL: Force HOLD if DAX moves >±1.0% intraday                │
│  TRUTH: Venkat's live Saxo price overrides all TradingView data     │
└────────────────────────────────────────────────────────────────────┘
```

### The HMM Engine (Core Statistical Layer — 38% Weight)

The Hidden Markov Model is the heart of the prediction system. It detects which of three market regimes we're in:

- **BULL** — uptrend, buy signals dominate
- **FLAT** — sideways, hold or scalp
- **BEAR** — downtrend, sell or stay out

**Training pipeline:**

```python
from tvDatafeed import TvDatafeed, Interval
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler

# 1. Fetch 2,500 days of FDAX futures data (not DAX cash!)
tv = TvDatafeed()
raw = tv.get_hist(symbol='FDAX1!', exchange='EUREX',
                  interval=Interval.in_daily, n_bars=2500)

# 2. Engineer 4 features: returns, volume change, 5d vol, 20d vol
data['returns']  = data['Close'].pct_change()
data['vol_chg']  = data['Volume'].pct_change()
data['vol_5d']   = data['returns'].rolling(5).std()
data['vol_20d']  = data['returns'].rolling(20).std()

# 3. Clean: replace inf, drop NaN, clip at ±3 std
features = features.replace([np.inf, -np.inf], np.nan).dropna()
for col in features.columns:
    m, s = features[col].mean(), features[col].std()
    features[col] = features[col].clip(m - 3*s, m + 3*s)

# 4. Scale and fit 3-state Gaussian HMM
scaler = StandardScaler()
X = scaler.fit_transform(features.values)

model = hmm.GaussianHMM(
    n_components=3,
    covariance_type="diag",  # NOT "full" — overfits with 4+ features
    n_iter=2000,
    random_state=42,
    tol=1e-4,
)
model.fit(X)

# 5. Order states by mean return: 0=bull, 1=flat, 2=bear
hidden = model.predict(X)
state_returns = {s: features['returns'].iloc[hidden == s].mean()
                 for s in range(3)}
sorted_states = sorted(state_returns, key=state_returns.get, reverse=True)
state_map = {old: new for new, old in enumerate(sorted_states)}

# 6. Save model + scaler + map
joblib.dump(model, "dax_hmm_model.pkl")
joblib.dump(state_map, "dax_hmm_model_map.pkl")
joblib.dump(scaler, "dax_hmm_model_scaler.pkl")
```

**Signal generation:**

```python
posteriors = model.predict_proba(X)
current = posteriors[-1]  # today's regime probabilities
signal = current[0] - current[2]  # Bull% - Bear%

if signal > 0.3:    recommendation = "BUY"
elif signal < -0.3: recommendation = "SELL"
else:               recommendation = "HOLD"
```

### The Guardrail (Safety Override)

No model is perfect. The guardrail prevents the system from making terrible decisions during extreme events:

```python
def check_guardrail(live_price_data):
    """Force HOLD when DAX moves more than 1% intraday."""
    change_pct = live_price_data.get('change_pct', 0)
    if change_pct < -1.0 or change_pct > 1.0:
        return True  # HOLD override — step back
    return False     # Let the 8-layer signal through
```

This fires on ~1-2% of trading days — flash crashes, short squeezes, ECB surprise announcements.

### Why Futures, Not Cash

The single most important configuration decision: **train on FDAX futures (EUREX), not DAX cash (XETRA).**

The same HMM with identical parameters produced **opposite signals** depending on the data source:
- Cash-trained: +0.957 BUY (stuck on 3-month uptrend, blind to sell-offs)
- Futures-trained: -0.998 SELL (correctly detected bear regime from 10 years of patterns)

Cash closes at 17:30 CET. After that, the scanner returns stale closing prints. FDAX futures trade until 22:00 CET and reflect real market action.

### Cron Deployment

```
Schedule: 0 8 * * 1-5 (8:45 AM CET, Mon-Fri)
Delivery: Telegram (chat_id 7516687833)
Model:    deepseek-v4-pro
Skills:   dax-live-system, market-data-pipeline
```

---

## 3. Pipeline 2: Social Media Research Engine

### Overview

The research engine uses the `last30days` tool (v3.3.2) to scan 8 social platforms for any topic. It searches the last 30 days of Reddit, YouTube, Hacker News, GitHub, X/Twitter, TikTok, Instagram, and Polymarket — then synthesizes findings into a readable summary.

### Architecture

```
User query: "cloud engineering jobs Copenhagen"
                │
                ▼
┌──────────────────────────────────────────────────────────┐
│ PLAN: Parse intent, pick sources, disambiguate keywords   │
│   "cloud platform engineer" not just "cloud"             │
│   "DAX 40 German stock index" not "DAX the rapper"       │
├──────────────────────────────────────────────────────────┤
│ ACT: Parallel scrape across platforms                    │
│                                                          │
│   Reddit ──────▶ RSS feed (12 threads)                   │
│   YouTube ─────▶ yt-dlp transcripts (6 videos)           │
│   Hacker News ─▶ Free API (12 stories)                   │
│   GitHub ──────▶ gh CLI (needs auth)                     │
│   X/Twitter ───▶ Browser cookies (Safari/Firefox only)   │
│   TikTok ──────▶ ScrapeCreators API (credits needed)     │
│   Instagram ───▶ ScrapeCreators API (credits needed)     │
│   Polymarket ──▶ Free API (prediction markets)           │
│                                                          │
│   Total: ~29 items across 3-5 active sources             │
├──────────────────────────────────────────────────────────┤
│ REACT: Quality gates and fallbacks                       │
│                                                          │
│   Credit exhaustion? ▶ Fall to RSS-only Reddit           │
│   YouTube search dead? ▶ Transcripts still work via yt-dlp│
│   Chrome cookies? ▶ Useless for X — need Safari/Firefox  │
│   Wrong entity? ▶ "DAX" returns rapper, retry with full  │
│                   "DAX 40 German stock market index"      │
├──────────────────────────────────────────────────────────┤
│ OUTPUT: Synthesized "What I Learned" + Journal            │
│   Saved to ~/HermesWorkspace/journal/YYYY-MM-DD-topic.md │
│   Raw data at ~/Documents/Last30Days/                     │
└──────────────────────────────────────────────────────────┘
```

### Source Availability Matrix

| Source | Prerequisite | Status | Notes |
|--------|-------------|--------|-------|
| Reddit | ScrapeCreators API key | Thin (RSS) | 100 free credits exhausted after 3 runs |
| YouTube transcripts | `brew install yt-dlp` | Working | 5-6 transcripts per run, free |
| YouTube search | ScrapeCreators credits | Dead | Credits depleted |
| Hacker News | None | Working | Always active, 12 stories/run |
| X/Twitter | Safari/Firefox login | Dead | Chrome cookies unsupported |
| GitHub | `gh auth login` | Dead | CLI installed but not authenticated |
| TikTok | ScrapeCreators credits | Dead | Credits depleted |
| Polymarket | None | Working | Free prediction market data |

### Journal Workflow

Every research run saves a persistent journal entry:

```
~/HermesWorkspace/journal/2026-06-16-cloud-engineering-copenhagen.md
```

Template: query, date, data window, source breakdown, key findings with URLs, action items, path to raw data.

---

## 4. Pipeline 3: Persistent Memory and Self-Improvement

### Overview

The memory system ensures the agent never forgets who I am, what I prefer, what tools work (or don't), and what mistakes not to repeat.

### Memory Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   MEMORY SYSTEM                          │
│                                                          │
│  USER PROFILE (1,255 chars)                              │
│  ├─ Name, role, career status                           │
│  ├─ Technical stack: Docker Swarm, Azure, ELK, WebLogic │
│  ├─ Communication style: analogies first, then tech     │
│  ├─ Job target: Cloud/Platform Copenhagen/Malmö         │
│  └─ GitHub/LinkedIn/Telegram identifiers                │
│                                                          │
│  AGENT MEMORY (2,089 chars)                              │
│  ├─ Environment: macOS 15.7.7, zsh, Python 3.13        │
│  ├─ Tool status: DeepSeek key INVALID, gh not authed   │
│  ├─ DAX state: HMM retrained June 16, diag cov, 99% FLAT│
│  ├─ Trading rules: Venkat's live price is authoritative │
│  ├─ Telegram quirks: voice transcription gotchas        │
│  └─ Research: ScrapeCreators credits exhausted June 15  │
│                                                          │
│  SESSION SEARCH (SQLite + FTS5)                          │
│  ├─ Full-text search across all past conversations      │
│  ├─ Bookended context (goal → key moment → resolution)  │
│  └─ Cross-session recall without re-explaining          │
└─────────────────────────────────────────────────────────┘
```

### What Gets Remembered (and What Doesn't)

**Saved to memory (persistent):**
- User corrections: "Don't quote TradingView over my live price"
- Environment facts: "DeepSeek API key invalid as of June 5"
- Tool quirks: "Chrome cookies don't work for X/Twitter"
- Stable conventions: "Venkat expects fixes, not diagnosis"

**Not saved (temporary):**
- Task progress or TODO state
- PR numbers, commit SHAs, bug IDs (stale in 7 days)
- Completed work logs
- Session-specific outcomes

### How It Feels in Practice

First session: "I use Docker Swarm, not Kubernetes."
→ Memory saved.

Session 2 (weeks later): "Build me a deployment pipeline."
→ Agent: "I'll use Docker Swarm since you're not on K8s."
→ No re-explanation needed.

---

## 5. The Telegram Delivery Layer

### Overview

All autonomous pipelines deliver results through Telegram. The Hermes gateway bridges the agent runtime to messaging platforms — same agent, same tools, different interface.

### Active Cron Jobs

```
┌────────────────┬──────────────┬─────────────────────────────────┐
│ SCHEDULE        │ DELIVERY     │ PURPOSE                         │
├────────────────┼──────────────┼─────────────────────────────────┤
│ 0 8 * * 1-5    │ Telegram     │ Morning push — daily plan       │
│ 45 8 * * 1-5   │ Telegram     │ DAX trading signal (market open)│
│ 0 20 * * *     │ Telegram     │ Evening check-in                │
│ 0 21 * * 0     │ Telegram     │ Sunday weekly review            │
└────────────────┴──────────────┴─────────────────────────────────┘
```

### Gateway Features

- **Multi-platform:** Same agent runs on Telegram, can expand to Discord, Slack, WhatsApp
- **Voice transcription:** Telegram voice messages auto-transcribed via faster-whisper (local)
- **Text-to-speech:** Agent responses can be delivered as voice using Edge TTS (free)
- **Thread awareness:** Telegram topics map to Hermes sessions

### Voice Quirks (Learned Over Time)

Voice transcription isn't perfect. The agent learned to handle common mis-transcriptions:
- "I am" → "Ian"
- "run" → "rent"
- "DAX" → "dark"
- "cron" → "corn"
- "Hermes" → "Hermit"

The memory system stores these patterns so the agent interprets garbled voice commands by context.

---

## 6. The Skill System: Agents That Learn

### Overview

Hermes skills are the agent's procedural memory — reusable workflows that encode plan-act-react patterns. Each skill is a markdown file with YAML frontmatter. The agent scans available skills before every response and loads relevant ones.

### Skill Categories

```
94 total skills:
├── 68 builtin (shipped with Hermes)
│   ├── GitHub workflows (auth, PRs, code review, issues)
│   ├── Software development (TDD, debugging, planning)
│   ├── Creative tools (Excalidraw, ASCII art, p5.js)
│   ├── MLOps (llama.cpp, vLLM, HuggingFace, W&B)
│   └── Productivity (Notion, Google Workspace, Obsidian)
├── 6 official hub skills (baoyu, DSPy, Minecraft, Pokemon)
└── 20 local skills (built from experience)
    ├── market-data-pipeline (trading engine)
    ├── dax-live-system (live trading orchestration)
    ├── dax-model-retraining (HMM retraining workflow)
    ├── trending-research (social media analysis)
    ├── career-transition-coaching (job search)
    └── 15 more domain-specific workflows
```

### What Makes a Good Skill

A real agent skill has all three phases:

```
Plan  → "When user asks for X, load this skill."
Act   → Exact commands, API calls, code patterns.
React → Pitfalls, fallbacks, verification steps.
```

**Example: market-data-pipeline skill**

| Phase | Content |
|-------|---------|
| Plan | "User asks for live prices → use tvDatafeed, not scanner" |
| Act | Exact Python: `tv.get_hist(symbol='FDAX1!', exchange='EUREX', ...)` |
| React | "If CCI returns None, guard it." "If cash closed, switch to futures." "Scanner stale? Cross-check against user's live screen." |

### Self-Patching

When the agent discovers something wrong, it patches the skill immediately:

```
Bug found: covariance_type="full" overfits → creates tiny 2-3 day outlier states
Fix: Patch market-data-pipeline skill → covariance_type="diag"
Result: Never repeats this mistake in future sessions
```

This is the self-improvement loop. Skills accumulate battlefield knowledge over time.

---

## 7. Hard Lessons Learned

### 1. Data Source Matters More Than Model Parameters

The exact same HMM (same features, same n_components, same random_state) produced opposite signals depending on whether it was trained on DAX cash (XETRA) or DAX futures (EUREX). Cash data only goes back ~3 months and captures a single trend. Futures data goes back 10+ years and captures multiple regimes.

**Rule:** Always verify the instrument before trusting the signal.

### 2. Free APIs Are Free for a Reason

ScrapeCreators gives 100 free credits. That's ~3 research runs. After that: Reddit goes to thin RSS (12 posts, no comments), YouTube search dies, TikTok/Instagram stop entirely. YouTube transcripts via yt-dlp keep working — that's the free lifeline.

**Rule:** Design for degradation. Know what each source costs and what falls back to what.

### 3. Browser Automation is Fragile

X/Twitter scraping requires browser cookies. Chrome cookies are silently ineffective (the library only reads Safari/Firefox). The agent spent 7 runs debugging this before the skill was patched.

**Rule:** Document platform-specific gotchas in skills. "Chrome cookies don't work" saves hours.

### 4. Stale Data is Worse Than No Data

TradingView's scanner API returns a snapshot, not live ticks. After DAX cash closes at 17:30 CET, the scanner returns the closing print as if it's live. All intraday timeframes show identical prices — dead giveaway.

**Detection pattern:** If 1m, 5m, 15m, 1h all show the same price → data is stale.

**Rule:** Always cross-check against an authoritative source. In this system, that's Venkat's live Saxo screen.

### 5. Memory is a Compression Problem

You can't save everything. The agent has ~2,000 characters of persistent memory. Every byte matters. The rule: save facts that prevent the user from repeating themselves. Don't save task progress, PR numbers, or temporary state.

**Rule:** If a fact will be stale in 7 days, it doesn't belong in memory. Put it in session search.

### 6. Guardrails Beat Confidence

The HMM was 99.9% confident in BULL on June 13 — right before a news-driven sell-off. The guardrail (1% move threshold) caught it and forced HOLD. Without it, the model would have issued a strong BUY into a falling knife.

**Rule:** Every autonomous system needs a circuit breaker that doesn't depend on the model's own judgment.

---

## 8. Architecture Diagram

```
                        ┌─────────────────────────────────┐
                        │         VENKAT'S MACBOOK          │
                        │         macOS 15.7.7              │
                        │                                   │
                        │  ┌─────────────────────────────┐ │
                        │  │      HERMES AGENT CORE       │ │
                        │  │  ┌───────────────────────┐  │ │
                        │  │  │  Conversation Loop     │  │ │
                        │  │  │  Tool Dispatch         │  │ │
                        │  │  │  Context Compression   │  │ │
                        │  │  └───────────────────────┘  │ │
                        │  │                               │ │
                        │  │  ┌───────────────────────┐  │ │
                        │  │  │  MEMORY SYSTEM         │  │ │
                        │  │  │  User Profile (1.2KB)  │  │ │
                        │  │  │  Agent Memory (2.1KB)  │  │ │
                        │  │  │  Session DB (SQLite)   │  │ │
                        │  │  └───────────────────────┘  │ │
                        │  │                               │ │
                        │  │  ┌───────────────────────┐  │ │
                        │  │  │  SKILL SYSTEM          │  │ │
                        │  │  │  94 skills loaded      │  │ │
                        │  │  │  20 local (self-built) │  │ │
                        │  │  │  Auto-patching on bugs │  │ │
                        │  │  └───────────────────────┘  │ │
                        │  └─────────────────────────────┘ │
                        │                                   │
                        │  ┌─────────────────────────────┐ │
                        │  │     AUTONOMOUS PIPELINES     │ │
                        │  │                               │ │
                        │  │  DAX ENGINE    RESEARCH ENG  │ │
                        │  │  ┌──────────┐  ┌──────────┐ │ │
                        │  │  │ 8 layers │  │ 8 sources│ │ │
                        │  │  │ HMM core │  │ Reddit   │ │ │
                        │  │  │ Guardrail│  │ YouTube  │ │ │
                        │  │  │ Cron 8:45│  │ HN/GitHub│ │ │
                        │  │  └──────────┘  └──────────┘ │ │
                        │  └─────────────────────────────┘ │
                        │                                   │
                        │  ┌─────────────────────────────┐ │
                        │  │     CRON SCHEDULER           │ │
                        │  │  8 AM  │ 8:45 AM │ 8 PM     │ │
                        │  │  Sun 9 PM review            │ │
                        │  └─────────────────────────────┘ │
                        └──────────────┬────────────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────┐
                        │     TELEGRAM GATEWAY      │
                        │     chat_id 7516687833    │
                        │                           │
                        │  Text messages            │
                        │  Voice (TTS via Edge)     │
                        │  Voice input (STT local)  │
                        └──────────────┬────────────┘
                                       │
                                       ▼
                              ┌───────────────┐
                              │  VENKAT'S      │
                              │  PHONE         │
                              │  Telegram App  │
                              └───────────────┘


DATA FLOW (DAX Signal Example):

  8:45 AM CET
      │
      ▼
  Cron triggers ──▶ Hermes loads dax-live-system skill
      │
      ▼
  Fetch FDAX futures (tvDatafeed)
      │
      ▼
  Run 8-layer signal:
  ├─ HMM: regime probabilities from 10yr patterns
  ├─ Technicals: RSI, MACD, EMAs from scanner
  ├─ Futures gap: overnight positioning
  ├─ Economic surprise: GDP/CPI/PMI headlines
  ├─ News sentiment: VADER on Reuters + Google News
  ├─ Pivot points: S/R from yesterday's OHLC
  ├─ Multi-TF: consensus across 7 timeframes
  └─ Weekday bias: historical day-of-week edge
      │
      ▼
  Guardrail check: DAX >±1%? → Force HOLD
      │
      ▼
  Weighted score → BUY / HOLD / SELL
      │
      ▼
  Deliver to Telegram with confidence + reasoning
```

---

## Technologies Used

| Component | Technology | Why |
|-----------|-----------|-----|
| Agent Framework | Hermes Agent (Nous Research) | Open-source, provider-agnostic, self-improving skills |
| AI Model | DeepSeek v4 Pro | Reasoning capability for multi-step agent workflows |
| Trading Data | tvDatafeed + TradingView API | Free real-time futures data, no Bloomberg needed |
| ML Engine | hmmlearn (GaussianHMM) + scikit-learn | 3-state Hidden Markov Model for regime detection |
| Sentiment | NLTK VADER | Multi-source news headline sentiment scoring |
| Messaging | Hermes Gateway → Telegram | Voice + text delivery to mobile |
| Voice | faster-whisper (STT) + Edge TTS | Free local transcription and speech |
| Research | last30days v3.3.2 | Multi-platform social media scraping |
| Scheduling | Hermes Cron | 4 autonomous jobs, self-healing |
| Memory | SQLite + FTS5 | Persistent cross-session context |
| Version Control | Git + GitHub | All code, skills, and configs under version control |

---

## About the Author

Venkat Appineni — Platform & Production Engineer with 8 years in production operations and 15 total years in IT. Experience with Docker Swarm, Azure landing zones, ELK stack, RabbitMQ, Oracle WebLogic/OAM/Service Bus, and enterprise cloud migrations. Currently building autonomous AI agent systems and targeting Cloud/Platform Engineering roles in Copenhagen/Malmö.

- **GitHub:** [venkatneni01](https://github.com/venkatneni01)
- **LinkedIn:** [venkat-appineni-56493718](https://linkedin.com/in/venkat-appineni-56493718)
- **Email:** venkatneni@gmail.com

---

*Built with Hermes Agent. Skills that learn. Memory that persists. Pipelines that run themselves.*
