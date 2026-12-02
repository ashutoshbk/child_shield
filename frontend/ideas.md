# School Corridor Safety Monitor — Design Brief

## Three candidate directions

**1. SOC Terminal (Security Operations Center)**
A near-black command-console aesthetic: dense information, monospace telemetry, phosphor-green/amber/red status semantics, thin hairline dividers and scanline texture. Feels like a real 24/7 monitoring wall.
Probability: 0.06

**2. Clinical Slate**
A calm, light institutional dashboard — soft grays, one blue accent, generous whitespace, rounded cards. Safe but generic; risks the "AI slop" look.
Probability: 0.02

**3. Amber Alert Broadcast**
High-contrast broadcast-news styling with a persistent lower-third ticker and bold red breaking-alert bands. Dramatic but potentially gimmicky for a school client.
Probability: 0.015

## CHOSEN: SOC Terminal

### Design Movement
Operational "command console" / control-room UI — the visual language of network operations centers, aviation, and CCTV walls. Function-forward, dense, telemetry-driven.

### Core Principles
1. **Signal over decoration** — every pixel reports a state; color is reserved for meaning (severity), not garnish.
2. **Live-first** — the interface should feel like it is watching *now*: pulsing REC dot, ticking clock, playhead-driven state.
3. **Legible density** — pack information without clutter using strict alignment, hairline rules, and a monospace data grid.
4. **Restrained motion** — alerts slide/pulse to draw the eye; everything else is still. Motion = an event happened.

### Color Philosophy
Near-black slate canvas (not pure black) so severity colors glow against it. A cool desaturated UI baseline (steel/slate) makes the warm alert colors (amber/red) read as urgent by contrast — the emotional intent is *calm vigilance punctuated by clear alarm*.
- Canvas: `oklch(0.16 0.01 250)` deep slate
- Panels: `oklch(0.20 0.012 250)`
- Text: cool off-white `oklch(0.92 0.01 240)`
- Status GREEN (normal/online): `oklch(0.80 0.17 150)`
- Signature CYAN (brand/live/data): `oklch(0.78 0.13 200)`
- MEDIUM (yellow): `oklch(0.85 0.16 95)`
- HIGH (amber): `oklch(0.78 0.17 65)`
- CRITICAL (red): `oklch(0.63 0.24 25)`

### Layout Paradigm
Control-room split, NOT centered. Left/main column = the video feed (the "wall") with a live incident-alert rail overlapping its right edge. Below and beside: a telemetry grid of KPI tiles, occupancy timeline chart, density heatmap, incident log, and the AI session debrief. Persistent top status bar spanning full width (feed ID, clock, system status). Persistent thin footer ticker.

### Signature Elements
1. **The status bar** — full-width monospace header: `● REC`, feed ID `CORR-01`, running clock, and a live occupancy readout that changes with the playhead.
2. **Severity color-coding** — a single consistent scale (green→yellow→amber→red) used on the timeline, alert cards, KPIs, and log.
3. **Scanline / grid texture** — a faint fixed background grid + subtle scanline on the video frame to sell the "monitor" feel.

### Interaction Philosophy
The playhead is the source of truth. As the video plays, alerts fire (slide in from the right + soft pulse), the live occupancy counter updates, the timeline playhead sweeps, and the active incident row highlights. Clicking an incident in the log seeks the video to that moment.

### Animation
- Alert card entrance: slide from x+24 + opacity 0→1, 240ms `cubic-bezier(0.23,1,0.32,1)`, with a one-shot 600ms border pulse for CRITICAL.
- REC dot + LIVE badge: 1.6s opacity breathe.
- Playhead sweep: transform only.
- KPI count-ups on mount, staggered 40ms.
- Respect `prefers-reduced-motion`.

### Typography System
- Display / data: **JetBrains Mono** (headings, timestamps, counts, feed IDs) — the terminal voice.
- Body / prose: **Inter Tight** (narrative debrief, descriptions) for readability.
- Hierarchy: uppercase tracked-out mono labels for section headers; large mono numerals for KPIs.

### Brand Essence
"A calm command console that turns raw corridor footage into a clear, time-stamped safety story." For school operations/safety leads. Different because it narrates *what happened over time*, not just per-frame noise.
Personality: **vigilant, precise, trustworthy**.

### Brand Voice
Terse, operational, factual. No hype, no fear-mongering; always flags "requires human verification."
- Example headline: `INCIDENT LOGGED — PHYSICAL ALTERCATION · CORR-01 · 00:46`
- Example microcopy: `AI-flagged. Pending human review.`
Banned: "Welcome", "Get started today", emojis.

### Wordmark & Logo
`SENTRYCORR` style mark — a shield/aperture glyph formed from a stylized CCTV iris + corridor vanishing-point lines, cyan on transparent. Used in header and favicon.

### Signature Brand Color
Vigilant **cyan** `oklch(0.78 0.13 200)` — ownable, distinct from the red/amber reserved strictly for alarms.
