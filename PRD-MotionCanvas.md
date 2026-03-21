# PRD: Motion Canvas

**An agentic, data-generated generative art experience built on Waymo Open Motion Dataset**

Zero to Agent Hackathon · Vercel × Google DeepMind  
Author: Rae Jin · March 2026

---

## 1. One-Liner

A p5.js generative art canvas where real autonomous-vehicle trajectory data becomes living, interactive visual compositions — directed, narrated, and inhabited by 10 specialized Gemini-powered agents that see the data from every perspective: the vehicle, the passenger, the pedestrian, the city itself.

---

## 2. Problem

Waymo's Open Motion Dataset (WOMD) contains 103,354 driving scenarios across six U.S. cities — 570+ hours of multi-agent trajectories captured at 10Hz. This is one of the richest records of how urban movement actually happens: vehicles, pedestrians, cyclists weaving through intersections, yielding, near-missing, flowing.

But this data is locked behind TFRecords and research-grade tooling. Nobody *sees* it. Nobody *feels* it. The beauty and drama of urban motion — the near-miss, the synchronized lane change, the lone pedestrian crossing against the light — stays invisible inside protocol buffers.

Motion Canvas makes it visible, felt, and conversational.

---

## 3. Concept

The user opens a full-screen p5.js canvas. Real WOMD trajectory data renders as generative visual compositions — strokes, particles, trails, fields. Each "scene" is a real 9-second driving scenario.

A chat interface sits alongside the canvas. Behind it, 10 specialized agents — each with a distinct perspective on the data — respond to the user's input. A lightweight router dispatches each message to the right agent:

- **Curator**: "Find me a chaotic intersection." → searches scene metadata, loads a new scenario
- **Director**: "Make it darker. Only pedestrians." → mutates p5 visual parameters
- **Narrator**: "What's happening here?" → synthesizes WOMD-Reasoning Q&A into omniscient narration
- **Operator**: "Why did the car brake?" → speaks as the Waymo AV's decision system
- **Passenger**: "How does the ride feel?" → translates velocity/acceleration into embodied experience
- **Pedestrian**: "Tell me about that person crossing." → inhabits a pedestrian track, narrates vulnerability
- **Cyclist**: "What's the cyclist dealing with?" → narrates the most precarious agent in the scene
- **Cartographer**: "Describe this intersection." → speaks as the infrastructure itself
- **Composer**: "Layer three scenes together." → handles multi-scene blending and temporal manipulation
- **Critic**: "How does this look?" → sees the canvas via frame capture, gives aesthetic feedback

Five agents *shape the art*. Five agents *inhabit the data*. Together they turn trajectory coordinates into lived experience from every possible vantage point.

---

## 4. Hackathon Problem Statement Fit

**Primary: Statement Three — AI Applications**  
A polished, AI-native creative tool. Data-generated art that people would actually want to explore, share, screenshot, and embed. Focus on craft and UX.

**Secondary: Statement Two — Multi-Modal Agents**  
Gemini reasons over structured trajectory data + WOMD-Reasoning language annotations + live canvas frame captures. The Critic agent literally *sees* the p5 output and gives aesthetic feedback. The Operator agent correlates motion data with map features and traffic signals. Genuine multimodal reasoning, not bolted on.

---

## 5. Data Architecture

### 5.1 Source: WOMD (v1.3.1)

Each scenario contains:

| Field | Description | Visual Use |
|---|---|---|
| `tracks[].states[].center_x/y` | Agent position at each timestep (10Hz) | Primary stroke/particle coordinates |
| `tracks[].states[].velocity_x/y` | Agent velocity vector | Stroke weight, particle speed, color intensity |
| `tracks[].states[].heading` | Agent heading angle | Stroke direction, arrowhead orientation |
| `tracks[].states[].width/length` | Agent bounding box dimensions | Particle size, shape variation |
| `tracks[].object_type` | VEHICLE / PEDESTRIAN / CYCLIST | Color palette, stroke style, layer assignment |
| `map_features[]` | Lane polylines, crosswalks, road edges, stop bars | Background substrate layer |
| `dynamic_map_states[]` | Traffic signal states per timestep | Color pulsing, global mood shifts |
| `timestamps_seconds[]` | Timestamps starting at 0 | Animation timeline |

9-second windows: 1s history + 8s future. 90 frames per scenario at 10Hz.

### 5.2 Source: WOMD-Reasoning (JSON)

Each scenario's Q&A data provides:

| Field | Description | Agent Use |
|---|---|---|
| `env_q/env_a` | Map environment questions & answers | Agent narrates the setting |
| `ego_q/ego_a` | Ego agent motion status | Agent explains ego behavior |
| `sur_q/sur_a` | Surrounding agents' motion | Agent describes other agents |
| `int_q/int_a` | Interaction & intention reasoning | Agent explains *why* things happen |

This gives Gemini pre-built semantic understanding of each scene — the agent doesn't hallucinate about what's happening; it references grounded Q&A from the dataset.

### 5.3 Pre-Processing Pipeline

WOMD's native format is TFRecord/protobuf — too heavy for browser. Pre-process offline into a performance-optimized format:

1. **Extract** selected scenarios (start with ~50–100 curated scenes) from WOMD using Python + `waymo_open_dataset` SDK
2. **Convert** to split file format per scene:

```
scenes/
  scene_001/
    meta.json          ← ~2KB: id, city, num_agents, agent_types, drama_score, sdc_track_index, objects_of_interest
    frames.bin         ← Binary Float32Array: [x, y, vx, vy, heading] × agents × 90 frames
    agents.json        ← ~1KB: per-agent metadata [{id, type, length, width, height, valid_range}]
    map.json           ← Static map features: lane centers, crosswalks, road edges, stop signs, speed bumps, driveways
    signals.json       ← dynamic_map_states: traffic signal states per timestep
    reasoning.json     ← WOMD-Reasoning Q&As: env/ego/sur/int question-answer pairs
  scene_002/
    ...
  index.json           ← Master index of all scenes with metadata for Curator search
```

3. **Binary frame format** (`frames.bin`): flat `Float32Array` — p5 reads via pointer arithmetic with zero JSON parse cost:

```
offset = (frame * numAgents * 5) + (agentIndex * 5)
x       = buffer[offset + 0]
y       = buffer[offset + 1]
vx      = buffer[offset + 2]
vy      = buffer[offset + 3]
heading = buffer[offset + 4]
```

4. **Tag** each scene with computed metadata for agent search: `{city, num_agents, has_pedestrians, has_cyclists, max_speed, interaction_type, drama_score, objects_of_interest_count}`

`drama_score` is a computed heuristic: weighted combination of velocity variance, minimum agent-to-agent distance, heading change rate, and number of agent types present. This lets the Curator agent sort by "most interesting" without calling Gemini for every scene.

5. **Host** on Vercel — `meta.json`, `agents.json`, `map.json`, `signals.json`, `reasoning.json` as static assets. `frames.bin` served with appropriate `Content-Type: application/octet-stream` header.

Estimated total data size for 100 scenes: ~15–30 MB (binary frames are ~60% smaller than equivalent JSON).

---

## 6. Technical Architecture

### 6.1 System Overview

```
┌───────────────────────────────────────────────────────────────┐
│  Vercel (Next.js)                                             │
│                                                                │
│  ┌──────────────┐    ┌──────────────────────────────────────┐ │
│  │  Chat UI      │◄──►│  Vercel AI SDK (useChat)             │ │
│  │  + Subtitles   │    │  + streaming                        │ │
│  └──────────────┘    └──────────┬───────────────────────────┘ │
│                                  │                              │
│                                  ▼                              │
│                        ┌─────────────────┐                     │
│                        │  Router Agent   │                     │
│                        │  (intent → agent)│                    │
│                        └────┬──┬──┬──┬──┘                     │
│           ┌─────────────────┘  │  │  └──────────────────┐     │
│           ▼                    ▼  ▼                      ▼     │
│  ┌──────────────┐  ┌────────────────────┐  ┌──────────────┐  │
│  │ Meta Agents  │  │ In-Scene Agents    │  │ Visual Agents │  │
│  │              │  │                    │  │               │  │
│  │ • Curator    │  │ • Operator (SDC)   │  │ • Director    │  │
│  │ • Narrator   │  │ • Passenger        │  │ • Composer    │  │
│  │ • Cartographer│  │ • Pedestrian      │  │ • Critic      │  │
│  │              │  │ • Cyclist          │  │  (multimodal) │  │
│  └──────┬───────┘  └────────┬──────────┘  └──────┬────────┘  │
│         │                    │                     │           │
│         ▼                    ▼                     ▼           │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────────┐│
│  │ Scene Data  │    │ Commentary   │    │ p5.js Canvas      ││
│  │ frames.bin  │    │ Cache        │    │ (full-screen)     ││
│  │ map.json    │    │ (synced to   │    │ reads refs every  ││
│  │ reasoning   │    │  timeline)   │    │ draw() frame      ││
│  └─────────────┘    └──────────────┘    └───────────────────┘│
└───────────────────────────────────────────────────────────────┘
```

### 6.2 Frontend

- **Framework**: Next.js (App Router) on Vercel
- **Canvas**: p5.js in instance mode, embedded as React component via raw ref
- **Data loading**: `frames.bin` loaded as `ArrayBuffer` → `Float32Array` view. Zero-parse, pointer-arithmetic access at 60fps.
- **Chat**: Vercel AI SDK `useChat` hook → streams Gemini responses
- **State bridge**: Agent tool calls → React refs (not state, to avoid re-renders) → p5 reads on each `draw()` loop
- **Subtitle overlay**: In-scene agent commentary displayed as timed subtitles over the canvas, synced to `timestamps_seconds`

### 6.3 Agent Architecture

Model: `gemini-2.5-flash` (via Vercel AI SDK `@ai-sdk/google`) — one model, 10 system prompts.

**Router**: A lightweight Gemini call that classifies user intent and dispatches to the correct agent. The router sees the user message + current state (active scene ID, selected agent track, visual mode) and returns which agent should handle it.

```
Router prompt:
"Classify the user's intent. Return one of:
 curator, narrator, operator, passenger, pedestrian, cyclist,
 cartographer, director, composer, critic.

 Context: current scene is {sceneId}, visual mode is {mode},
 selected track is {trackId or null}."
```

Each agent is a separate API route (`/api/agents/[agentName]`) with its own system prompt and tool set. The router adds ~200ms overhead but keeps each agent focused.

### 6.4 The 10 Agents — Data Access & Tools

#### Meta Agents (shape the art)

**1. Curator**
- Reads: `index.json` (master scene metadata index)
- Tools: `searchScenes({query, filters})`, `loadScene({sceneId})`
- Data fields used: `drama_score`, `num_agents`, `agent_types[]`, `city`, `objects_of_interest_count`
- Behavior: Searches pre-indexed metadata, ranks matches, loads scene. Only agent that switches which scenario is on canvas.

**2. Narrator**
- Reads: All WOMD-Reasoning fields (`env_q/a`, `ego_q/a`, `sur_q/a`, `int_q/a`), `agents.json`, `meta.json`
- Tools: `narrateScene({focus: "overview" | "interactions" | "environment"})`
- Data fields used: All Q&A pairs, `tracks[].object_type`, `sdc_track_index`, `objects_of_interest`
- Behavior: Omniscient scene journalist. Synthesizes the full picture: environment from `env_a`, ego behavior from `ego_a`, surrounding agents from `sur_a`, interaction reasoning from `int_a`. Pre-generated on scene load (see §6.6).

**3. Cartographer**
- Reads: `map.json`, `signals.json`, `env_q/env_a` from WOMD-Reasoning
- Tools: `describeInfrastructure({focus: "lanes" | "crosswalks" | "signals" | "overview"})`
- Data fields used: `map_features[]` (LaneCenter polylines, RoadLine, RoadEdge, Crosswalk polygons, StopSign positions, SpeedBump, Driveway), `dynamic_map_states[]`, `env_a`
- Behavior: Speaks as the place. Counts lane convergences, crosswalk dimensions, stop sign placement asymmetries. "I'm a 4-way intersection. 6 LaneCenters converge, 2 StopSigns on the south approach, none on the east — that asymmetry creates conflict every 40 seconds." Pre-generated on scene load.

#### In-Scene Agents (inhabit the data)

**4. Operator (the Waymo AV system)**
- Reads: `frames.bin` at `sdc_track_index`, `map.json` (Crosswalk, StopSign, LaneCenter), `signals.json`, `ego_q/ego_a`
- Tools: `explainDecision({frameRange: [start, end]})`
- Data fields used: SDC's `center_x/y`, `velocity_x/y`, `heading` per frame; crosswalk/stop sign proximity; traffic signal states
- Behavior: Speaks as the AV's decision system. Correlates its own deceleration events (velocity drop between frames) with nearby crosswalks, signal changes, or approaching agents. "Frame 34: decelerating from 8.2 m/s to 0.3 m/s. Crosswalk 12m ahead, pedestrian track #7 entering at velocity_x 1.4 m/s. Yielding." Uses `ego_a` to confirm against WOMD-Reasoning ground truth. Voice is precise, algorithmic.

**5. Passenger**
- Reads: `frames.bin` at `sdc_track_index` only (velocity magnitude + heading delta — no perception data)
- Tools: `describeRide({frameRange: [start, end]})`
- Data fields used: SDC's `velocity_x/y` (computed magnitude), `heading` (computed delta = turning), derived jerk (rate of acceleration change between frames)
- Behavior: Translates kinematics into embodied experience. Cannot see *why* things happen — only feels them. "Smooth acceleration... now sudden braking. Something happened." Computes comfort score from jerk magnitude. This is the InsideMo DNA. Pre-generated on scene load alongside Operator commentary.

**6. Pedestrian**
- Reads: `frames.bin` for all `TYPE_PEDESTRIAN` tracks, `map.json` (Crosswalk, RoadEdge), `sur_q/sur_a`, `int_q/int_a`
- Tools: `inhabitTrack({trackId})`, `assessSafety({trackId, frame})`
- Data fields used: Pedestrian's `center_x/y` and `velocity_x/y`; distance to nearest vehicle track per frame; crosswalk polygon containment check; `int_a` for interaction reasoning
- Behavior: User selects a pedestrian track (hover on canvas). Agent inhabits it. Computes proximity to nearest vehicle at each timestep. Knows if it's inside a crosswalk polygon. "I'm in the crosswalk — vehicle #3 is 6m away at 5.1 m/s, heading toward me. It should yield..." Fired on hover-select, ~1s latency acceptable.

**7. Cyclist**
- Reads: `frames.bin` for all `TYPE_CYCLIST` tracks, `map.json` (LaneCenter, RoadLine, RoadEdge), `sur_q/sur_a`
- Tools: `inhabitTrack({trackId})`, `assessLanePosition({trackId, frame})`
- Data fields used: Cyclist's position/velocity/heading; distance to LaneCenter polylines and RoadEdge; velocity differential with adjacent vehicle tracks; heading alignment with lanes
- Behavior: The most precarious agent. Computes: distance to lane boundaries (squeezed?), speed gap with nearby vehicles, heading alignment with LaneCenter polylines (in lane or merging?). "Bike lane ends here — RoadEdge polyline shifts, I'm merging into vehicle traffic. Track #12 is 4m behind, closing at 2.3 m/s differential." Surfaces infrastructure failures from map geometry.

#### Visual Agents (control the canvas)

**8. Director**
- Reads: Current canvas frame (via `canvas.toDataURL()` → Gemini vision input), current visual params
- Tools: `setVisualParams({palette?, strokeWeight?, trailLength?, bloom?, speed?, backgroundOpacity?, agentFilter?, visualMode?})`
- Data fields used: None directly — operates on visual state, not scene data
- Behavior: Art director. Translates vibes into p5 parameters. "Make it lonely" → `{agentFilter: ["TYPE_PEDESTRIAN"], speed: 0.15, backgroundOpacity: 0.98, visualMode: "calligraphy"}`. Multimodal: receives canvas frame, can self-critique. "The teal is drowning out the coral — bumping pedestrian stroke weight." Only agent that changes *how things look*.

**9. Composer**
- Reads: Multiple scene `frames.bin` files, `timestamps_seconds[]`, `current_time_index`
- Tools: `composeScenes({sceneIds[], blendMode?, timeOffset?})`, `setTimeRange({start, end, loop?, reverse?})`
- Data fields used: Full frame data across multiple scenes; `current_time_index` (the 1s/8s boundary)
- Behavior: Handles multi-scene layering and temporal manipulation. "Stack three scenes" → composites multiple scenarios. "Loop the near-miss" → identifies frames with minimum agent-agent distance, loops them. "Show only the future" → plays from `current_time_index` forward. The editor/DJ.

**10. Critic**
- Reads: Canvas frame capture (`canvas.toDataURL()` → Gemini vision), current visual params, scene metadata
- Tools: `suggestChange({description})`, `captureFrame({})`
- Data fields used: None directly — primary input is the rendered image
- Behavior: The strongest multimodal agent. Literally *sees the p5 output*. "The composition clusters too tightly — try a scene with more spatial spread." "Flow-field mode isn't reading at this speed." "This is your strongest frame — screenshot it." Can propose compositions and trigger other agents. Fires on user request or periodically (~10s idle).

### 6.5 Agent ↔ WOMD Data Field Mapping

| Agent | tracks (frames.bin) | sdc_track_index | map_features | dynamic_map_states | WOMD-Reasoning | Canvas frame |
|---|---|---|---|---|---|---|
| Curator | metadata only | — | metadata only | — | — | — |
| Narrator | all tracks | ✓ | all | ✓ | all q/a | — |
| Cartographer | — | — | all | ✓ | env q/a | — |
| Operator | SDC track | ✓ | crosswalks, stops | ✓ | ego q/a | — |
| Passenger | SDC track | ✓ | — | — | — | — |
| Pedestrian | PED tracks | — | crosswalks, edges | — | sur/int q/a | — |
| Cyclist | CYC tracks | — | lanes, edges | — | sur/int q/a | — |
| Director | — | — | — | — | — | ✓ |
| Composer | all (multi-scene) | — | — | — | — | — |
| Critic | — | — | — | — | — | ✓ |

### 6.6 Real-Time Performance Architecture

**Core principle: The canvas never waits for an agent.** p5 runs at 60fps reading from `Float32Array` refs. Agents write to refs and caches asynchronously.

**Agent timing model:**

| Agent | When it fires | Latency budget | Strategy |
|---|---|---|---|
| Curator | User message only | 1–2s (acceptable for scene switch) | Request-response |
| Director | User message only | 1–2s (optimistic UI) | Request-response |
| Composer | User message only | 1–2s | Request-response |
| Narrator | Once on scene load | 0 at playback (pre-cached) | Batch pre-generation |
| Operator | Once on scene load | 0 at playback (pre-cached) | Batch pre-generation |
| Passenger | Once on scene load | 0 at playback (pre-cached) | Batch pre-generation |
| Cartographer | Once on scene load | 0 at playback (pre-cached) | Batch pre-generation |
| Pedestrian | On hover-select | ~1s (single focused call) | On-demand |
| Cyclist | On hover-select | ~1s (single focused call) | On-demand |
| Critic | On user request / every ~10s idle | 2–3s (advisory, not blocking) | Background |

**Batch pre-generation flow** (the key performance pattern):

```
User says "show me something chaotic"
  │
  ├─ Router → Curator (1 Gemini call, ~1s)
  │   └─ Returns sceneId
  │
  ├─ INSTANT: Load frames.bin → Float32Array → p5 starts rendering
  │
  ├─ INSTANT: Load map.json → draw substrate
  │
  └─ BACKGROUND: Fire ONE batch Gemini call (~2-3s)
     │  System prompt includes all scene data:
     │  frames summary, map features, signals, WOMD-Reasoning Q&As
     │
     │  "Generate commentary for this scene as JSON:
     │   { narrator: {overview, keyMoments: [{frame, text}]},
     │     operator: [{frameRange, decision, reasoning}],
     │     passenger: [{frameRange, sensation, comfort_score}],
     │     cartographer: {description, complexity_notes} }"
     │
     └─ Cache result → display as subtitles synced to animation timeline
```

One API call generates ALL in-scene agent dialogue. Then it plays back like a documentary script synced to `timestamps_seconds[]`. No per-frame Gemini calls ever.

**Subtitle sync**: Commentary entries are keyed to frame ranges. As p5's animation frame advances, matching commentary appears as overlaid subtitles. User can toggle which agent's voice is active.

**Interactive agents (Pedestrian, Cyclist)**: Fire only when user hover-selects a track on the canvas. Single focused Gemini call with that track's data + surrounding context. ~1s latency is natural since it's triggered by an explicit user action.

**Critic**: Fires in the background. Captures `canvas.toDataURL()`, sends to Gemini with vision, receives aesthetic commentary. Non-blocking — displayed as a subtle suggestion in the chat panel.

### 6.7 p5.js Rendering Engine

Core sketch structure:

```
setup()
  - createCanvas(windowWidth, windowHeight)
  - load frames.bin as Float32Array (via fetch + arrayBuffer)
  - load map.json, agents.json

draw()
  - read current visual params from shared ref (NOT React state)
  - read current commentary from cache ref (for subtitle display)
  - fade background (trail effect via background with low alpha)
  - for each agent in active scene(s):
    - read position from Float32Array at current frame offset
    - skip if agent not in agentFilter
    - apply color by object_type + palette override
    - draw stroke/particle/trail based on velocity + heading
    - apply bloom (via createGraphics blur layer) if enabled
  - draw map substrate (lanes, crosswalks) as faint lines (cached in offscreen buffer)
  - advance animation frame (looping at 9s boundary)
```

**Performance guardrails:**
- Cap rendered agents at 30 (fade out by distance from center or lowest velocity)
- Map substrate drawn to `createGraphics()` offscreen buffer once, composited each frame
- `noStroke()` for agents beyond a distance threshold
- `frameRate(30)` on mobile detection
- Bloom layer (`createGraphics` + filter BLUR) is expensive — only enabled when Director activates it

**Visual modes** (switchable by Director agent or user):

| Mode | Description |
|---|---|
| `trails` | Classic trajectory trails with alpha decay. Each agent leaves a fading path. |
| `particles` | Agents are particle swarms. Position jitter based on velocity magnitude. |
| `flow-field` | Agent velocities seed a Perlin noise flow field. Background particles follow. |
| `calligraphy` | Stroke weight varies with speed. Slow = thick, fast = thin. East Asian brush feel. |
| `constellation` | Agents are nodes. Lines connect agents within proximity threshold. Network graph aesthetic. |

---

## 7. Interaction Design

### 7.1 Layout

```
┌──────────────────────────────────────┬──────────────┐
│                                      │              │
│                                      │   Chat       │
│          p5.js Canvas                │   Panel      │
│          (full bleed)                │   (slide-in) │
│                                      │              │
│                                      │              │
└──────────────────────────────────────┴──────────────┘
```

- Canvas is always full-screen, edge-to-edge
- Chat panel slides in from right (toggleable), semi-transparent dark background so canvas shows through
- Minimal chrome. The art is the UI.

### 7.2 Conversation Flow Examples

**Discovery (→ Curator):**
> User: "Show me something beautiful."  
> *Router → Curator*  
> Curator: *searches scenes by high drama_score, loads one*  
> Curator: "Loaded scene SF-4821. An intersection in San Francisco — 14 agents, mixed types."  
> *Background: batch commentary generation fires for Narrator, Operator, Passenger, Cartographer*  
> *~2s later, subtitles begin syncing to the animation*

**Art Direction (→ Director):**
> User: "Make it darker. Only show the pedestrians. Slow it way down."  
> *Router → Director*  
> Director: *calls setVisualParams with dark palette, agentFilter: ["TYPE_PEDESTRIAN"], speed: 0.2*  
> Director: "Just the walkers now. Floating through the dark."

**Scene Narration (→ Narrator, pre-cached):**
> User: "What's happening in this scene?"  
> *Router → Narrator (reads from commentary cache, no Gemini call needed)*  
> Narrator: "Three vehicles approach from the west. The SDC yields to pedestrian #7 in the crosswalk. Meanwhile cyclist #11 threads between vehicles #4 and #5 on the north approach. A cascading yield ripples through the intersection."

**AV Decision (→ Operator, pre-cached):**
> User: "Why did the car brake?"  
> *Router → Operator (reads from commentary cache at current frame)*  
> Operator: "Frame 34: decelerating from 8.2 m/s to 0.3 m/s. Crosswalk feature 12m ahead, pedestrian track #7 entering at 1.4 m/s. Yielding per right-of-way protocol."

**Passenger Feel (→ Passenger, pre-cached):**
> User: "How does the ride feel here?"  
> *Router → Passenger (reads from commentary cache at current frame)*  
> Passenger: "Smooth cruise until just now — sudden deceleration. Jerk magnitude spiked. Something's happening up ahead but I can't tell what. Comfort score: 4/10 for this segment."

**Track Inhabitation (→ Pedestrian, on-demand):**
> User: *hovers over a pedestrian track on canvas*  
> User: "Tell me about this one."  
> *Router → Pedestrian (single Gemini call with track #7 data, ~1s)*  
> Pedestrian: "I'm in the crosswalk, heading east. Vehicle #3 is 6m away at 5.1 m/s — heading directly toward me. It should yield... and it does. But vehicle #9 behind it is still approaching at 3.2 m/s. I'm watching."

**Infrastructure (→ Cartographer, pre-cached):**
> User: "Tell me about this intersection."  
> *Router → Cartographer (reads from commentary cache)*  
> Cartographer: "I'm a 4-way intersection with 6 LaneCenters converging. 2 StopSigns on the south approach, none on the east — that asymmetry creates conflict. 3 crosswalks, the northeast one is most contested."

**Composition (→ Composer):**
> User: "Layer the three most chaotic scenes on top of each other."  
> *Router → Composer*  
> Composer: *calls Curator to get top 3 by drama_score, then composeScenes*  
> Composer: "Three cities, 40+ agents, one canvas. Timelines aligned at their peak conflict moments."

**Aesthetic Feedback (→ Critic):**
> User: "How does this look?"  
> *Router → Critic (captures canvas frame → Gemini vision, ~2s)*  
> Critic: "Strong composition — the pedestrian trails form a delicate web against the vehicle mass. But the top-right quadrant is dead space. Try loading a second scene there, or switch the vehicles to constellation mode to fill it."

### 7.3 Direct Manipulation (Non-Chat)

- **Scrub**: drag horizontally on canvas to scrub through the 9-second timeline
- **Hover**: hovering near an agent highlights its full trajectory and shows type label
- **Screenshot**: keyboard shortcut saves current canvas as PNG

---

## 8. Visual Identity

### 8.1 Default Palette

| Element | Color | Rationale |
|---|---|---|
| Background | `#0a0a0a` (near-black) | Let the data glow |
| Vehicle trails | `#4ECDC4` (teal) | Calm, mechanical |
| Pedestrian trails | `#FF6B6B` (warm coral) | Organic, human |
| Cyclist trails | `#FFE66D` (gold) | Alert, fast |
| Map substrate | `#1a1a1a` (dark grey) | Present but recessive |
| Bloom/glow | `additive blend` | Ethereal, data-luminous |

### 8.2 Typography

- Chat panel: Inter or system sans-serif, small, low-contrast
- No text on canvas except minimal hover labels
- The data speaks

### 8.3 Art Direction North Star

Think: Ryoji Ikeda's data-driven installations meets Refik Anadol's fluid data sculptures, but grounded in *real movement through real cities*. Every pixel is a truth extracted from sensor data. Nothing is decorative. Everything is earned.

---

## 9. Scope for Hackathon (MVP)

### Must Have (Demo-Ready)
- [ ] Python extraction script: 50 curated WOMD scenes → `frames.bin` + `meta.json` + `map.json` + `agents.json`
- [ ] Binary `Float32Array` loader in browser with zero-parse frame access
- [ ] p5.js canvas rendering trajectories in `trails` mode with map substrate
- [ ] Router agent dispatching to at least 5 agents: Curator, Director, Narrator, Operator, Passenger
- [ ] Batch pre-generation flow: scene load triggers ONE Gemini call → cached commentary for Narrator/Operator/Passenger
- [ ] Subtitle overlay synced to animation timeline
- [ ] Chat panel with streaming responses via Vercel AI SDK
- [ ] At least 3 visual modes switchable via Director
- [ ] Timeline scrub on canvas
- [ ] Deployed on Vercel

### Should Have
- [ ] WOMD-Reasoning integration: `reasoning.json` per scene, feeding Narrator and Operator with grounded Q&A
- [ ] Pedestrian and Cyclist agents: hover-select → on-demand track inhabitation
- [ ] Cartographer agent with map feature analysis
- [ ] Critic agent: canvas frame capture → Gemini vision → aesthetic feedback
- [ ] `composeScenes` multi-layer blending via Composer
- [ ] `calligraphy` and `constellation` visual modes
- [ ] Screenshot export

### Could Have
- [ ] Audio-reactive mode (Tone.js maps velocity data to ambient sound)
- [ ] Gallery mode: curated "exhibition" of 10 best compositions with agent-written wall text
- [ ] Sharable URLs (scene ID + visual params encoded in query string)
- [ ] Agent voice toggle: switch which agent's subtitles are active during playback
- [ ] User can upload a photo of a real intersection → Gemini vision matches it to closest WOMD scene

---

## 10. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Framework | Next.js 15 (App Router) | Vercel-native, SSR for metadata, API routes per agent |
| AI | Gemini 2.5 Flash via Vercel AI SDK (`@ai-sdk/google`) | Required by hackathon. Fast, tool-calling support. Vision input for Critic/Director. |
| Rendering | p5.js (instance mode) | Generative art sweet spot. Fast prototyping. Organic aesthetic. |
| Data format | Binary `Float32Array` (frames) + JSON (metadata, map, reasoning) | Zero-parse frame access at 60fps. JSON for infrequently-read structured data. |
| Styling | Tailwind CSS | Chat panel + subtitle overlay only. Canvas is pure p5. |
| Data prep | Python + `waymo_open_dataset` SDK | WOMD extraction, binary conversion, drama_score computation. Pre-hackathon. |
| Deployment | Vercel | Required by hackathon. Edge functions for agent routes. Static assets on CDN. |

---

## 11. Data Pipeline (Pre-Hackathon Prep)

```
WOMD TFRecords (GCS)
        │
        ▼
Python extraction script
  - waymo_open_dataset SDK
  - select 50-100 high-interest scenarios
  - filter by: has objects_of_interest, diverse cities, mixed agent types
        │
        ▼
Binary + JSON conversion (per scene)
  - frames.bin: Float32Array [x,y,vx,vy,heading] × agents × 90 frames
  - agents.json: [{id, type, length, width, height, valid_start, valid_end}]
  - map.json: [{type, points: [{x,y,z}], ...lane/crosswalk/stop metadata}]
  - signals.json: [{timestep, lane_states: [{lane_id, state}]}]
  - meta.json: {id, city, num_agents, agent_types, drama_score, sdc_track_index, objects_of_interest}
        │
        ▼
WOMD-Reasoning attachment
  - match by scene ID (sid)
  - reasoning.json: {env_q/a, ego_q/a, sur_q/a, int_q/a}
        │
        ▼
Drama score computation
  - velocity variance across all tracks
  - minimum pairwise agent-agent distance at any frame
  - heading change rate (sudden turns)
  - agent type diversity score
  - objects_of_interest count
        │
        ▼
Master index generation
  - index.json: all scene metadata in one file for Curator search
        │
        ▼
/public/scenes/*/  →  Vercel static hosting
```

Estimated total data size for 100 scenes: ~15–30 MB (binary frames + JSON metadata). Compresses well with Vercel CDN gzip.

---

## 12. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| WOMD extraction is fiddly (TFRecord + protobuf) | Start extraction early. Use existing tutorial notebooks as scaffolding. Binary conversion script is a one-time cost. |
| p5.js perf with 100+ agents × 90 frames | Binary Float32Array eliminates JSON parse overhead. Cap rendered agents at 30. Map substrate in offscreen buffer. `noStroke()` for distant agents. `frameRate(30)` on mobile. |
| 10 agents = 10× Gemini latency | Batch pre-generation: ONE call on scene load generates Narrator/Operator/Passenger/Cartographer commentary. Router adds ~200ms. Interactive agents (Pedestrian, Cyclist) fire only on hover. Critic runs in background. Canvas never blocks on any agent. |
| Router misclassifies intent | Keep router prompt tight with clear intent categories. Fallback: if confidence low, default to Narrator. User can explicitly name an agent: "ask the cyclist." |
| Batch commentary generation is too slow (~3s) | Canvas starts rendering INSTANTLY from frames.bin. Commentary appears as subtitles 2–3s later — feels like a documentary narrator starting after the footage. Optimistic UX, not a loading state. |
| WOMD license restricts commercial use | This is non-commercial / research / hackathon. Compliant under Waymo Dataset License. |
| 50 pre-processed scenes feels small | Quality over quantity. Curate for diversity + drama. Composer agent can remix via multi-scene layering. |
| Canvas frame capture for Critic/Director is heavy | Only capture on explicit request or 10s idle timer. `toDataURL('image/jpeg', 0.5)` for smaller payloads. Don't capture every frame. |

---

## 13. Success Metrics (Hackathon Judging)

- **"Real problem" test**: Makes AV trajectory data legible and emotionally resonant → useful for researchers, urbanists, storytellers, and anyone curious about how cities move
- **Gemini usage**: 10 specialized agents with distinct system prompts, tool access, and data field permissions. Router-based dispatch. Batch pre-generation for real-time feel. Multimodal vision input (Critic, Director). Not a chat wrapper — a genuine multi-agent system.
- **Vercel infra**: Deployed, edge-optimized, per-agent API routes, static binary + JSON data on CDN, fast cold starts
- **Multimodal**: Critic and Director agents receive canvas frame captures as Gemini vision input. The agent *sees the art it's directing*.
- **Wow factor**: Someone walks by the demo table and *stops*. The canvas is beautiful. They hover over a pedestrian and hear its story. They ask "how does the ride feel?" and the Passenger answers. The data is real. The perspectives are real. The art is earned.

---

## 14. Narrative Angle for Submission

*"Every day, autonomous vehicles observe millions of moments of human movement — the hesitant pedestrian, the aggressive merge, the cyclist threading through traffic. This data exists as numbers in a protocol buffer. Motion Canvas turns it into art you can see, feel, and converse with — from every perspective.*

*Ask the vehicle why it braked. Ask the passenger how the ride felt. Hover over a pedestrian and hear their story. Ask the city to describe itself. Ten AI agents inhabit the same 9 seconds of real trajectory data, each seeing it differently. Powered by Gemini's reasoning and Waymo's open motion dataset, Motion Canvas is where data becomes empathy — at 60 frames per second."*
