# Devkit query engine: how it actually behaves

Notes from reading `third_party/cascade-devkit/src/cascade_av/query/` at `release/0.2.1`. The code
differs from `docs/user/query_language.md` in several places, and the code wins. `avcsr.engine` was
written against these semantics. Items marked [V] were verified by running the engine.

## Evaluation model
- One clip at a time; a clip is retrieved iff the root MatchSet is non-empty. `clips()` = unique ids.
- Leaf matches carry `(entity, interval)`. `and`/`or`/`not` look only at emptiness; `while`,
  `while_strict`, `then`, `before` look at intervals; `because_of` looks at entity ids.
- Fallback interval = clip span `[0, duration_s]` whenever a start or end timestamp is unparseable.

## Candidates and intervals per entity
| Entity | Candidates | Interval |
|---|---|---|
| `agent` (and `agent.type/pos/dir/...`) | `annotation.agents` | visibility window, else clip span |
| `ego` | the ego | always clip span |
| `agent.action` / `ego.action` | flattened actions | action start/end |
| `agent.prop` / `ego.prop` | properties | property window |
| `light` | flattened `LightStates` of all heads of all lights | the state's own window |
| `obj` | traffic objects | visibility window (state entry times ignored) |
| `env`, `cond` | environments, conditions | their window |
- `agent.pos`/`agent.dir` are sampled at the midpoint of the visibility window; `pos_any`/`dir_any`
  are the distinct values over all poses.
- `agent.signaling` = intents of props with `property_type == "Signal"`.
- `light` attributes: `color`, `state` (Fixed/Flashing/OFF — **not** `type`), `shape`
  (Round/Arrow_Left/Arrow_Right/Arrow_Up), `on_ego_path` (yellow_on_ego_path),
  `ego_in_on_yellow`, `could_have_cleared`, `affects_ego` (owner head, string-typed True/False).
  Flashing yellow = `light(color = yellow, state = flashing)`.

## Atom comparison
- Alias lookup is lowercase-keyed; a miss resolves to the literal string (no error).
- Action types: `action_type_matches(s, C)`: `s == c` or (`"(" not in c` and `s.startswith(c + " (")`).
  So `walk` → `oxd:Walk` matches every suffixed variant; `change_lane_left` is exact;
  `Jaywalk` (standalone verb) never matches `oxd:Walk (jaywalk)`.
- List attributes: `=`/`in` → any; `!=` → all-not (vacuously true for empty list).
- Scalars: `!=` is satisfied by None.

## Entity identity
- Outside a clause every atom is an independent existential: `agent.type = ped and
  agent.action.type = walk` may be different agents.
- `agent(type = ped, action.type = walk)` couples to the same agent (dotted sub-path). But
  `agent(type = ped, action(type = walk))` is **not** coupled [V] — sub-entity clauses fall back to
  clip level. Use the dotted form.
- Entity-clause matches carry the clause entity's interval (agent visibility), not the action's.

## Operators
- `A and B`: empty if either empty, else concatenation. **No temporal overlap required.**
- `A or B`: concatenation.
- `not A`: evaluated in the current window union; if A non-empty → empty, else one match with the
  first window piece (or clip span).
- `A while B`: pairs with closed overlap (`a.s <= b.e and b.s <= a.e`, endpoint touch counts);
  interval = intersection (may be zero-length). `while_strict` requires positive duration.
- `A then(K) B`: `b.s >= a.s` and (closed overlap or `0 <= b.s - a.e <= K`); K default 0;
  interval `[a.s, max(a.e, b.e)]`. `then (` always expects a number [V].
- `A before(K) B`: `gap = b.s - a.e > 0` and `gap <= K` if given; `before(0)` never matches.
- `A because_of B`: for each left match whose entity is an Agent/Ego **action** with non-empty
  `because_of`, and each right match whose entity has an `id` in that list. No temporal condition.
  Right-side id is the entity's **own** id: Agent.id, action id, **LightStates.id** (not head/light) [V],
  TrafficObject.id, Environment.id, Condition.id, property id. Ego has no id → never a cause.
- `S influenced_by P`: S must be `ego`/`agent` ref or clause. Uses `Influence` windows with positive
  duration, resolves influencer ids via IdIndex (agent/ego/obj/light_state/signal_head/traffic_light);
  mixed-entity RHS leaks to clip level [V].
- `within W: E`: W's match intervals become the window set; leaves of E are clipped to the first
  overlapping piece; operators do not re-apply the window.

## Time
- `parse_timestamp`: fullmatch of `(?:(\d+):)?(\d+(?:\.\d+)?)` → `min*60 + float(sec)`.
  Accepts `0:5.4`, `0.000`, `20`, `0:75`; rejects `""`, `-1.0`, `.5`, `5.`, whitespace.
- `Interval` closed; `overlaps` includes touching; `duration = max(0, e - s)`.

## Alias tables (constants.py) — see the file for the full sets
- agent_type: car, truck (Truck + Heavy-duty), bus, motorcycle, emergency, bicycle, scooter, animal,
  ped_adult, ped_kid, ped_personnel, ped_officer/officer, ped_stroller, ped_wheelchair,
  ped_other (Pedestrian (Other) + Pedestrian), generic_vehicle (Vehicle), other;
  parents vehicle, cyclist, ped, vru.
- action_type: drive, stop, park, walk, stand, run, yield, decel, creep, enter, follow, abort,
  reverse, turn_left, turn_right, uturn, change_lane(_left/_right), nudge(_in/_out), overtake,
  jaywalk_action (Jaywalk), other; parents turn, stop_yield_decel.
- obj_type: traffic_sign, stop_sign, yield_sign, speed_limit_sign, warning_sign, cone, roadblock,
  bollard, boom_gate, do_not_enter, portable_indicator, portable_display, fallen_object, trash,
  dirt, other_debris, …; parents sign, debris, fallen, barrier (Barrier+Bollard+Roadblocks+Cone).
- property_type: signal, slow, fast, aggressive, erratic, emergency, on_duty, double_parked,
  outside_camera, stopped, other. signaling_intent: signal_left/right, proceed, stop, caution,
  slow (Slow Down), follow, danger, unclear, other.
- light_color red/yellow/green/other; light_state fixed/flashing/off; light_shape round/arrow_*.
- position front/left/right/behind; direction same/opposite/perpendicular_rl/lr.
- agent_amount single, row/group (Row/group), traffic tiers (deprecated).
