"""
Extract WOMD scenarios from TFRecord into the Motion Canvas format.

Output per scene:
  scenes/<scene_id>/
    meta.json      - scenario metadata
    frames.bin     - Float32Array [x, y, vx, vy, heading] × agents × timesteps
    agents.json    - per-agent metadata
    map.json       - static map features
    signals.json   - traffic signal states per timestep
  scenes/index.json - master index for Curator search

Usage:
  python scripts/extract_scenes.py --input data/raw/training.tfrecord-00000-of-01000 --num_scenes 2
"""

import argparse
import json
import math
import os
import struct
import sys

import numpy as np
import tensorflow as tf


# ── TFRecord parsing ─────────────────────────────────────────────────────────
# WOMD stores Scenario protos as tf.train.Example with a single bytes feature.
# We need the waymo_open_dataset proto to decode, but since the pip package
# doesn't work on macOS ARM, we parse the tf.train.Example features directly.
#
# WOMD v1.3.1 scenario TFRecords store data as serialized Scenario protos
# inside a tf.train.Example wrapper OR as raw Scenario protos.
# We'll try both approaches.

def try_parse_as_scenario_proto(raw_record):
    """Attempt to parse using the waymo_open_dataset package if available."""
    try:
        from waymo_open_dataset.protos import scenario_pb2
        scenario = scenario_pb2.Scenario()
        scenario.ParseFromString(raw_record)
        return scenario
    except ImportError:
        return None


def parse_scenario_from_example(raw_record):
    """Parse scenario from tf.train.Example format used in WOMD."""
    example = tf.train.Example()
    example.ParseFromString(raw_record)
    features = example.features.feature

    scenario = {}

    # Helper to get feature values
    def get_float_list(key):
        if key in features:
            return list(features[key].float_list.value)
        return []

    def get_int64_list(key):
        if key in features:
            return list(features[key].int64_list.value)
        return []

    def get_bytes_list(key):
        if key in features:
            return list(features[key].bytes_list.value)
        return []

    # Scenario ID
    scenario_id_bytes = get_bytes_list('scenario/id')
    if scenario_id_bytes:
        scenario['scenario_id'] = scenario_id_bytes[0].decode('utf-8')
    else:
        scenario['scenario_id'] = 'unknown'

    # Timestamps
    scenario['timestamps_seconds'] = get_float_list('scenario/timestamps_seconds')
    if not scenario['timestamps_seconds']:
        # Try alternate key
        scenario['timestamps_seconds'] = get_float_list('timestamps_seconds')

    # Current time index
    cti = get_int64_list('scenario/current_time_index')
    if not cti:
        cti = get_int64_list('current_time_index')
    scenario['current_time_index'] = int(cti[0]) if cti else 10

    # SDC track index
    sdc = get_int64_list('scenario/sdc_track_index')
    if not sdc:
        sdc = get_int64_list('sdc_track_index')
    scenario['sdc_track_index'] = int(sdc[0]) if sdc else 0

    # Objects of interest
    ooi = get_int64_list('scenario/objects_of_interest')
    if not ooi:
        ooi = get_int64_list('objects_of_interest')
    scenario['objects_of_interest'] = [int(x) for x in ooi]

    return scenario, features


def extract_tracks_from_features(features, num_timesteps):
    """Extract track data from tf.train.Example features."""

    def get_float_list(key):
        if key in features:
            return list(features[key].float_list.value)
        return []

    def get_int64_list(key):
        if key in features:
            return list(features[key].int64_list.value)
        return []

    # State features - these are flattened: [agent0_t0, agent0_t1, ..., agent1_t0, ...]
    # or [t0_agent0, t0_agent1, ..., t1_agent0, ...] depending on version
    state_x = get_float_list('state/x')
    state_y = get_float_list('state/y')
    state_vx = get_float_list('state/velocity_x')
    state_vy = get_float_list('state/velocity_y')
    state_heading = get_float_list('state/heading')
    state_width = get_float_list('state/width')
    state_length = get_float_list('state/length')
    state_height = get_float_list('state/height')
    state_valid = get_int64_list('state/valid')
    state_type = get_int64_list('state/type')
    state_id = get_float_list('state/id')
    if not state_id:
        state_id = get_int64_list('state/id')

    if not state_x:
        return []

    # Determine number of agents
    total_entries = len(state_x)
    num_agents = total_entries // num_timesteps

    if num_agents == 0:
        return []

    tracks = []
    for a in range(num_agents):
        track = {
            'id': int(state_id[a * num_timesteps]) if state_id else a,
            'object_type': int(state_type[a * num_timesteps]) if state_type else 0,
            'states': []
        }

        # Get per-agent dimensions (constant across time, take first valid)
        w = state_width[a * num_timesteps] if state_width else 2.0
        l = state_length[a * num_timesteps] if state_length else 4.5
        h = state_height[a * num_timesteps] if state_height else 1.5

        track['width'] = w
        track['length'] = l
        track['height'] = h

        valid_start = None
        valid_end = None

        for t in range(num_timesteps):
            idx = a * num_timesteps + t
            v = bool(state_valid[idx]) if state_valid else True

            if v:
                if valid_start is None:
                    valid_start = t
                valid_end = t

            track['states'].append({
                'center_x': state_x[idx],
                'center_y': state_y[idx],
                'velocity_x': state_vx[idx] if state_vx else 0.0,
                'velocity_y': state_vy[idx] if state_vy else 0.0,
                'heading': state_heading[idx] if state_heading else 0.0,
                'valid': v
            })

        track['valid_start'] = valid_start if valid_start is not None else 0
        track['valid_end'] = valid_end if valid_end is not None else num_timesteps - 1
        tracks.append(track)

    return tracks


def extract_map_from_features(features):
    """Extract map features from tf.train.Example features."""

    def get_float_list(key):
        if key in features:
            return list(features[key].float_list.value)
        return []

    def get_int64_list(key):
        if key in features:
            return list(features[key].int64_list.value)
        return []

    # Road graph features (flat representation)
    rg_x = get_float_list('roadgraph_samples/xyz')
    rg_type = get_int64_list('roadgraph_samples/type')
    rg_id = get_int64_list('roadgraph_samples/id')
    rg_valid = get_int64_list('roadgraph_samples/valid')

    if not rg_x and not rg_type:
        # Try alternate keys
        rg_x = get_float_list('road_graph/xyz')
        rg_type = get_int64_list('road_graph/type')
        rg_id = get_int64_list('road_graph/id')

    map_features = []

    if rg_x and rg_id:
        # xyz is packed as [x0, y0, z0, x1, y1, z1, ...]
        num_points = len(rg_x) // 3

        # Group points by feature ID
        features_by_id = {}
        for i in range(num_points):
            if rg_valid and not rg_valid[i]:
                continue
            fid = int(rg_id[i]) if rg_id else i
            ftype = int(rg_type[i]) if rg_type else 0

            if fid not in features_by_id:
                features_by_id[fid] = {
                    'id': fid,
                    'type': ftype,
                    'points': []
                }
            features_by_id[fid]['points'].append({
                'x': float(rg_x[i * 3]),
                'y': float(rg_x[i * 3 + 1]),
                'z': float(rg_x[i * 3 + 2]) if len(rg_x) > i * 3 + 2 else 0.0
            })

        # Convert type codes to human-readable
        # WOMD road graph types:
        # 1: LaneCenter-Freeway, 2: LaneCenter-SurfaceStreet, 3: LaneCenter-BikeLane
        # 6: RoadLine-BrokenSingleWhite, 7: RoadLine-SolidSingleWhite, 8: RoadLine-SolidDoubleWhite
        # 9: RoadLine-BrokenSingleYellow, 10: RoadLine-BrokenDoubleYellow
        # 11: RoadLine-SolidSingleYellow, 12: RoadLine-SolidDoubleYellow, 13: RoadLine-PassingDoubleYellow
        # 15: RoadEdge-Boundary, 16: RoadEdge-Median
        # 17: StopSign, 18: Crosswalk, 19: SpeedBump
        TYPE_NAMES = {
            1: 'LaneCenter-Freeway', 2: 'LaneCenter-SurfaceStreet', 3: 'LaneCenter-BikeLane',
            6: 'RoadLine-BrokenSingleWhite', 7: 'RoadLine-SolidSingleWhite',
            8: 'RoadLine-SolidDoubleWhite', 9: 'RoadLine-BrokenSingleYellow',
            10: 'RoadLine-BrokenDoubleYellow', 11: 'RoadLine-SolidSingleYellow',
            12: 'RoadLine-SolidDoubleYellow', 13: 'RoadLine-PassingDoubleYellow',
            15: 'RoadEdge-Boundary', 16: 'RoadEdge-Median',
            17: 'StopSign', 18: 'Crosswalk', 19: 'SpeedBump'
        }

        for fid, feat in features_by_id.items():
            feat['type_name'] = TYPE_NAMES.get(feat['type'], f'Unknown-{feat["type"]}')
            map_features.append(feat)

    return map_features


def extract_signals_from_features(features, num_timesteps):
    """Extract traffic signal states from tf.train.Example features."""

    def get_float_list(key):
        if key in features:
            return list(features[key].float_list.value)
        return []

    def get_int64_list(key):
        if key in features:
            return list(features[key].int64_list.value)
        return []

    # Traffic light states
    tl_state = get_int64_list('traffic_light_state/current_state')
    tl_x = get_float_list('traffic_light_state/x')
    tl_y = get_float_list('traffic_light_state/y')
    tl_id = get_int64_list('traffic_light_state/id')
    tl_valid = get_int64_list('traffic_light_state/valid')

    STATE_NAMES = {
        0: 'UNKNOWN', 1: 'ARROW_STOP', 2: 'ARROW_CAUTION', 3: 'ARROW_GO',
        4: 'STOP', 5: 'CAUTION', 6: 'GO', 7: 'FLASHING_STOP', 8: 'FLASHING_CAUTION'
    }

    signals = []

    if tl_state:
        # These are flattened: num_signals × num_timesteps
        num_signals = len(tl_state) // num_timesteps if num_timesteps > 0 else 0

        for t in range(num_timesteps):
            timestep_signals = []
            for s in range(num_signals):
                idx = s * num_timesteps + t
                if tl_valid and idx < len(tl_valid) and not tl_valid[idx]:
                    continue
                if idx < len(tl_state):
                    state_val = int(tl_state[idx])
                    sig = {
                        'state': STATE_NAMES.get(state_val, f'UNKNOWN_{state_val}'),
                        'state_code': state_val
                    }
                    if tl_id and s < len(tl_id):
                        sig['id'] = int(tl_id[s])
                    if tl_x and idx < len(tl_x):
                        sig['x'] = float(tl_x[idx])
                        sig['y'] = float(tl_y[idx])
                    timestep_signals.append(sig)

            signals.append({'timestep': t, 'signals': timestep_signals})

    return signals


# ── Scenario processing ──────────────────────────────────────────────────────

OBJECT_TYPE_NAMES = {0: 'TYPE_UNSET', 1: 'TYPE_VEHICLE', 2: 'TYPE_PEDESTRIAN', 3: 'TYPE_CYCLIST', 4: 'TYPE_OTHER'}


def compute_drama_score(tracks, num_timesteps):
    """Compute a drama heuristic for scene ranking."""
    velocity_vars = []
    min_distances = []
    heading_changes = []
    agent_types = set()

    valid_tracks = [t for t in tracks if t['valid_start'] is not None]

    for track in valid_tracks:
        agent_types.add(track['object_type'])
        velocities = []
        headings = []
        for s in track['states']:
            if s['valid']:
                v = math.sqrt(s['velocity_x']**2 + s['velocity_y']**2)
                velocities.append(v)
                headings.append(s['heading'])

        if len(velocities) > 1:
            velocity_vars.append(np.var(velocities))
        if len(headings) > 1:
            deltas = [abs(headings[i+1] - headings[i]) for i in range(len(headings)-1)]
            heading_changes.append(np.mean(deltas))

    # Min pairwise distance at any frame
    for t in range(num_timesteps):
        positions = []
        for track in valid_tracks:
            s = track['states'][t]
            if s['valid']:
                positions.append((s['center_x'], s['center_y']))
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                d = math.sqrt((positions[i][0]-positions[j][0])**2 + (positions[i][1]-positions[j][1])**2)
                min_distances.append(d)

    avg_vel_var = np.mean(velocity_vars) if velocity_vars else 0
    min_dist = min(min_distances) if min_distances else 100
    avg_heading_change = np.mean(heading_changes) if heading_changes else 0
    type_diversity = len(agent_types)

    # Higher score = more dramatic
    # Close passes + speed changes + turning + diverse agents = drama
    score = (
        avg_vel_var * 2.0 +
        max(0, 20 - min_dist) * 3.0 +  # closer = more dramatic
        avg_heading_change * 50.0 +
        type_diversity * 5.0
    )
    return round(float(score), 2)


def process_scenario(raw_record, scene_dir):
    """Process a single scenario record and write output files."""
    scenario, features = parse_scenario_from_example(raw_record)

    timestamps = scenario['timestamps_seconds']
    num_timesteps = len(timestamps) if timestamps else 91

    # If no timestamps parsed, generate default 91 steps at 10Hz
    if not timestamps:
        timestamps = [i * 0.1 for i in range(91)]
        num_timesteps = 91

    tracks = extract_tracks_from_features(features, num_timesteps)
    if not tracks:
        return None

    map_features = extract_map_from_features(features)
    signals = extract_signals_from_features(features, num_timesteps)

    num_agents = len(tracks)
    agent_types = list(set(OBJECT_TYPE_NAMES.get(t['object_type'], 'UNKNOWN') for t in tracks))

    # ── Write frames.bin ──
    # Format: Float32Array [x, y, vx, vy, heading] × agents × timesteps
    # Layout: frame-major → for frame in frames: for agent in agents: [x, y, vx, vy, heading]
    frame_data = []
    for t in range(num_timesteps):
        for track in tracks:
            s = track['states'][t]
            if s['valid']:
                frame_data.extend([s['center_x'], s['center_y'], s['velocity_x'], s['velocity_y'], s['heading']])
            else:
                frame_data.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    os.makedirs(scene_dir, exist_ok=True)
    frames_path = os.path.join(scene_dir, 'frames.bin')
    with open(frames_path, 'wb') as f:
        f.write(struct.pack(f'{len(frame_data)}f', *frame_data))

    # ── Write agents.json ──
    agents = []
    for track in tracks:
        agents.append({
            'id': track['id'],
            'type': OBJECT_TYPE_NAMES.get(track['object_type'], 'UNKNOWN'),
            'object_type': track['object_type'],
            'length': round(track['length'], 2),
            'width': round(track['width'], 2),
            'height': round(track['height'], 2),
            'valid_start': track['valid_start'],
            'valid_end': track['valid_end']
        })

    with open(os.path.join(scene_dir, 'agents.json'), 'w') as f:
        json.dump(agents, f, indent=2)

    # ── Write map.json ──
    with open(os.path.join(scene_dir, 'map.json'), 'w') as f:
        json.dump(map_features, f)

    # ── Write signals.json ──
    with open(os.path.join(scene_dir, 'signals.json'), 'w') as f:
        json.dump(signals, f)

    # ── Compute drama score ──
    drama = compute_drama_score(tracks, num_timesteps)

    # ── Write meta.json ──
    meta = {
        'id': scenario['scenario_id'],
        'num_agents': num_agents,
        'num_timesteps': num_timesteps,
        'agent_types': agent_types,
        'has_pedestrians': 'TYPE_PEDESTRIAN' in agent_types,
        'has_cyclists': 'TYPE_CYCLIST' in agent_types,
        'sdc_track_index': scenario['sdc_track_index'],
        'objects_of_interest': scenario['objects_of_interest'],
        'objects_of_interest_count': len(scenario['objects_of_interest']),
        'current_time_index': scenario['current_time_index'],
        'timestamps_seconds': timestamps,
        'drama_score': drama
    }

    with open(os.path.join(scene_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    return meta


def main():
    parser = argparse.ArgumentParser(description='Extract WOMD scenarios to Motion Canvas format')
    parser.add_argument('--input', required=True, help='Path to TFRecord file')
    parser.add_argument('--output', default='public/scenes', help='Output directory')
    parser.add_argument('--num_scenes', type=int, default=2, help='Number of scenes to extract')
    parser.add_argument('--pick_dramatic', action='store_true', help='Scan all and pick most dramatic')
    args = parser.parse_args()

    print(f"Reading TFRecord: {args.input}")
    dataset = tf.data.TFRecordDataset(args.input)

    if args.pick_dramatic:
        # Scan all scenarios, pick top N by drama score
        print("Scanning all scenarios for drama score...")
        all_records = []
        for i, raw in enumerate(dataset):
            all_records.append(raw.numpy())
            if (i + 1) % 50 == 0:
                print(f"  Scanned {i+1} scenarios...")
        print(f"Total scenarios in shard: {len(all_records)}")

        # Quick-score each
        scored = []
        for i, rec in enumerate(all_records):
            try:
                scenario, features = parse_scenario_from_example(rec)
                timestamps = scenario['timestamps_seconds']
                num_ts = len(timestamps) if timestamps else 91
                tracks = extract_tracks_from_features(features, num_ts)
                if tracks:
                    score = compute_drama_score(tracks, num_ts)
                    scored.append((score, i, rec))
            except Exception as e:
                print(f"  Skip scenario {i}: {e}")

        scored.sort(reverse=True)
        records_to_process = [(s[1], s[2]) for s in scored[:args.num_scenes]]
        print(f"Selected top {args.num_scenes} by drama: {[s[0] for s in scored[:args.num_scenes]]}")
    else:
        # Just take first N
        records_to_process = []
        for i, raw in enumerate(dataset):
            if i >= args.num_scenes:
                break
            records_to_process.append((i, raw.numpy()))

    # Process selected scenarios
    index = []
    for idx, (orig_idx, raw_record) in enumerate(records_to_process):
        scene_id = f"scene_{idx:03d}"
        scene_dir = os.path.join(args.output, scene_id)
        print(f"\nProcessing scenario {orig_idx} → {scene_id}...")

        try:
            meta = process_scenario(raw_record, scene_dir)
            if meta:
                meta['scene_dir'] = scene_id
                index.append(meta)
                print(f"  ✓ {meta['num_agents']} agents, drama={meta['drama_score']}, types={meta['agent_types']}")
            else:
                print(f"  ✗ No tracks found, skipping")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()

    # Write master index
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'index.json'), 'w') as f:
        json.dump(index, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Extracted {len(index)} scenes to {args.output}/")
    print(f"Master index: {args.output}/index.json")
    for entry in index:
        print(f"  {entry['scene_dir']}: {entry['num_agents']} agents, drama={entry['drama_score']}")


if __name__ == '__main__':
    main()
