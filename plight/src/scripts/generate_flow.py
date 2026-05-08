from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


VEHICLE_TEMPLATE = {
    "length": 5.0,
    "width": 2.0,
    "maxPosAcc": 2.0,
    "maxNegAcc": 4.5,
    "usualPosAcc": 2.0,
    "usualNegAcc": 4.5,
    "minGap": 2.5,
    "maxSpeed": 11.111,
    "headwayTime": 2,
}


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    probs: Tuple[float, float, float]  # straight, right, left
    freqs: Tuple[float, ...]  # average entry intervals
    target_vehicles: int


SCENARIOS = {
    "jn1": ScenarioConfig("jn1", (0.3, 0.3, 0.4), (9.0, 5.0), 7831),
    "jn2": ScenarioConfig("jn2", (0.4, 0.4, 0.2), (5.5, 5.5), 9172),
    "jn3": ScenarioConfig("jn3", (0.5, 0.3, 0.2), (8.0, 5.0), 8186),
    "hz1": ScenarioConfig("hz1", (0.6, 0.15, 0.25), (7.0, 10.2, 9.3), 6684),
    "hz2": ScenarioConfig("hz2", (0.1, 0.7, 0.2), (10.0, 11.0, 4.0), 8444),
    "hz3": ScenarioConfig("hz3", (0.2, 0.3, 0.5), (4.0, 10.0, 10.0), 8433),
    "hz4": ScenarioConfig("hz4", (0.3, 0.4, 0.3), (8.0, 5.0, 4.0), 11012),
}


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _unit(v: Tuple[float, float]) -> Tuple[float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1]) + 1e-9
    return (v[0] / n, v[1] / n)


def _turn_type(v1: Tuple[float, float], v2: Tuple[float, float]) -> str:
    v1 = _unit(v1)
    v2 = _unit(v2)
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    if dot > 0.8:
        return "go_straight"
    if cross > 0:
        return "turn_left"
    return "turn_right"


def _build_graph(roadnet: dict):
    intersections = {x["id"]: x for x in roadnet["intersections"]}
    roads = {x["id"]: x for x in roadnet["roads"]}

    outgoing: Dict[str, List[str]] = {}
    for road_id, road in roads.items():
        outgoing.setdefault(road["startIntersection"], []).append(road_id)

    entry_roads: List[str] = []
    for road_id, road in roads.items():
        s = intersections[road["startIntersection"]]
        e = intersections[road["endIntersection"]]
        if s["virtual"] and not e["virtual"]:
            entry_roads.append(road_id)

    return intersections, roads, outgoing, entry_roads


def _sample_start_times(cfg: ScenarioConfig, seed: int) -> List[int]:
    rng = random.Random(seed)
    seconds = 3600
    phase_count = len(cfg.freqs)
    phase_len = seconds / phase_count

    weights = [(phase_len / f) for f in cfg.freqs]
    total = sum(weights)
    probs = [w / total for w in weights]

    starts: List[int] = []
    for _ in range(cfg.target_vehicles):
        phase = rng.choices(list(range(phase_count)), weights=probs, k=1)[0]
        t0 = int(phase * phase_len)
        t1 = int((phase + 1) * phase_len) - 1
        starts.append(rng.randint(t0, max(t0, t1)))
    starts.sort()
    return starts


def _choose_next_road(
    rng: random.Random,
    intersections: dict,
    roads: dict,
    outgoing: Dict[str, List[str]],
    current_road_id: str,
    probs: Tuple[float, float, float],
) -> str | None:
    cur = roads[current_road_id]
    inter_id = cur["endIntersection"]
    inter = intersections[inter_id]
    if inter["virtual"]:
        return None

    candidates = []
    cur_start = intersections[cur["startIntersection"]]["point"]
    cur_end = intersections[cur["endIntersection"]]["point"]
    v1 = (cur_end["x"] - cur_start["x"], cur_end["y"] - cur_start["y"])

    for next_road_id in outgoing.get(inter_id, []):
        nxt = roads[next_road_id]
        # Avoid immediate U-turn
        if nxt["endIntersection"] == cur["startIntersection"]:
            continue
        nxt_end = intersections[nxt["endIntersection"]]["point"]
        inter_pt = intersections[inter_id]["point"]
        v2 = (nxt_end["x"] - inter_pt["x"], nxt_end["y"] - inter_pt["y"])
        candidates.append((next_road_id, _turn_type(v1, v2)))

    if not candidates:
        return None

    group = {"go_straight": [], "turn_right": [], "turn_left": []}
    for road_id, t in candidates:
        group[t].append(road_id)

    labels = ["go_straight", "turn_right", "turn_left"]
    picks = []
    weights = []
    for i, label in enumerate(labels):
        if group[label]:
            picks.append(group[label])
            weights.append(probs[i])

    if not picks:
        return None

    pick_group = rng.choices(picks, weights=weights, k=1)[0]
    return rng.choice(pick_group)


def _sample_route(
    rng: random.Random,
    intersections: dict,
    roads: dict,
    outgoing: Dict[str, List[str]],
    entry_roads: List[str],
    probs: Tuple[float, float, float],
    max_hops: int = 80,
) -> List[str]:
    current = rng.choice(entry_roads)
    route = [current]
    for _ in range(max_hops):
        nxt = _choose_next_road(rng, intersections, roads, outgoing, current, probs)
        if nxt is None:
            break
        route.append(nxt)
        if intersections[roads[nxt]["endIntersection"]]["virtual"]:
            break
        current = nxt
    return route


def generate_flow_file(
    roadnet_path: Path,
    output_path: Path,
    scenario: ScenarioConfig,
    seed: int,
) -> int:
    roadnet = _load_json(roadnet_path)
    intersections, roads, outgoing, entry_roads = _build_graph(roadnet)
    if not entry_roads:
        raise RuntimeError(f"No entry roads found in {roadnet_path}")

    starts = _sample_start_times(scenario, seed)
    rng = random.Random(seed + 17)

    flow = []
    for t in starts:
        route = _sample_route(
            rng=rng,
            intersections=intersections,
            roads=roads,
            outgoing=outgoing,
            entry_roads=entry_roads,
            probs=scenario.probs,
        )
        if len(route) < 2:
            continue
        flow.append(
            {
                "vehicle": VEHICLE_TEMPLATE,
                "route": route,
                "interval": 1.0,
                "startTime": int(t),
                "endTime": int(t),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(flow, f, ensure_ascii=False)

    return len(flow)


def _check_counts(generated: Dict[str, int]) -> None:
    for name, count in generated.items():
        scenario_name = name.rsplit("_", 1)[0]
        target = SCENARIOS[scenario_name].target_vehicles
        rel = abs(count - target) / max(target, 1)
        if rel > 0.03:
            raise RuntimeError(
                f"{name} generated {count}, target {target}, outside ±3% range."
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/root/autodl-tmp/mbrl/plight/data"),
        help="Dataset root.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--with_splits",
        action="store_true",
        help="Also generate held-out train/val/test flow files for each scenario.",
    )
    args = parser.parse_args()

    root = args.root
    generated_counts: Dict[str, int] = {}

    jn_roadnet = root / "Jinan" / "3_4" / "roadnet_3_4.json"
    hz_roadnet = root / "Hangzhou" / "4_4" / "roadnet_4_4.json"

    seed_offsets = {
        "jn1": 11,
        "jn2": 22,
        "jn3": 33,
        "hz1": 44,
        "hz2": 55,
        "hz3": 66,
        "hz4": 77,
    }

    split_offsets = {"train": 0, "val": 1000, "test": 2000}

    def generate_one(key: str, roadnet_path: Path, folder: Path) -> None:
        out = folder / f"{key}.json"
        generated_counts[key] = generate_flow_file(
            roadnet_path=roadnet_path,
            output_path=out,
            scenario=SCENARIOS[key],
            seed=args.seed + seed_offsets[key],
        )
        if args.with_splits:
            for split, split_offset in split_offsets.items():
                split_key = f"{key}_{split}"
                split_out = folder / f"{split_key}.json"
                generated_counts[split_key] = generate_flow_file(
                    roadnet_path=roadnet_path,
                    output_path=split_out,
                    scenario=SCENARIOS[key],
                    seed=args.seed + seed_offsets[key] + split_offset,
                )

    for key in ("jn1", "jn2", "jn3"):
        generate_one(key, jn_roadnet, root / "Jinan" / "3_4")
    for key in ("hz1", "hz2", "hz3", "hz4"):
        generate_one(key, hz_roadnet, root / "Hangzhou" / "4_4")

    _check_counts(generated_counts)
    for k, v in generated_counts.items():
        scenario_name = k.rsplit("_", 1)[0]
        print(f"{k}: generated={v}, target={SCENARIOS[scenario_name].target_vehicles}")


if __name__ == "__main__":
    main()
