from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cityflow
import numpy as np


LOGICAL_PHASES = ["ew_straight", "ns_straight", "ew_left", "ns_left"]


@dataclass
class IntersectionMeta:
    idx: int
    inter_id: str
    incoming_lanes: List[str]
    lane_phase_groups: List[int]
    neighbors: List[int]
    logical_to_engine_phase: Dict[int, int]


def create_cityflow_config(
    output_path: Path,
    roadnet_path: Path,
    flow_path: Path,
    interval: float = 1.0,
    rl_traffic_light: bool = True,
    save_replay: bool = False,
    seed: int = 0,
) -> None:
    cfg = {
        "interval": interval,
        "seed": seed,
        "laneChange": False,
        "dir": str(flow_path.parent.resolve()) + "/",
        "roadnetFile": str(roadnet_path.name),
        "flowFile": str(flow_path.name),
        "rlTrafficLight": rl_traffic_light,
        "saveReplay": save_replay,
        "roadnetLogFile": "roadnetLogFile.json",
        "replayLogFile": "replayLogFile.txt",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


class CityFlowMultiIntersectionEnv:
    def __init__(
        self,
        roadnet_path: Path,
        flow_path: Path,
        cfg_path: Path,
        thread_num: int = 6,
        action_interval: int = 10,
        episode_seconds: int = 3600,
        min_action_time: int = 10,
        yellow_time: int = 0,
        all_red_time: int = 0,
        transition_phase_id: int = 0,
        seed: int = 0,
    ) -> None:
        self.roadnet_path = Path(roadnet_path)
        self.flow_path = Path(flow_path)
        self.cfg_path = Path(cfg_path)
        self.thread_num = int(thread_num)
        self.action_interval = int(action_interval)
        self.episode_seconds = int(episode_seconds)
        self.max_steps = self.episode_seconds // self.action_interval
        self.min_action_time = max(0, int(min_action_time))
        self.yellow_time = max(0, int(yellow_time))
        self.all_red_time = max(0, int(all_red_time))
        self.transition_phase_id = max(0, int(transition_phase_id))
        self.seed = int(seed)

        create_cityflow_config(
            output_path=self.cfg_path,
            roadnet_path=self.roadnet_path,
            flow_path=self.flow_path,
            seed=self.seed,
        )
        self.engine = cityflow.Engine(str(self.cfg_path), self.thread_num)
        self.metas, self.intersection_ids = self._build_metas(self.roadnet_path)
        self.num_agents = len(self.metas)
        self.max_incoming_lanes = max(len(m.incoming_lanes) for m in self.metas)
        self.obs_dim = 4 + self.max_incoming_lanes
        self.action_dim = 4
        self._lane_id_matrix, self._lane_valid_mask = self._build_lane_lookup()
        self._phase_lane_mask = self._build_phase_lane_mask()
        self._departure_times = self._load_departure_times(self.flow_path)
        self.total_vehicle_count = len(self._departure_times)
        self._step_count = 0
        self._last_logical_actions = np.zeros(self.num_agents, dtype=np.int64)
        self._current_logical_actions = np.zeros(self.num_agents, dtype=np.int64)
        self._phase_elapsed = np.full(self.num_agents, self.min_action_time, dtype=np.int64)

    @staticmethod
    def _load_departure_times(flow_path: Path) -> List[float]:
        with flow_path.open("r", encoding="utf-8") as f:
            flows = json.load(f)

        departures: List[float] = []
        for item in flows:
            start = float(item.get("startTime", 0.0))
            end = float(item.get("endTime", start))
            interval = float(item.get("interval", 1.0))
            interval = max(interval, 1e-6)

            t = start
            while t <= end + 1e-9:
                departures.append(t)
                t += interval

        departures.sort()
        return departures

    @staticmethod
    def _build_metas(roadnet_path: Path) -> Tuple[List[IntersectionMeta], List[str]]:
        with roadnet_path.open("r", encoding="utf-8") as f:
            roadnet = json.load(f)

        intersections = {x["id"]: x for x in roadnet["intersections"]}
        roads = {x["id"]: x for x in roadnet["roads"]}
        non_virtual = [x for x in roadnet["intersections"] if not x["virtual"]]
        non_virtual_ids = [x["id"] for x in non_virtual]
        id_to_idx = {iid: i for i, iid in enumerate(non_virtual_ids)}

        outgoing = {}
        incoming = {}
        for rid, r in roads.items():
            outgoing.setdefault(r["startIntersection"], []).append(rid)
            incoming.setdefault(r["endIntersection"], []).append(rid)

        metas: List[IntersectionMeta] = []
        for idx, inter in enumerate(non_virtual):
            iid = inter["id"]
            neighbors = set()
            for rid in inter["roads"]:
                r = roads[rid]
                s, e = r["startIntersection"], r["endIntersection"]
                if s in id_to_idx and s != iid:
                    neighbors.add(id_to_idx[s])
                if e in id_to_idx and e != iid:
                    neighbors.add(id_to_idx[e])

            incoming_lanes = []
            lane_phase_groups = []
            for rid in incoming.get(iid, []):
                lane_count = len(roads[rid]["lanes"])
                direction = CityFlowMultiIntersectionEnv._road_dir(rid, roads, intersections, iid)
                straight_group = 0 if direction in {"east", "west"} else 1
                left_group = 2 if direction in {"east", "west"} else 3
                for li in range(lane_count):
                    incoming_lanes.append(f"{rid}_{li}")
                    lane_phase_groups.append(left_group if li == lane_count - 1 else straight_group)

            logical_to_engine_phase = CityFlowMultiIntersectionEnv._infer_phase_mapping(
                inter, roads, intersections
            )
            metas.append(
                IntersectionMeta(
                    idx=idx,
                    inter_id=iid,
                    incoming_lanes=incoming_lanes,
                    lane_phase_groups=lane_phase_groups,
                    neighbors=sorted(neighbors),
                    logical_to_engine_phase=logical_to_engine_phase,
                )
            )
        return metas, non_virtual_ids

    def _build_lane_lookup(self) -> Tuple[np.ndarray, np.ndarray]:
        lane_ids = np.empty((self.num_agents, self.max_incoming_lanes), dtype=object)
        lane_ids[:, :] = ""
        valid = np.zeros((self.num_agents, self.max_incoming_lanes), dtype=bool)
        for i, meta in enumerate(self.metas):
            lanes = meta.incoming_lanes[: self.max_incoming_lanes]
            if lanes:
                lane_ids[i, : len(lanes)] = lanes
                valid[i, : len(lanes)] = True
        return lane_ids, valid

    def _build_phase_lane_mask(self) -> np.ndarray:
        mask = np.zeros((self.num_agents, self.action_dim, self.max_incoming_lanes), dtype=np.float32)
        for i, meta in enumerate(self.metas):
            for lane_idx, phase_group in enumerate(meta.lane_phase_groups[: self.max_incoming_lanes]):
                mask[i, int(phase_group), lane_idx] = 1.0
        # Keep empty phase groups selectable but neutral; this avoids divide-by-zero
        # downstream when a roadnet lacks an explicit left-turn lane.
        return mask

    @staticmethod
    def _road_dir(
        road_id: str,
        roads: dict,
        intersections: dict,
        from_intersection_id: str,
    ) -> str:
        road = roads[road_id]
        other = (
            road["endIntersection"]
            if road["startIntersection"] == from_intersection_id
            else road["startIntersection"]
        )
        p0 = intersections[from_intersection_id]["point"]
        p1 = intersections[other]["point"]
        dx = p1["x"] - p0["x"]
        dy = p1["y"] - p0["y"]
        if abs(dx) >= abs(dy):
            return "east" if dx > 0 else "west"
        return "north" if dy > 0 else "south"

    @staticmethod
    def _infer_phase_mapping(intersection: dict, roads: dict, intersections: dict) -> Dict[int, int]:
        # Map each of the four logical phases to one physical CityFlow phase index.
        # We select the phase index whose active road-links best match the logical movement.
        road_links = intersection.get("roadLinks", [])
        phase_defs = intersection["trafficLight"]["lightphases"]

        desired = {
            0: ("go_straight", {"east", "west"}),
            1: ("go_straight", {"north", "south"}),
            2: ("turn_left", {"east", "west"}),
            3: ("turn_left", {"north", "south"}),
        }
        logical_to_phase = {}

        for logical_id, (move_type, axis_dirs) in desired.items():
            best_phase = 1 if len(phase_defs) > 1 else 0
            best_score = -1
            for p_idx, p in enumerate(phase_defs):
                score = 0
                for rli in p.get("availableRoadLinks", []):
                    if rli >= len(road_links):
                        continue
                    rl = road_links[rli]
                    if rl.get("type") != move_type:
                        continue
                    start_road = rl["startRoad"]
                    d = CityFlowMultiIntersectionEnv._road_dir(
                        start_road, roads, intersections, intersection["id"]
                    )
                    if d in axis_dirs:
                        score += 1
                if score > best_score:
                    best_score = score
                    best_phase = p_idx
            logical_to_phase[logical_id] = best_phase
        return logical_to_phase

    def _obs(self) -> np.ndarray:
        lane_wait = self.engine.get_lane_waiting_vehicle_count()
        obs = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
        obs[np.arange(self.num_agents), self._last_logical_actions] = 1.0
        queue = np.fromiter(
            (float(lane_wait.get(str(lane_id), 0.0)) for lane_id in self._lane_id_matrix.ravel()),
            dtype=np.float32,
            count=self.num_agents * self.max_incoming_lanes,
        ).reshape(self.num_agents, self.max_incoming_lanes)
        obs[:, 4:] = queue * self._lane_valid_mask
        return obs

    def _reward(self) -> np.ndarray:
        lane_wait = self.engine.get_lane_waiting_vehicle_count()
        queue = np.fromiter(
            (float(lane_wait.get(str(lane_id), 0.0)) for lane_id in self._lane_id_matrix.ravel()),
            dtype=np.float32,
            count=self.num_agents * self.max_incoming_lanes,
        ).reshape(self.num_agents, self.max_incoming_lanes)
        return -(queue * self._lane_valid_mask).sum(axis=1).astype(np.float32)

    def reset(self) -> np.ndarray:
        self.engine.reset()
        self.engine.set_random_seed(self.seed)
        self._step_count = 0
        self._last_logical_actions[:] = 0
        self._current_logical_actions[:] = 0
        self._phase_elapsed[:] = self.min_action_time
        return self._obs()

    def _pending_vehicle_count(self) -> int:
        current_time = float(self.engine.get_current_time())
        departed = bisect.bisect_right(self._departure_times, current_time)
        return self.total_vehicle_count - departed

    def step(self, logical_actions: np.ndarray):
        requested_actions = np.asarray(logical_actions, dtype=np.int64)
        logical_actions = self._accepted_actions(requested_actions)
        transition_agents = logical_actions != self._current_logical_actions

        transition_steps = min(
            self.action_interval,
            int(self.yellow_time + self.all_red_time) if np.any(transition_agents) else 0,
        )
        if transition_steps > 0:
            for i, meta in enumerate(self.metas):
                phase_id = (
                    self.transition_phase_id
                    if transition_agents[i]
                    else meta.logical_to_engine_phase.get(int(self._current_logical_actions[i]), 1)
                )
                self.engine.set_tl_phase(meta.inter_id, int(phase_id))
            for _ in range(transition_steps):
                self.engine.next_step()

        for i, meta in enumerate(self.metas):
            a = int(logical_actions[i])
            a = max(0, min(3, a))
            phase_id = meta.logical_to_engine_phase.get(a, 1)
            self.engine.set_tl_phase(meta.inter_id, int(phase_id))

        for _ in range(self.action_interval - transition_steps):
            self.engine.next_step()

        self._phase_elapsed += self.action_interval
        switched = logical_actions != self._current_logical_actions
        self._phase_elapsed[switched] = self.action_interval
        self._current_logical_actions = logical_actions.copy()
        self._last_logical_actions = logical_actions.copy()

        self._step_count += 1
        next_obs = self._obs()
        rewards = self._reward()
        done = self._step_count >= self.max_steps
        running_vehicle_count = int(self.engine.get_vehicle_count())
        pending_vehicle_count = int(self._pending_vehicle_count())
        finished_vehicle_count = max(
            0,
            self.total_vehicle_count - running_vehicle_count - pending_vehicle_count,
        )
        info = {
            "avg_travel_time": float(self.engine.get_average_travel_time()),
            "throughput": int(finished_vehicle_count),
            "running_vehicle_count": running_vehicle_count,
            "pending_vehicle_count": pending_vehicle_count,
            "total_vehicle_count": int(self.total_vehicle_count),
        }
        return next_obs, rewards, done, info

    def _accepted_actions(self, requested_actions: np.ndarray) -> np.ndarray:
        requested_actions = np.asarray(requested_actions, dtype=np.int64)
        requested_actions = np.clip(requested_actions, 0, self.action_dim - 1)
        can_switch = self._phase_elapsed >= self.min_action_time
        accepted = self._current_logical_actions.copy()
        accepted[can_switch] = requested_actions[can_switch]
        return accepted

    def get_neighbor_indices(self) -> List[List[int]]:
        return [m.neighbors for m in self.metas]

    def get_phase_lane_mask(self) -> np.ndarray:
        return self._phase_lane_mask.copy()
