import dataclasses
import re
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import ray
from ray.util.placement_group import PlacementGroup

from roll.platforms import current_platform
from roll.utils.ray_utils import get_visible_gpus, get_node_rank

_NODE_IP_KEY_RE = re.compile(r"node:(?!__internal_head__\b)[^\s'\",;\]}]+")


def _sanitize_resource_key(key: str) -> str:
    if key.startswith("node:") and key != "node:__internal_head__":
        return "node:<redacted>"
    return _NODE_IP_KEY_RE.sub("node:<redacted>", key)


def _node_pin_resource_key(node: Dict) -> str:
    resources = node.get("Resources", {})
    if "node:__internal_head__" in resources:
        return "node:__internal_head__"
    node_ip_keys = sorted(
        key for key in resources if key.startswith("node:") and key != "node:__internal_head__"
    )
    if not node_ip_keys:
        sanitized_keys = sorted(_sanitize_resource_key(k) for k in resources)
        raise RuntimeError(
            f"strict_node_placement=True could not find a 'node:<ip>' pinning resource "
            f"for Ray node {node.get('NodeID')!r}; available keys: {sanitized_keys}."
        )
    if len(node_ip_keys) > 1:
        node_addr = node.get("NodeManagerAddress")
        exact_key = f"node:{node_addr}" if node_addr else None
        if exact_key in node_ip_keys:
            return exact_key
    return node_ip_keys[0]


class ResourceManager:
    def __init__(
        self,
        num_gpus_per_node,
        num_nodes,
        *,
        strict_node_placement: bool = False,
        expected_node_ids: Optional[List[str]] = None,
    ):
        """
            The ResourceManager centrally manages the required GPU/CPU resources,
            facilitating Ray to deploy Actors on specified GPU devices.
        """
        self.strict_node_placement = bool(strict_node_placement)
        self.node_rank_to_node_id: Dict[int, str] = {}

        available_resources = ray.available_resources()
        available_gpu = available_resources.get(current_platform.ray_device_key, 0)

        nodes_maybe_used = []
        ray_nodes = ray.nodes()
        for node in ray_nodes:
            if self.strict_node_placement and not node.get("Alive", True):
                continue
            resource = node["Resources"]
            node_gpu_num = int(resource.get(current_platform.ray_device_key, 0))
            if node_gpu_num >= num_gpus_per_node:
                nodes_maybe_used.append(node)

        if self.strict_node_placement:
            available_by_id = {n["NodeID"]: n for n in nodes_maybe_used}
            expected_order: Dict[str, int] = {}
            if expected_node_ids is not None:
                missing_ids = [nid for nid in expected_node_ids if nid not in available_by_id]
                if missing_ids:
                    raise RuntimeError(
                        f"strict_node_placement=True missing expected Ray node IDs: {missing_ids}."
                    )
                expected_order = {nid: idx for idx, nid in enumerate(expected_node_ids)}
            head_nodes = [
                n for n in nodes_maybe_used if "node:__internal_head__" in n.get("Resources", {})
            ]
            if len(head_nodes) != 1:
                raise RuntimeError(
                    f"strict_node_placement=True expected exactly 1 live head node with "
                    f"'node:__internal_head__' resource, found {len(head_nodes)}."
                )
            head_node = head_nodes[0]
            remaining_nodes = [n for n in nodes_maybe_used if n["NodeID"] != head_node["NodeID"]]
            if expected_node_ids is not None:
                remaining_nodes.sort(
                    key=lambda n: (
                        0 if n["NodeID"] in expected_order else 1,
                        expected_order.get(n["NodeID"], 0),
                        n["NodeID"],
                    )
                )
            else:
                remaining_nodes.sort(key=lambda n: n["NodeID"])
            nodes_maybe_used = [head_node, *remaining_nodes]
        else:
            nodes_maybe_used = sorted(nodes_maybe_used, key=lambda n: n["Resources"]["CPU"])

        ray_num_nodes = len(nodes_maybe_used)
        if num_nodes is None:
            num_nodes = ray_num_nodes

        assert num_nodes <= ray_num_nodes, (f"The Ray clusters(ray_num_nodes: {ray_num_nodes}) cannot meet the "
                                            f"required number of nodes (`num_nodes`{num_nodes}).")
        self.num_nodes = num_nodes
        self.gpu_per_node = num_gpus_per_node
        self.num_gpus = self.gpu_per_node * self.num_nodes

        if self.gpu_per_node > 0:
            assert self.num_gpus <= available_gpu, f"num_gpus {self.num_gpus} > available_gpu {available_gpu}"
            selected_nodes = nodes_maybe_used[: self.num_nodes]
            bundles = []
            for node in selected_nodes:
                node_cpu = int(node["Resources"]["CPU"])
                bundle = {current_platform.ray_device_key: self.gpu_per_node, "CPU": max(node_cpu / 2, 1)}
                if self.strict_node_placement:
                    bundle[_node_pin_resource_key(node)] = 0.001
                bundles.append(bundle)

            self.placement_groups = [ray.util.placement_group([bundle]) for bundle in bundles]
            ray.get([pg.ready() for pg in self.placement_groups])
            gpu_ranks = ray.get([
                get_visible_gpus.options(
                    placement_group=pg,
                    **(
                        {"num_gpus": self.gpu_per_node}
                        if current_platform.ray_device_key == "GPU"
                        else {"resources": {current_platform.ray_device_key: self.gpu_per_node}}
                    )
                ).remote(current_platform.device_control_env_var)
                for pg in self.placement_groups
            ])
            print(f"gpu ranks: {gpu_ranks}")
            self.node_ranks = ray.get(
                [get_node_rank.options(placement_group=pg).remote() for pg in self.placement_groups])
            if self.strict_node_placement:
                if len(self.node_ranks) != self.num_nodes or set(self.node_ranks) != set(range(self.num_nodes)):
                    raise RuntimeError(
                        f"strict_node_placement=True requires unique node_ranks covering "
                        f"0..{self.num_nodes - 1}, got {self.node_ranks}."
                    )
                if self.node_ranks[0] != 0:
                    raise RuntimeError(
                        f"strict_node_placement=True requires Ray head node "
                        f"({selected_nodes[0]['NodeID']!r}) to report node_rank=0, "
                        f"got node_ranks={self.node_ranks}."
                    )
            elif self.node_ranks.count(0) > 1:
                # NODE_RANK environment variable is not set in the cluster, so a default value is used for NODE_RANK.
                self.node_ranks = list(range(len(self.placement_groups)))

            self.gpu_ranks = [int(gpu_rank[0]) for gpu_rank in gpu_ranks]
            self.node2pg: Dict[int, PlacementGroup] = {}
            for node_rank, placement_group, node in zip(self.node_ranks, self.placement_groups, selected_nodes):
                self.node2pg[node_rank] = placement_group
                if self.strict_node_placement:
                    self.node_rank_to_node_id[node_rank] = node["NodeID"]
            print(f"node2pg: {self.node2pg}")
        else:
            assert self.num_nodes == 1
            node = nodes_maybe_used[0]
            node_cpu = int(node["Resources"]["CPU"])
            bundle = {"CPU": node_cpu}
            if self.strict_node_placement:
                bundle[_node_pin_resource_key(node)] = 0.001
            bundles = [bundle] * self.num_nodes
            self.placement_groups = [ray.util.placement_group([bundle]) for bundle in bundles]
            ray.get([pg.ready() for pg in self.placement_groups])
            self.node_ranks = [0]
            self.node2pg: Dict[int, PlacementGroup] = {}
            for node_rank, placement_group in zip(self.node_ranks, self.placement_groups):
                self.node2pg[node_rank] = placement_group
                if self.strict_node_placement:
                    self.node_rank_to_node_id[node_rank] = node["NodeID"]

    def nodes_placement_group(self, node_rank) -> PlacementGroup:
        """
        mesh table是 m×n，获取第node_rank nodel上gpu_rank的PlacementGroup，用于把ray.Actor部署到指定的GPU上
        """
        return self.node2pg[node_rank]

    def destroy_placement_group(self):
        [ray.util.remove_placement_group(pg) for pg in self.placement_groups]

    def allocate_placement_group(self, world_size, device_mapping: List[int] = None) -> List[List[Dict]]:
        """
            Allocate resources according to device_mapping (numbered by GPU RANK)
            - GPUs: Specify required GPU indices via device_mapping
            - CPUs: Specify via world_size

            Return Type: List[List[Dict]]
              Dict Keys:
                - node_rank
                - gpu_rank
                - placement_group
              List[Dict]: Represents GPUs allocated to a worker and access to placement groups
              Example: If num_gpus_per_worker=8, then len(List[Dict])=8

            A Worker is defined as a group of resource owners (can span multiple machines) that can independently use allocated resources to execute computation operations.
        """
        allocated_pg = []
        ray_address = f"{ray.get_runtime_context().gcs_address}"
        strict_node_placement = getattr(self, "strict_node_placement", False)
        node_rank_to_node_id = getattr(self, "node_rank_to_node_id", {})
        if device_mapping:
            num_gpus_per_worker = len(device_mapping) // world_size
            grouped_ranks = [
                list(device_mapping[i : i + num_gpus_per_worker])
                for i in range(0, len(device_mapping), num_gpus_per_worker)
            ]
            for group in grouped_ranks:
                pg_list = []
                for rank in group:
                    node_rank = rank // self.gpu_per_node
                    gpu_rank = rank % self.gpu_per_node

                    assert node_rank < self.num_nodes, (f"device_mapping used gpus are more than "
                                                        f"num_nodes×num_gpus_per_node={self.num_nodes}×{self.gpu_per_node}")

                    pg = self.nodes_placement_group(node_rank)
                    entry = dict(node_rank=node_rank, gpu_rank=gpu_rank, placement_group=pg, ray_address=ray_address)
                    if strict_node_placement:
                        entry["node_id"] = node_rank_to_node_id.get(node_rank)
                    pg_list.append(entry)
                allocated_pg.append(pg_list)
        else:
            # Try to spread the CPU workers across various nodes to avoid the out-of-memory (OOM) situation caused
            # by the concentration of CPU workers in one place and the resulting peak memory usage.
            for rank in range(world_size):
                node_rank = rank % self.num_nodes
                entry = dict(
                    node_rank=node_rank,
                    gpu_rank=None,
                    placement_group=self.nodes_placement_group(node_rank),
                    ray_address=ray_address,
                )
                if strict_node_placement:
                    entry["node_id"] = node_rank_to_node_id.get(node_rank)
                allocated_pg.append([entry])

        assert len(allocated_pg) == world_size

        return allocated_pg
