"""Phase I (SkillGraphLM): Real course knowledge graph builder and validation engine.

Replaces graph theater with a validated, DAG-checked knowledge graph over real university
courses (SFSU CS catalog and comprehensive course offerings).
Models explicit courses, prerequisite chains, and logical prerequisite groups (AND/OR).

Author: Coordinator
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("real_course_graph")


@dataclass
class CourseNode:
    course_id: str
    title: str
    level: str
    provider: str
    teaches_skills: List[str] = field(default_factory=list)
    learning_outcomes: List[str] = field(default_factory=list)
    prereq_courses: List[str] = field(default_factory=list)
    prereq_groups: List[List[str]] = field(default_factory=list)  # Disjunctive Normal Form: (A and B) or (C and D)
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str  # PREREQUISITE_OF, TEACHES, REQUIRES_SKILL, UNLOCKS
    properties: Dict[str, Any] = field(default_factory=dict)


class CourseKnowledgeGraph:
    """Validated directed graph representing course prerequisites, skill delivery, and unlocking paths."""

    def __init__(self) -> None:
        self.courses: Dict[str, CourseNode] = {}
        self.skills: Set[str] = set()
        self.edges: List[GraphEdge] = []
        self._adj_prereq: Dict[str, Set[str]] = {}  # course -> courses that REQUIRE it (downstream)
        self._adj_dep: Dict[str, Set[str]] = {}     # course -> courses it REQUIRES (upstream)

    def add_course(self, course: CourseNode) -> None:
        self.courses[course.course_id] = course
        if course.course_id not in self._adj_prereq:
            self._adj_prereq[course.course_id] = set()
        if course.course_id not in self._adj_dep:
            self._adj_dep[course.course_id] = set()

        for s in course.teaches_skills:
            self.skills.add(s)
            self.edges.append(GraphEdge(
                source=course.course_id,
                target=s,
                edge_type="TEACHES",
                properties={"confidence": 1.0, "source": "catalog_learning_outcomes"}
            ))

    def build_prerequisite_edges(self) -> None:
        """Constructs prerequisite dependencies and validates connectivity."""
        for cid, course in self.courses.items():
            direct_prereqs = set(course.prereq_courses)
            # If explicit groups exist, flatten for edge tracking
            for grp in course.prereq_groups:
                for p in grp:
                    direct_prereqs.add(p)

            for p in direct_prereqs:
                if p in self.courses:
                    self._adj_dep[cid].add(p)
                    if p not in self._adj_prereq:
                        self._adj_prereq[p] = set()
                    self._adj_prereq[p].add(cid)
                    self.edges.append(GraphEdge(
                        source=p,
                        target=cid,
                        edge_type="PREREQUISITE_OF",
                        properties={"mandatory": True}
                    ))

    def detect_cycles(self) -> List[List[str]]:
        """Tarjan/DFS cycle detection in course dependency graph."""
        visited: Dict[str, int] = {}  # 0: unvisited, 1: visiting, 2: visited
        cycles: List[List[str]] = []

        def dfs(node: str, path: List[str]):
            visited[node] = 1
            path.append(node)
            for dep in self._adj_dep.get(node, set()):
                if visited.get(dep, 0) == 1:
                    cycle_start = path.index(dep)
                    cycles.append(path[cycle_start:] + [dep])
                elif visited.get(dep, 0) == 0:
                    dfs(dep, path)
            path.pop()
            visited[node] = 2

        for cid in self.courses:
            if visited.get(cid, 0) == 0:
                dfs(cid, [])
        return cycles

    def compute_prerequisite_depth(self, course_id: str) -> int:
        """Calculates maximum prerequisite chain depth to reach this course."""
        memo: Dict[str, int] = {}

        def get_depth(node: str) -> int:
            if node in memo:
                return memo[node]
            deps = self._adj_dep.get(node, set())
            if not deps:
                memo[node] = 0
                return 0
            d = 1 + max(get_depth(p) for p in deps)
            memo[node] = d
            return d

        return get_depth(course_id) if course_id in self.courses else 0

    def compute_unlock_count(self, course_id: str) -> int:
        """Counts total unique downstream courses transitively unlocked by completing this course."""
        visited: Set[str] = set()

        def dfs(node: str):
            for child in self._adj_prereq.get(node, set()):
                if child not in visited:
                    visited.add(child)
                    dfs(child)

        dfs(course_id)
        return len(visited)

    def is_feasible(self, course_id: str, completed_courses: Set[str]) -> bool:
        """Checks if a course can be taken given a student's completed courses.
        Supports both direct prerequisites and disjunctive groups (OR conditions).
        """
        if course_id not in self.courses:
            return False
        course = self.courses[course_id]

        # If disjunctive groups are specified: at least one alternative group must be satisfied
        if course.prereq_groups:
            satisfied_any = False
            for grp in course.prereq_groups:
                if all(req in completed_courses for req in grp):
                    satisfied_any = True
                    break
            if not satisfied_any:
                return False

        # Check standard prerequisite list (AND condition)
        for req in course.prereq_courses:
            # If requirement is an internal alternative like 'CSC 210 or CSC 215'
            if " or " in req.lower():
                options = [opt.strip() for opt in req.split(" or ")]
                if not any(opt in completed_courses for opt in options):
                    return False
            elif req in self.courses and req not in completed_courses:
                return False

        return True

    def find_shortest_prerequisite_path(self, target_course: str, current_completed: Set[str]) -> List[str]:
        """Finds the topological sequence of prerequisite courses required to unlock target_course."""
        if target_course not in self.courses:
            return []
        if self.is_feasible(target_course, current_completed):
            return [target_course]

        needed: Set[str] = set()
        queue = [target_course]
        while queue:
            curr = queue.pop(0)
            for dep in self._adj_dep.get(curr, set()):
                if dep not in current_completed and dep not in needed:
                    needed.add(dep)
                    queue.append(dep)

        # Topologically sort the needed courses
        in_degree = {c: 0 for c in needed}
        for c in needed:
            for dep in self._adj_dep.get(c, set()):
                if dep in needed:
                    in_degree[c] += 1

        ready = [c for c, deg in in_degree.items() if deg == 0]
        sequence: List[str] = []

        while ready:
            curr = ready.pop(0)
            sequence.append(curr)
            for downstream in self._adj_prereq.get(curr, set()):
                if downstream in in_degree:
                    in_degree[downstream] -= 1
                    if in_degree[downstream] == 0:
                        ready.append(downstream)

        sequence.append(target_course)
        return sequence

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Calculates structural statistics for the knowledge graph."""
        depths = {cid: self.compute_prerequisite_depth(cid) for cid in self.courses}
        unlocks = {cid: self.compute_unlock_count(cid) for cid in self.courses}
        max_depth = max(depths.values()) if depths else 0
        mean_depth = sum(depths.values()) / len(depths) if depths else 0.0

        return {
            "num_courses": len(self.courses),
            "num_unique_skills": len(self.skills),
            "num_edges": len(self.edges),
            "prerequisite_depth_max": max_depth,
            "prerequisite_depth_mean": round(mean_depth, 3),
            "top_gateway_courses": sorted(unlocks.items(), key=lambda x: x[1], reverse=True)[:5],
            "deepest_courses": sorted(depths.items(), key=lambda x: x[1], reverse=True)[:5]
        }


def load_catalog_and_build_graph(catalog_path: Path) -> CourseKnowledgeGraph:
    """Parses catalog JSONL file and builds a validated CourseKnowledgeGraph."""
    kg = CourseKnowledgeGraph()
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

    with catalog_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            cid = d["course_id"]
            title = d.get("title", "")
            skills = d.get("teaches_skills", [])
            outcomes = d.get("learning_outcomes", [])
            meta = d.get("metadata", {})
            prereqs = meta.get("prereq_courses", d.get("prerequisites", []))

            # Detect OR alternatives in metadata prereqs
            groups = []
            clean_prereqs = []
            for p in prereqs:
                if isinstance(p, list):
                    groups.append(p)
                elif " or " in p.lower():
                    groups.append([opt.strip() for opt in p.split(" or ")])
                else:
                    clean_prereqs.append(p)

            course = CourseNode(
                course_id=cid,
                title=title,
                level=d.get("level", "intermediate"),
                provider=d.get("provider", "SFSU"),
                teaches_skills=skills,
                learning_outcomes=outcomes,
                prereq_courses=clean_prereqs,
                prereq_groups=groups,
                description=d.get("description", ""),
                metadata=meta
            )
            kg.add_course(course)

    kg.build_prerequisite_edges()
    return kg


def export_graph_artifacts(kg: CourseKnowledgeGraph, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = kg.get_summary_metrics()

    # Verify DAG validity
    cycles = kg.detect_cycles()
    summary["has_cycles"] = len(cycles) > 0
    summary["cycles"] = cycles

    # Write summary
    summary_path = out_dir / "graph_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write nodes
    nodes_path = out_dir / "graph_nodes.json"
    with nodes_path.open("w", encoding="utf-8") as f:
        nodes_dict = {cid: asdict(node) for cid, node in kg.courses.items()}
        json.dump(nodes_dict, f, indent=2)

    # Write edges
    edges_path = out_dir / "graph_edges.json"
    with edges_path.open("w", encoding="utf-8") as f:
        edges_list = [asdict(e) for e in kg.edges]
        json.dump(edges_list, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Build and evaluate real course knowledge graph.")
    parser.add_argument("--catalog", type=str, default="/home/923873155/Sem 4 Research/SkillLLM_v2_stage2/inputs/courses/sfsu_catalog.jsonl")
    parser.add_argument("--out-dir", type=str, default="reports/skillgraphlm/improvements/I_real_graph")
    args = parser.parse_args()

    kg = load_catalog_and_build_graph(Path(args.catalog))
    summary = export_graph_artifacts(kg, Path(args.out_dir))
    print(f"Graph built successfully: {summary['num_courses']} courses, {summary['num_edges']} edges.")
    print(f"Max prerequisite depth: {summary['prerequisite_depth_max']}, Cycles detected: {summary['has_cycles']}")


if __name__ == "__main__":
    main()
