"""Unit tests for Phase I and Phase J (Real course graph and prerequisite planner)."""

import pytest
from pathlib import Path

from skillgraphlm.improve.real_course_graph import (
    CourseKnowledgeGraph,
    CourseNode,
    load_catalog_and_build_graph,
)
from skillgraphlm.improve.prereq_learning_path import (
    StudentProfile,
    FlatSkillOverlapRecommender,
    GreedySkillGapRecommender,
    GreedyFilteredRecommender,
    PrerequisiteLearningPathPlanner,
    evaluate_recommendations,
)


@pytest.fixture
def sample_graph():
    kg = CourseKnowledgeGraph()
    # Chain: A -> B -> C
    kg.add_course(CourseNode(course_id="C101", title="Intro", level="beg", provider="SFSU", teaches_skills=["Python", "Syntax"]))
    kg.add_course(CourseNode(course_id="C215", title="OOP", level="beg", provider="SFSU", teaches_skills=["OOP", "Java"], prereq_courses=["C101"]))
    kg.add_course(CourseNode(course_id="C220", title="DS", level="int", provider="SFSU", teaches_skills=["Data Structures"], prereq_courses=["C215"]))
    kg.add_course(CourseNode(course_id="C413", title="SWE", level="adv", provider="SFSU", teaches_skills=["Design Patterns", "APIs"], prereq_courses=["C220"]))
    kg.build_prerequisite_edges()
    return kg


def test_graph_cycle_detection(sample_graph):
    cycles = sample_graph.detect_cycles()
    assert len(cycles) == 0


def test_prerequisite_depth_and_unlocks(sample_graph):
    # Depth
    assert sample_graph.compute_prerequisite_depth("C101") == 0
    assert sample_graph.compute_prerequisite_depth("C215") == 1
    assert sample_graph.compute_prerequisite_depth("C220") == 2
    assert sample_graph.compute_prerequisite_depth("C413") == 3

    # Unlocks
    assert sample_graph.compute_unlock_count("C101") == 3
    assert sample_graph.compute_unlock_count("C413") == 0


def test_feasibility_logic(sample_graph):
    assert sample_graph.is_feasible("C101", set()) is True
    assert sample_graph.is_feasible("C215", set()) is False
    assert sample_graph.is_feasible("C215", {"C101"}) is True
    assert sample_graph.is_feasible("C413", {"C101", "C215"}) is False
    assert sample_graph.is_feasible("C413", {"C101", "C215", "C220"}) is True


def test_shortest_prerequisite_path(sample_graph):
    path = sample_graph.find_shortest_prerequisite_path("C413", set())
    assert path == ["C101", "C215", "C220", "C413"]


def test_learning_path_planner_zero_violations(sample_graph):
    planner = PrerequisiteLearningPathPlanner(sample_graph)
    student = StudentProfile(
        student_id="test_01",
        target_role="Software Engineer",
        target_skills=["Design Patterns", "APIs"],
        mastered_skills=[],
        completed_courses=[]
    )
    rec = planner.recommend(student, top_k=5)
    eval_res = evaluate_recommendations(sample_graph, student, "planner", rec)

    assert eval_res.prerequisite_violations == 0
    assert eval_res.sequence_validity == 1.0
    assert "C413" in rec
    assert rec.index("C101") < rec.index("C215") < rec.index("C220") < rec.index("C413")
