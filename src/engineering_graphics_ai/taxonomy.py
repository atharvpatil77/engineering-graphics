"""Curriculum-aligned taxonomy for ES-BTM101 — Engineering Graphics.

This module defines classification metadata only. It does not implement model,
retrieval, CAD, AR, or multimodal functionality.
"""

from dataclasses import asdict, dataclass
from enum import Enum

COURSE_ID = "ES-BTM101"
COURSE_NAME = "Engineering Graphics"


class QuestionType(str, Enum):
    DEFINITION = "definition"
    CONCEPTUAL = "conceptual"
    COMPARISON = "comparison"
    PROCEDURAL = "procedural"
    PROBLEM_SOLVING = "problem_solving"
    NUMERICAL = "numerical"
    APPLICATION = "application"
    ERROR_DIAGNOSIS = "error_diagnosis"
    VIVA = "viva"
    EXAM = "exam"
    DRAWING_INTERPRETATION = "drawing_interpretation"
    IMAGE_BASED = "image_based"
    CAD_WORKFLOW = "cad_workflow"
    AR_VISUALIZATION = "ar_visualization"


class Difficulty(str, Enum):
    """Question complexity, not subject importance."""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class CrossModuleCapability(str, Enum):
    PROBLEM_SOLVING = "problem_solving"
    CONSTRUCTION = "construction"
    DRAWING_INTERPRETATION = "drawing_interpretation"
    VISUAL_REASONING = "visual_reasoning"
    CAD = "cad"
    AUGMENTED_REALITY = "augmented_reality"


class KnowledgeClassification(str, Enum):
    CORE_KNOWLEDGE = "core_knowledge"
    PROCEDURE = "procedure"
    WORKED_EXAMPLE = "worked_example"
    STANDARD = "standard"
    COMMON_MISTAKE = "common_mistake"
    TERMINOLOGY = "terminology"
    FORMULA = "formula"
    REFERENCE = "reference"


class ResponseBehavior(str, Enum):
    TEACHING_EXPLANATION = "teaching_explanation"
    CONCISE_DEFINITION = "concise_definition"
    COMPARISON = "comparison"
    STEP_BY_STEP_SOLUTION = "step_by_step_solution"
    VIVA_RESPONSE = "viva_response"
    EXAM_ANSWER = "exam_answer"
    DETAILED_LEARNING_RESPONSE = "detailed_learning_response"


class VisualReasoningCapability(str, Enum):
    READ_ORTHOGRAPHIC_VIEWS = "read_orthographic_views"
    INTERPRET_SECTIONAL_VIEWS = "interpret_sectional_views"
    IDENTIFY_MISSING_VIEWS = "identify_missing_views"
    UNDERSTAND_ISOMETRIC_DRAWINGS = "understand_isometric_drawings"
    IDENTIFY_GEOMETRIC_FEATURES = "identify_geometric_features"
    ANALYZE_STUDENT_DRAWINGS = "analyze_student_drawings"


class CadCapability(str, Enum):
    CAD_CONSTRUCTION_WORKFLOW = "cad_construction_workflow"
    ORTHOGRAPHIC_CAD_VIEWS = "orthographic_cad_views"
    ISOMETRIC_CAD_VIEWS = "isometric_cad_views"
    ENGINEERING_DRAWING_CREATION = "engineering_drawing_creation"
    CAD_BASED_VISUALIZATION = "cad_based_visualization"


class ArCapability(str, Enum):
    PART_REPRESENTATION = "part_representation"
    PROJECTION_MODEL_VISUALIZATION = "projection_model_visualization"
    EDUCATIONAL_AR_WORKFLOWS = "educational_ar_workflows"


@dataclass(frozen=True)
class LearningObjective:
    id: str
    description: str
    official_course_objective: bool


@dataclass(frozen=True)
class Subtopic:
    id: str
    name: str
    description: str


@dataclass(frozen=True)
class Topic:
    id: str
    module_id: str
    name: str
    description: str
    subtopics: tuple[Subtopic, ...]


@dataclass(frozen=True)
class Module:
    id: str
    number: int
    name: str
    description: str
    topics: tuple[Topic, ...]
    learning_objectives: tuple[str, ...]
    supported_question_types: tuple[QuestionType, ...]
    capabilities: tuple[CrossModuleCapability, ...]


ALL_QUESTION_TYPES = tuple(QuestionType)
CORE_CAPABILITIES = tuple(CrossModuleCapability)
COURSE_LEARNING_OBJECTIVES = (
    LearningObjective("LO1", "Understand fundamental principles of solid geometry.", True),
    LearningObjective("LO2", "Understand projections of 2D and 3D objects.", True),
    LearningObjective("LO3", "Solve Engineering Graphics problems.", True),
    LearningObjective("LO4", "Read, interpret, and visualize Engineering Drawings.", True),
    LearningObjective("LO5", "Construct engineering curves, orthographic projections, isometric drawings, and sectional views.", True),
    LearningObjective("LO6", "Interpret points, lines, planes, and solids using projection techniques.", True),
    LearningObjective("LO7", "Use CAD as an Engineering Graphics tool.", True),
    LearningObjective("LO8", "Understand and use CAD and AR as digital visualization tools.", True),
)


def _subtopics(topic_id: str, *names: str) -> tuple[Subtopic, ...]:
    return tuple(Subtopic(f"{topic_id}-S{number:02d}", name, name) for number, name in enumerate(names, 1))


def _topic(module_id: str, number: int, name: str, *subtopics: str) -> Topic:
    topic_id = f"{module_id}-T{number:02d}"
    return Topic(topic_id, module_id, name, name, _subtopics(topic_id, *subtopics))


MODULES = (
    Module("M1", 1, "Lines, Lettering, Dimensioning, Scales and Engineering Curves", "Foundational drawing conventions, scales, and prescribed engineering curves.", (
        _topic("M1", 1, "Lines", "Line types"),
        _topic("M1", 2, "Lettering", "Lettering conventions"),
        _topic("M1", 3, "Dimensioning", "Dimensioning principles"),
        _topic("M1", 4, "Scales", "Scales"),
        _topic("M1", 5, "Conic Curves", "Parabola", "Ellipse", "Hyperbola"),
        _topic("M1", 6, "Involutes", "Involutes"),
        _topic("M1", 7, "Cycloidal Curves", "Cycloid", "Epicycloid", "Hypocycloid"),
        _topic("M1", 8, "Helix", "Helix"),
    ), ("LO3", "LO5"), ALL_QUESTION_TYPES, (CrossModuleCapability.CONSTRUCTION, CrossModuleCapability.PROBLEM_SOLVING, CrossModuleCapability.CAD)),
    Module("M2", 2, "Projection of Points and Lines", "Projection methods for points and lines relative to reference planes.", (
        _topic("M2", 1, "Projection of Points", "Projection of points"),
        _topic("M2", 2, "Projection of Lines", "Projection of lines"),
        _topic("M2", 3, "Lines Inclined to Both Reference Planes", "Lines inclined to both reference planes"),
        _topic("M2", 4, "Traces of Lines", "Traces of lines"),
    ), ("LO2", "LO3", "LO6"), ALL_QUESTION_TYPES, (CrossModuleCapability.CONSTRUCTION, CrossModuleCapability.PROBLEM_SOLVING, CrossModuleCapability.VISUAL_REASONING, CrossModuleCapability.CAD)),
    Module("M3", 3, "Projection of Planes", "Projection of planes and planes inclined to reference planes.", (
        _topic("M3", 1, "Projection of Planes", "Projection of planes"),
        _topic("M3", 2, "Planes Inclined to Reference Planes", "Planes inclined to reference planes"),
    ), ("LO2", "LO3", "LO6"), ALL_QUESTION_TYPES, (CrossModuleCapability.CONSTRUCTION, CrossModuleCapability.PROBLEM_SOLVING, CrossModuleCapability.VISUAL_REASONING, CrossModuleCapability.CAD)),
    Module("M4", 4, "Projection of Regular Solids", "Projection of regular solids, including solids inclined to reference planes.", (
        _topic("M4", 1, "Regular Polyhedrons", "Regular polyhedrons", "Tetrahedron"),
        _topic("M4", 2, "Prisms", "Prisms"),
        _topic("M4", 3, "Pyramids", "Pyramids"),
        _topic("M4", 4, "Cylinders", "Cylinders"),
        _topic("M4", 5, "Cones", "Cones"),
        _topic("M4", 6, "Solids Inclined to Both Reference Planes", "Solids inclined to both reference planes"),
    ), ("LO1", "LO2", "LO3", "LO6"), ALL_QUESTION_TYPES, (CrossModuleCapability.CONSTRUCTION, CrossModuleCapability.PROBLEM_SOLVING, CrossModuleCapability.VISUAL_REASONING, CrossModuleCapability.CAD, CrossModuleCapability.AUGMENTED_REALITY)),
    Module("M5", 5, "Advanced Engineering Graphics", "Orthographic and isometric projection methods and typical practical problems.", (
        _topic("M5", 1, "Orthographic Projections", "Orthographic projections"),
        _topic("M5", 2, "Sectional Orthographic Views", "Sectional orthographic views"),
        _topic("M5", 3, "Missing Views", "Missing views"),
        _topic("M5", 4, "Isometric Projections", "Natural scale", "Four-centre method", "Method of points"),
        _topic("M5", 5, "Typical Practical Problems", "Typical practical problems"),
    ), ("LO2", "LO3", "LO4", "LO5", "LO7", "LO8"), ALL_QUESTION_TYPES, CORE_CAPABILITIES),
)


def get_module(module_id: str) -> Module | None:
    return next((module for module in MODULES if module.id == module_id), None)


def get_topic(topic_id: str) -> Topic | None:
    return next((topic for module in MODULES for topic in module.topics if topic.id == topic_id), None)


def get_subtopic(subtopic_id: str) -> Subtopic | None:
    return next((subtopic for module in MODULES for topic in module.topics for subtopic in topic.subtopics if subtopic.id == subtopic_id), None)


def valid_topics() -> set[str]:
    return {topic.name for module in MODULES for topic in module.topics}


def get_taxonomy() -> dict[str, object]:
    """Return a machine-readable taxonomy snapshot for future tooling."""
    return {
        "course": {"id": COURSE_ID, "name": COURSE_NAME},
        "modules": [asdict(module) for module in MODULES],
        "learning_objectives": [asdict(objective) for objective in COURSE_LEARNING_OBJECTIVES],
        "cross_module_capabilities": [item.value for item in CrossModuleCapability],
        "question_types": [item.value for item in QuestionType],
        "difficulty_levels": {
            "easy": "Single concept, direct identification, or basic recall.",
            "medium": "Multiple concepts, procedural construction, or moderate projection reasoning.",
            "hard": "Multi-step projection, spatial, interpretive, or combined-concept work.",
        },
        "knowledge_classifications": [item.value for item in KnowledgeClassification],
        "response_behaviors": [item.value for item in ResponseBehavior],
        "future_visual_reasoning": [item.value for item in VisualReasoningCapability],
        "future_cad": [item.value for item in CadCapability],
        "future_augmented_reality": [item.value for item in ArCapability],
    }
