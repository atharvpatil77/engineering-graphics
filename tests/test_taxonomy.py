from engineering_graphics_ai.taxonomy import (
    CrossModuleCapability,
    Difficulty,
    MODULES,
    QuestionType,
    get_subtopic,
    get_taxonomy,
    get_topic,
)


def test_taxonomy_has_the_five_course_modules() -> None:
    assert [module.id for module in MODULES] == ["M1", "M2", "M3", "M4", "M5"]


def test_taxonomy_identifiers_are_unique_and_linked() -> None:
    module_ids = [module.id for module in MODULES]
    topics = [topic for module in MODULES for topic in module.topics]
    subtopics = [subtopic for topic in topics for subtopic in topic.subtopics]

    assert len(module_ids) == len(set(module_ids))
    assert len([topic.id for topic in topics]) == len({topic.id for topic in topics})
    assert len([subtopic.id for subtopic in subtopics]) == len({subtopic.id for subtopic in subtopics})
    assert all(topic.module_id in module_ids for topic in topics)
    assert all(get_topic(subtopic.id.rsplit("-S", 1)[0]) is not None for subtopic in subtopics)
    assert all(get_subtopic(subtopic.id) == subtopic for subtopic in subtopics)


def test_public_taxonomy_contract_includes_required_labels() -> None:
    exported = get_taxonomy()
    assert {"definition", "problem_solving", "cad_workflow", "ar_visualization"} <= set(exported["question_types"])
    assert {"easy", "medium", "hard"} == set(exported["difficulty_levels"])
    assert {item.value for item in CrossModuleCapability} <= set(exported["cross_module_capabilities"])
    assert {item.value for item in Difficulty} == {"easy", "medium", "hard"}
    assert QuestionType.PROBLEM_SOLVING.value == "problem_solving"
