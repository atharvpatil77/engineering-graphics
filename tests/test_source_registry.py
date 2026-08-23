from pathlib import Path

from engineering_graphics_ai.ingestion.source_registry import (
    Priority,
    SourceType,
    UsageStatus,
    WorkflowStatus,
    load_source_registry,
    validate_collected_files,
)


REGISTRY_PATH = Path(__file__).parents[1] / "data" / "raw" / "source_registry.json"


def test_source_registry_validates_and_has_unique_ids() -> None:
    registry = load_source_registry(REGISTRY_PATH)
    assert [source.source_id for source in registry.sources] == [
        "S1", "S2", "S3", "S4", "S5", "S3-A", "S3-B", "S3-C", "S4-A", "S4-B", "S5-A", "S6", "S7-A", "S7-B"
    ]
    assert len({source.source_id for source in registry.sources}) == len(registry.sources)


def test_sources_use_valid_registry_contracts_and_taxonomy_references() -> None:
    registry = load_source_registry(REGISTRY_PATH)
    for source in registry.sources:
        assert isinstance(source.source_type, SourceType)
        assert isinstance(source.status, UsageStatus)
        assert isinstance(source.license_or_usage_status, UsageStatus)
        assert isinstance(source.workflow_status, WorkflowStatus)
        assert isinstance(source.priority, Priority)
        assert source.title and source.provider and source.description
        assert all(module_id in {"M1", "M2", "M3", "M4", "M5"} for module_id in source.curriculum_alignment.module_ids)


def test_unverified_sources_are_not_claimed_freely_reusable() -> None:
    registry = load_source_registry(REGISTRY_PATH)
    assert all(
        not any((source.allowed_for_ingestion, source.allowed_for_training, source.allowed_for_evaluation, source.allowed_for_derivative_content))
        for source in registry.sources
        if source.license_or_usage_status is not UsageStatus.LICENSE_VERIFIED and source.source_id != "S3-B"
    )
    prototype_source = next(source for source in registry.sources if source.source_id == "S3-B")
    assert prototype_source.allowed_for_ingestion
    assert not any((prototype_source.allowed_for_training, prototype_source.allowed_for_evaluation, prototype_source.allowed_for_derivative_content))
    libretexts = next(source for source in registry.sources if source.source_id == "S5-A")
    assert libretexts.license_or_usage_status is UsageStatus.LICENSE_VERIFIED
    assert libretexts.allowed_for_derivative_content


def test_collection_metadata_matches_actual_files() -> None:
    registry = load_source_registry(REGISTRY_PATH)
    project_root = Path(__file__).parents[1]
    validate_collected_files(registry, project_root)
    collected = {source.source_id: source for source in registry.sources if source.collected}
    assert set(collected) == {"S1", "S3-B", "S4-B", "S5-A", "S6"}
    assert len(collected["S3-B"].collections) == 10
    assert all(source.collection is not None or source.collections for source in collected.values())
