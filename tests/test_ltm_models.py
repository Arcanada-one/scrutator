"""Tests for LTM pydantic models."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from scrutator.ltm.models import (
    Entity,
    EntityEdge,
    EntityEvent,
    EventType,
    FactType,
    IngestRequest,
    IngestResponse,
    JobStatus,
    LtmJob,
    MetaFact,
    RecallRequest,
    RecallResponse,
    RecallResult,
    ReflectRequest,
    ReflectResponse,
    ReflectRunSummary,
    StructuredGraph,
)


class TestIngestRequest:
    def test_valid_request(self):
        req = IngestRequest(content="Hello world", source_path="test.md")
        assert req.namespace == "arcanada"
        assert req.project is None

    def test_empty_content_rejected(self):
        with pytest.raises(ValidationError, match="content must not be empty"):
            IngestRequest(content="  ", source_path="test.md")

    def test_empty_source_path_rejected(self):
        with pytest.raises(ValidationError, match="source_path must not be empty"):
            IngestRequest(content="text", source_path="")

    def test_content_max_length(self):
        long = "x" * 500_001
        with pytest.raises(ValidationError, match="exceeds"):
            IngestRequest(content=long, source_path="test.md")

    def test_custom_namespace(self):
        req = IngestRequest(content="text", source_path="p.md", namespace="custom", project="proj")
        assert req.namespace == "custom"
        assert req.project == "proj"

    def test_structured_graph_is_optional(self):
        req = IngestRequest(content="text", source_path="p.md")
        assert req.structured_graph is None

    def test_misspelled_structured_graph_field_is_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            IngestRequest(
                content="text",
                source_path="p.md",
                structured_grah={
                    "schema_version": 1,
                    "content_hash": "a" * 64,
                    "entities": [],
                    "edges": [],
                },
            )


class TestStructuredGraph:
    @staticmethod
    def _payload(**overrides):
        payload = {
            "schema_version": 1,
            "content_hash": "a" * 64,
            "entities": [
                {"name": "MUN:task-1", "entity_type": "task", "properties": {}},
                {"name": "MUN-PROJECT:project-1", "entity_type": "project", "properties": {}},
            ],
            "edges": [
                {
                    "source": "MUN:task-1",
                    "target": "MUN-PROJECT:project-1",
                    "relation": "belongs-to-project",
                }
            ],
        }
        payload.update(overrides)
        return payload

    def test_accepts_schema_version_one_and_defaults_edge_weight(self):
        graph = StructuredGraph.model_validate(self._payload())
        assert graph.schema_version == 1
        assert graph.edges[0].weight == 1.0

    @pytest.mark.parametrize("schema_version", [0, 2])
    def test_rejects_other_schema_versions(self, schema_version):
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(schema_version=schema_version))

    @pytest.mark.parametrize("content_hash", ["a" * 63, "a" * 65, "A" * 64, "g" * 64])
    def test_rejects_noncanonical_content_hash(self, content_hash):
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(content_hash=content_hash))

    def test_rejects_duplicate_entity_names(self):
        entity = {"name": "MUN:task-1", "entity_type": "task", "properties": {}}
        with pytest.raises(ValidationError, match="entity names must be unique"):
            StructuredGraph.model_validate(self._payload(entities=[entity, entity]))

    @pytest.mark.parametrize("endpoint", ["source", "target"])
    def test_rejects_unresolved_edge_endpoint(self, endpoint):
        edge = self._payload()["edges"][0] | {endpoint: "MUN:missing"}
        with pytest.raises(ValidationError, match="edge endpoints must reference declared entities"):
            StructuredGraph.model_validate(self._payload(edges=[edge]))

    @pytest.mark.parametrize("weight", [False, True, -0.1, float("nan"), float("inf"), "1.0"])
    def test_rejects_noncanonical_edge_weight(self, weight):
        edge = self._payload()["edges"][0] | {"weight": weight}
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(edges=[edge]))

    @pytest.mark.parametrize("weight", [0.0, 0.5, 1.0, 2.5])
    def test_accepts_finite_non_negative_edge_weight(self, weight):
        edge = self._payload()["edges"][0] | {"weight": weight}
        parsed = StructuredGraph.model_validate(self._payload(edges=[edge]))
        assert parsed.edges[0].weight == pytest.approx(weight)

    @pytest.mark.parametrize("relation", ["", "   ", "has whitespace", "bad/relation"])
    def test_rejects_invalid_relation_syntax(self, relation):
        edge = self._payload()["edges"][0] | {"relation": relation}
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(edges=[edge]))

    def test_rejects_more_than_1000_entities(self):
        entities = [{"name": f"MUN:{i}", "entity_type": "task"} for i in range(1001)]
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(entities=entities, edges=[]))

    def test_rejects_more_than_5000_edges(self):
        edge = self._payload()["edges"][0]
        with pytest.raises(ValidationError):
            StructuredGraph.model_validate(self._payload(edges=[edge] * 5001))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("graph_extra", True),
            ("entity_extra", True),
            ("edge_extra", True),
        ],
    )
    def test_rejects_unknown_fields_at_every_envelope_level(self, field, value):
        payload = self._payload()
        if field == "graph_extra":
            payload[field] = value
        elif field == "entity_extra":
            payload["entities"][0][field] = value
        else:
            payload["edges"][0][field] = value
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            StructuredGraph.model_validate(payload)


class TestIngestResponse:
    def test_creation(self):
        resp = IngestResponse(job_id="abc-123", status=JobStatus.PENDING)
        assert resp.job_id == "abc-123"
        assert resp.status == JobStatus.PENDING

    def test_structured_counts_default_for_backward_compatibility(self):
        resp = IngestResponse(job_id="abc-123", status=JobStatus.DONE)
        assert resp.entities_upserted == 0
        assert resp.edges_upserted == 0
        assert resp.idempotent_noop is False

    def test_partial_contract_reports_indexed_content_and_failed_enrichment(self):
        resp = IngestResponse(
            job_id="abc-123",
            status=JobStatus.PARTIAL,
            indexed=True,
            total_chunks=2,
            enrichment="failed",
            enrichment_error="MC unavailable",
        )

        assert resp.status == JobStatus.PARTIAL
        assert resp.indexed is True
        assert resp.total_chunks == 2
        assert resp.enrichment == "failed"


class TestEntity:
    def test_valid(self):
        e = Entity(name="Scrutator", entity_type="project", description="Search engine")
        assert e.name == "Scrutator"
        assert e.properties == {}

    def test_empty_name_rejected(self):
        with pytest.raises(ValidationError, match="name must not be empty"):
            Entity(name="", entity_type="project")

    def test_empty_type_rejected(self):
        with pytest.raises(ValidationError, match="entity_type must not be empty"):
            Entity(name="X", entity_type="  ")

    def test_with_properties(self):
        e = Entity(name="X", entity_type="concept", properties={"url": "http://x.com"})
        assert e.properties["url"] == "http://x.com"


class TestEntityEdge:
    def test_valid(self):
        edge = EntityEdge(source="Scrutator", target="Arcanada", relation="part_of")
        assert edge.weight == 1.0

    def test_empty_relation_rejected(self):
        with pytest.raises(ValidationError, match="relation must not be empty"):
            EntityEdge(source="A", target="B", relation="")


class TestLtmJob:
    def test_defaults(self):
        job = LtmJob(id="j1", namespace="arcanada", source_path="test.md")
        assert job.status == JobStatus.PENDING
        assert job.total_chunks == 0
        assert job.processed_chunks == 0
        assert job.error is None

    def test_all_statuses(self):
        for s in JobStatus:
            job = LtmJob(id="j1", namespace="ns", source_path="p.md", status=s)
            assert job.status == s


class TestRecallRequest:
    def test_valid(self):
        req = RecallRequest(query="What is Scrutator?")
        assert req.limit == 10
        assert req.expand_entities is True

    def test_empty_query_rejected(self):
        with pytest.raises(ValidationError, match="query must not be empty"):
            RecallRequest(query="  ")

    def test_limit_capped(self):
        req = RecallRequest(query="test", limit=100)
        assert req.limit == 50

    def test_limit_min(self):
        with pytest.raises(ValidationError, match="limit must be >= 1"):
            RecallRequest(query="test", limit=0)


class TestRecallResult:
    def test_with_entities(self):
        r = RecallResult(
            chunk_id="c1",
            content="text",
            source_path="p.md",
            score=0.85,
            namespace="arcanada",
            entities=[Entity(name="X", entity_type="concept")],
            relations=[EntityEdge(source="X", target="Y", relation="related")],
        )
        assert len(r.entities) == 1
        assert len(r.relations) == 1


class TestRecallResponse:
    def test_creation(self):
        resp = RecallResponse(
            results=[],
            total=0,
            query="test",
            search_time_ms=12.5,
        )
        assert resp.total == 0


class TestRecallRequestTemporal:
    def test_defaults_backward_compatible(self):
        req = RecallRequest(query="x")
        assert req.as_of is None
        assert req.time_range is None
        assert req.temporal_boost == 0.3

    def test_as_of_accepts_iso(self):
        req = RecallRequest(query="x", as_of="2026-04-26T10:00:00+00:00")
        assert req.as_of == datetime(2026, 4, 26, 10, 0, tzinfo=UTC)

    def test_time_range_ordered(self):
        t1 = datetime(2026, 4, 1, tzinfo=UTC)
        t2 = datetime(2026, 4, 30, tzinfo=UTC)
        req = RecallRequest(query="x", time_range=(t1, t2))
        assert req.time_range == (t1, t2)

    def test_time_range_inverted_rejected(self):
        t1 = datetime(2026, 4, 30, tzinfo=UTC)
        t2 = datetime(2026, 4, 1, tzinfo=UTC)
        with pytest.raises(ValidationError, match="start must be before end"):
            RecallRequest(query="x", time_range=(t1, t2))

    def test_boost_out_of_range(self):
        with pytest.raises(ValidationError, match=r"\[0\.0, 1\.0\]"):
            RecallRequest(query="x", temporal_boost=1.5)
        with pytest.raises(ValidationError, match=r"\[0\.0, 1\.0\]"):
            RecallRequest(query="x", temporal_boost=-0.1)


class TestEntityEvent:
    def test_minimal_with_when_t(self):
        e = EntityEvent(
            entity_name="TUNE-0003",
            event_type=EventType.ARCHIVED,
            when_t=datetime(2026, 4, 16, tzinfo=UTC),
        )
        assert e.entity_name == "TUNE-0003"
        assert e.valid_from is None

    def test_minimal_with_valid_from(self):
        e = EntityEvent(
            entity_name="X",
            event_type="released",
            valid_from=datetime(2026, 1, 1, tzinfo=UTC),
        )
        assert e.when_t is None

    def test_no_timestamp_rejected(self):
        with pytest.raises(ValidationError, match="at least one of when_t"):
            EntityEvent(entity_name="X", event_type="archived")

    def test_valid_period_inverted_rejected(self):
        with pytest.raises(ValidationError, match="valid_from must be before valid_to"):
            EntityEvent(
                entity_name="X",
                event_type="archived",
                valid_from=datetime(2026, 4, 1, tzinfo=UTC),
                valid_to=datetime(2026, 3, 1, tzinfo=UTC),
            )

    def test_empty_entity_name_rejected(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            EntityEvent(
                entity_name="  ",
                event_type="archived",
                when_t=datetime(2026, 4, 16, tzinfo=UTC),
            )

    def test_description_truncated(self):
        long_desc = "x" * 600
        e = EntityEvent(
            entity_name="X",
            event_type="archived",
            when_t=datetime(2026, 4, 16, tzinfo=UTC),
            description=long_desc,
        )
        assert len(e.description) == 500

    def test_event_type_freeform(self):
        # Allow extras (LLM may emit unknown types) — pipeline filters
        e = EntityEvent(
            entity_name="X",
            event_type="custom_unknown",
            when_t=datetime(2026, 4, 16, tzinfo=UTC),
        )
        assert e.event_type == "custom_unknown"

    def test_zero_length_valid_period_rejected(self):
        t = datetime(2026, 4, 16, tzinfo=UTC)
        with pytest.raises(ValidationError, match="valid_from must be before valid_to"):
            EntityEvent(entity_name="X", event_type="archived", valid_from=t, valid_to=t)

    def test_microsecond_valid_period_ok(self):
        t1 = datetime(2026, 4, 16, tzinfo=UTC)
        t2 = t1 + timedelta(microseconds=1)
        e = EntityEvent(entity_name="X", event_type="archived", valid_from=t1, valid_to=t2)
        assert e.valid_to > e.valid_from


class TestFactType:
    def test_enum_values(self):
        assert FactType.SUMMARY == "summary"
        assert FactType.CONTRADICTION == "contradiction"
        assert FactType.DERIVED_RELATION == "derived_relation"


class TestMetaFact:
    def _kwargs(self, **over):
        base = dict(
            namespace="arcanada",
            fact_type=FactType.SUMMARY,
            content="A meta-fact summary",
            source_chunk_ids=["00000000-0000-0000-0000-000000000001"],
            model_used="openrouter/gemini-2.5-flash",
        )
        base.update(over)
        return base

    def test_minimal_valid(self):
        f = MetaFact(**self._kwargs())
        assert f.depth == 1
        assert f.entity_ids == []

    def test_empty_namespace_rejected(self):
        with pytest.raises(ValidationError, match="namespace must not be empty"):
            MetaFact(**self._kwargs(namespace="  "))

    def test_empty_content_rejected(self):
        with pytest.raises(ValidationError, match="content must not be empty"):
            MetaFact(**self._kwargs(content="  "))

    def test_content_max_length(self):
        with pytest.raises(ValidationError, match="exceeds"):
            MetaFact(**self._kwargs(content="x" * 4001))

    def test_no_sources_rejected(self):
        with pytest.raises(ValidationError, match="at least one source_chunk_id"):
            MetaFact(**self._kwargs(source_chunk_ids=[]))

    def test_depth_two_rejected(self):
        with pytest.raises(ValidationError, match="depth must equal 1"):
            MetaFact(**self._kwargs(depth=2))

    def test_depth_zero_rejected(self):
        with pytest.raises(ValidationError, match="depth must equal 1"):
            MetaFact(**self._kwargs(depth=0))

    def test_empty_model_used_rejected(self):
        with pytest.raises(ValidationError, match="model_used must not be empty"):
            MetaFact(**self._kwargs(model_used="  "))


class TestReflectRequest:
    def test_defaults(self):
        req = ReflectRequest()
        assert req.namespace == "arcanada"
        assert req.since is None
        assert req.max_chunks is None
        assert req.dry_run is False

    def test_empty_namespace_rejected(self):
        with pytest.raises(ValidationError, match="namespace must not be empty"):
            ReflectRequest(namespace="")

    def test_max_chunks_must_be_positive(self):
        with pytest.raises(ValidationError, match="max_chunks must be >= 1"):
            ReflectRequest(max_chunks=0)

    def test_dry_run_flag(self):
        req = ReflectRequest(dry_run=True)
        assert req.dry_run is True


class TestReflectRunSummary:
    def test_creation(self):
        s = ReflectRunSummary(
            run_id="r-1",
            status="done",
            chunks_scanned=10,
            meta_facts_created=3,
            cost_usd=0.0,
            req_count=2,
            duration_ms=1234.5,
        )
        assert s.abort_reason is None
        assert s.status == "done"


class TestReflectResponse:
    def test_with_preview(self):
        summary = ReflectRunSummary(
            run_id="r-1",
            status="done",
            chunks_scanned=2,
            meta_facts_created=1,
            cost_usd=0.0,
            req_count=1,
            duration_ms=100.0,
        )
        fact = MetaFact(
            namespace="arcanada",
            fact_type=FactType.SUMMARY,
            content="Sample",
            source_chunk_ids=["00000000-0000-0000-0000-000000000001"],
            model_used="m",
        )
        resp = ReflectResponse(summary=summary, preview=[fact])
        assert resp.preview is not None
        assert len(resp.preview) == 1
