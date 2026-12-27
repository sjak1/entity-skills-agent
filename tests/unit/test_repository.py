"""Unit tests for SQLite EntityRepository, fuzzy resolution, and recursive hierarchy CTE."""

from __future__ import annotations

import pytest

from app.data.repository import EntityRepository


def test_list_all_seeds_exact_four_entities(repo: EntityRepository) -> None:
    entities = repo.list_all()
    assert len(entities) == 4
    assert {e.entity_id for e in entities} == {
        "E-BLK-INC",
        "E-BLK-FA",
        "E-BLK-IVV",
        "E-BLK-LUX",
    }


def test_closest_parent_exact_ivv_returns_immediate_not_ultimate(repo: EntityRepository) -> None:
    res = repo.get_closest_parent("iShares Core S&P 500 ETF")
    assert res.status == "found"
    assert res.match_type == "exact"
    assert res.entity is not None and res.entity.entity_id == "E-BLK-IVV"
    assert res.parent is not None
    assert res.parent.legal_name == "BlackRock Fund Advisors"
    assert res.parent.entity_id == "E-BLK-FA"


@pytest.mark.parametrize(
    ("query", "expected_entity_id", "expected_parent_name"),
    [
        ("E-BLK-FA", "E-BLK-FA", "BlackRock, Inc."),
        ("BlackRock Fund Advisors", "E-BLK-FA", "BlackRock, Inc."),
        ("E-BLK-LUX", "E-BLK-LUX", "BlackRock, Inc."),
        ("BlackRock (Luxembourg) S.A.", "E-BLK-LUX", "BlackRock, Inc."),
    ],
)
def test_closest_parent_exact_other_entities(
    repo: EntityRepository,
    query: str,
    expected_entity_id: str,
    expected_parent_name: str,
) -> None:
    res = repo.get_closest_parent(query)
    assert res.status == "found"
    assert res.match_type == "exact"
    assert res.entity is not None and res.entity.entity_id == expected_entity_id
    assert res.parent is not None and res.parent.legal_name == expected_parent_name


@pytest.mark.parametrize(
    ("fuzzy_query", "expected_entity_name", "expected_parent_name"),
    [
        ("BlackRock Lux", "BlackRock (Luxembourg) S.A.", "BlackRock, Inc."),
        ("BlackRock Luxemborg", "BlackRock (Luxembourg) S.A.", "BlackRock, Inc."),
        ("iShares S&P 500", "iShares Core S&P 500 ETF", "BlackRock Fund Advisors"),
        ("IVV", "iShares Core S&P 500 ETF", "BlackRock Fund Advisors"),
    ],
)
def test_closest_parent_fuzzy_resolution(
    repo: EntityRepository,
    fuzzy_query: str,
    expected_entity_name: str,
    expected_parent_name: str,
) -> None:
    res = repo.get_closest_parent(fuzzy_query)
    assert res.status == "found"
    assert res.match_type == "fuzzy"
    assert res.entity is not None and res.entity.legal_name == expected_entity_name
    assert res.parent is not None and res.parent.legal_name == expected_parent_name


def test_closest_parent_root_entity_has_no_parent(repo: EntityRepository) -> None:
    res = repo.get_closest_parent("BlackRock, Inc.")
    assert res.status == "root"
    assert res.entity is not None and res.entity.entity_id == "E-BLK-INC"
    assert res.parent is None


def test_closest_parent_ambiguous_query_returns_candidates(repo: EntityRepository) -> None:
    res = repo.get_closest_parent("BlackRock")
    assert res.status == "ambiguous"
    assert len(res.candidates) == 3
    assert {c.entity_id for c in res.candidates} == {"E-BLK-INC", "E-BLK-FA", "E-BLK-LUX"}


@pytest.mark.parametrize(
    "unknown_query",
    [
        "BlackRock Japan",
        "BlackRock UK Ltd",
        "Vanguard S&P 500 ETF",
        "iShares Core MSCI EAFE ETF",
        "Goldman Sachs",
    ],
)
def test_out_of_dataset_entities_do_not_false_match(
    repo: EntityRepository, unknown_query: str
) -> None:
    res = repo.get_closest_parent(unknown_query)
    assert res.status == "not_found"
    assert res.entity is None
    assert res.parent is None


def test_recursive_ownership_chain_derives_ultimate_parent(repo: EntityRepository) -> None:
    res = repo.get_ownership_chain("E-BLK-IVV")
    assert res.status == "found"
    assert [e.entity_id for e in res.chain] == ["E-BLK-IVV", "E-BLK-FA", "E-BLK-INC"]
    assert res.ultimate_parent is not None
    assert res.ultimate_parent.legal_name == "BlackRock, Inc."


def test_root_ownership_chain_lists_direct_subsidiaries(repo: EntityRepository) -> None:
    res = repo.get_ownership_chain("BlackRock, Inc.")
    assert res.status == "root"
    assert {c.entity_id for c in res.direct_children} == {"E-BLK-FA", "E-BLK-LUX"}


def test_search_entities_filters_accurately(repo: EntityRepository) -> None:
    emea = repo.search_entities(region_hq="EMEA")
    assert emea.status == "found"
    assert emea.count == 1
    assert emea.entities[0].entity_id == "E-BLK-LUX"

    funds = repo.search_entities(entity_type="Fund")
    assert funds.status == "found"
    assert funds.count == 1
    assert funds.entities[0].entity_id == "E-BLK-IVV"

    none_found = repo.search_entities(country="Japan")
    assert none_found.status == "not_found"
    assert none_found.count == 0
