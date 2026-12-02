import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=str(tmp_path / "replica.db"), retention_limit=2)
    with TestClient(app) as c:
        yield c


def ingest(c, *ops):
    r = c.post("/ingest", json={"ops": list(ops)})
    assert r.status_code == 200, r.text
    return r.json()


def insert(reading_id, point, value):
    return {"op": "insert", "id": reading_id, "point": point, "value": value}


def delete(reading_id):
    return {"op": "delete", "id": reading_id}


def test_replay_in_commit_order_and_point_view(client):
    ingest(
        client,
        insert(1, "P1", 10.0),
        insert(2, "P1", 11.0),
        insert(3, "P1", 12.0),
    )
    # float values are stored as REAL; compare as numbers
    assert client.get("/points/P1/readings").json()["items"] == []

    r = client.post("/replay", json={})
    assert r.status_code == 200
    assert r.json() == {
        "applied": 3,
        "applied_seq": 3,
        "revoked_exports": [],
        "skipped_ops": 0,
        "skipped_seqs": [],
        "readings_table_writes": 3,
    }

    view = client.get("/points/P1/readings").json()
    assert [i["id"] for i in view["items"]] == [1, 2, 3]
    assert view["as_of_seq"] == 3

    ingest(client, delete(2), insert(4, "P1", 13.0))
    client.post("/replay", json={})
    view = client.get("/points/P1/readings").json()
    assert [i["id"] for i in view["items"]] == [1, 3, 4]


def test_point_readings_keyset_pagination(client):
    ingest(client, *[insert(i, "P1", float(i)) for i in range(1, 8)])
    client.post("/replay", json={})
    first = client.get("/points/P1/readings", params={"limit": 3}).json()
    assert [i["id"] for i in first["items"]] == [1, 2, 3]
    assert first["next_after"] == 3 and first["has_more"] is True
    second = client.get(
        "/points/P1/readings", params={"limit": 3, "after": first["next_after"]}
    ).json()
    assert [i["id"] for i in second["items"]] == [4, 5, 6]
    third = client.get(
        "/points/P1/readings", params={"limit": 3, "after": second["next_after"]}
    ).json()
    assert [i["id"] for i in third["items"]] == [7]
    assert third["has_more"] is False and third["next_after"] is None


def test_export_snapshot_does_not_copy_and_pages_original(client):
    ingest(client, *[insert(i, "P1", float(i)) for i in range(1, 6)])
    client.post("/replay", json={})
    opened = client.post("/exports", json={"point": "P1"}).json()
    assert opened["pinned_readings"] == 5

    # reopen a new replica-side view; the export keeps paging its own snapshot
    ingest(client, insert(6, "P1", 6.0), delete(2))
    client.post("/replay", json={})

    point_ids = [i["id"] for i in client.get("/points/P1/readings").json()["items"]]
    assert point_ids == [1, 3, 4, 5, 6]

    page = client.get(f"/exports/{opened['export_id']}/readings", params={"limit": 2}).json()
    assert [i["id"] for i in page["items"]] == [1, 2]
    assert page["items"][1]["presently_deleted"] is True
    page2 = client.get(
        f"/exports/{opened['export_id']}/readings",
        params={"limit": 10, "after": page["next_after"]},
    ).json()
    # the reading deleted after the export opened is still returned from the snapshot
    assert [i["id"] for i in page2["items"]] == [3, 4, 5]


def test_replay_does_not_wait_for_export(client):
    ingest(client, insert(1, "P1", 1.0), insert(2, "P1", 2.0))
    client.post("/replay", json={})
    export = client.post("/exports", json={"point": "P1"}).json()
    ingest(client, delete(1), insert(3, "P1", 3.0))
    # replay succeeds while the export is still "in flight" (never closed)
    assert client.post("/replay", json={}).status_code == 200
    page = client.get(f"/exports/{export['export_id']}/readings").json()
    assert [i["id"] for i in page["items"]] == [1, 2]


def test_shared_deleted_reading_counts_once(client):
    ingest(client, insert(1, "P1", 1.0), insert(2, "P1", 2.0), insert(3, "P1", 3.0))
    client.post("/replay", json={})
    e1 = client.post("/exports", json={"point": "P1"}).json()
    e2 = client.post("/exports", json={"point": "P1"}).json()

    # two deleted readings, both shared by two exports -> 2 slots, not 4
    ingest(client, delete(2), delete(3))
    replay = client.post("/replay", json={}).json()
    assert replay["revoked_exports"] == []
    state = client.get("/state").json()
    assert state["retained_deleted_count"] == 2
    assert all(set(d["pinned_by"]) == {e1["export_id"], e2["export_id"]}
               for d in state["retained_deleted_readings"])

    # a third distinct deleted reading shared by both exceeds limit=2; freeing
    # it requires dropping both exports, and each revocation frees its pins
    ingest(client, delete(1))
    replay = client.post("/replay", json={}).json()
    assert [r["export_id"] for r in replay["revoked_exports"]] == [
        e1["export_id"],
        e2["export_id"],
    ]
    assert client.get(f"/exports/{e1['export_id']}").json()["status"] == "revoked"
    assert client.get(f"/exports/{e2['export_id']}").json()["status"] == "revoked"
    assert client.get("/state").json()["retained_deleted_count"] == 0
    for e in (e1, e2):
        r = client.get(f"/exports/{e['export_id']}/readings")
        assert r.status_code == 410
        assert r.json()["detail"]["error"] == "export_revoked"


def test_retention_evicts_earliest_first_until_under_limit(client):
    # limit=2. e1 is opened while 1..5 are visible; e2 only sees 6 onwards active.
    ingest(client, *[insert(i, "P1", float(i)) for i in range(1, 6)])
    client.post("/replay", json={})
    e1 = client.post("/exports", json={"point": "P1"}).json()
    ingest(client, delete(2))
    client.post("/replay", json={})
    ingest(client, insert(6, "P1", 6.0))
    client.post("/replay", json={})
    e2 = client.post("/exports", json={"point": "P1"}).json()

    ingest(client, delete(3), delete(4))
    replay = client.post("/replay", json={}).json()
    # evicting e1 frees its exclusive pin on 2; 3 and 4 stay pinned by e2 -> 2
    assert [r["export_id"] for r in replay["revoked_exports"]] == [e1["export_id"]]
    state = client.get("/state").json()
    assert state["retained_deleted_count"] == 2
    assert {d["id"] for d in state["retained_deleted_readings"]} == {3, 4}
    assert client.get(f"/exports/{e1['export_id']}/readings").status_code == 410
    e2_page = client.get(f"/exports/{e2['export_id']}/readings")
    assert e2_page.status_code == 200
    assert [i["id"] for i in e2_page.json()["items"]] == [1, 3, 4, 5, 6]
    assert [i["presently_deleted"] for i in e2_page.json()["items"]] == [
        False,
        True,
        True,
        False,
        False,
    ]


def test_failed_replay_leaves_readings_and_exports_intact(client):
    ingest(client, *[insert(i, "P1", float(i)) for i in range(1, 4)])
    client.post("/replay", json={})
    export = client.post("/exports", json={"point": "P1"}).json()
    before_state = client.get("/state").json()
    before_page = client.get(f"/exports/{export['export_id']}/readings").json()
    before_points = client.get("/points/P1/readings").json()

    ingest(client, delete(2), delete(3))
    applied_seq = before_state["applied_seq"]
    r = client.post("/replay", json={"fail_at_seq": applied_seq + 2})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["error"] == "replay_failed" and detail["seq"] == applied_seq + 2

    after_state = client.get("/state").json()
    assert after_state["applied_seq"] == applied_seq
    assert after_state["exports"] == before_state["exports"]
    assert after_state["retained_deleted_readings"] == before_state["retained_deleted_readings"]
    assert client.get("/points/P1/readings").json() == before_points
    assert client.get(f"/exports/{export['export_id']}/readings").json() == before_page
    # ops remain pending and can be replayed later
    assert after_state["pending_ops"] == 2
    assert client.post("/replay", json={}).json()["applied"] == 2


def test_replay_limit_partial_batches(client):
    ingest(client, *[insert(i, "P1", float(i)) for i in range(1, 6)])
    first = client.post("/replay", json={"limit": 2}).json()
    assert first["applied"] == 2 and first["applied_seq"] == 2
    assert client.get("/state").json()["pending_ops"] == 3
    second = client.post("/replay", json={}).json()
    assert second["applied"] == 3 and second["applied_seq"] == 5


def test_validation_errors(client):
    assert client.post("/ingest", json={"ops": []}).status_code == 422
    assert (
        client.post("/ingest", json={"ops": [{"op": "nope", "id": 1}]}).status_code == 422
    )
    assert client.post("/ingest", json={"ops": [insert(1, "P1", 1.0)]}).status_code == 200
    assert client.get("/exports/exp_missing").status_code == 404
    assert client.get("/exports/exp_missing/readings").status_code == 404


def test_export_only_sees_applied_state(client):
    ingest(client, insert(1, "P1", 1.0))
    client.post("/replay", json={})
    ingest(client, insert(2, "P1", 2.0))  # committed but not yet replayed
    export = client.post("/exports", json={"point": "P1"}).json()
    assert export["as_of_seq"] == 1
    assert export["pinned_readings"] == 1
    page = client.get(f"/exports/{export['export_id']}/readings").json()
    assert [i["id"] for i in page["items"]] == [1]
    # once replayed it shows up in the point view, but this export's snapshot is unchanged
    client.post("/replay", json={})
    page = client.get(f"/exports/{export['export_id']}/readings").json()
    assert [i["id"] for i in page["items"]] == [1]
    assert [i["id"] for i in client.get("/points/P1/readings").json()["items"]] == [1, 2]


def test_backlog_insert_then_delete_skips_both_writes_and_interleaves(client):
    # ids 11 and 12 interleave; only 13 survives. At the start of the attempt
    # none of these ids exists, so 11 and 12 each form an in-batch pair.
    ingest(
        client,
        insert(11, "P1", 1.0),
        insert(12, "P1", 2.0),
        delete(11),
        insert(13, "P1", 3.0),
        delete(12),
    )
    r = client.post("/replay", json={}).json()
    # 5 ops applied, 4 elided, only the surviving insert touches readings
    assert r["applied"] == 5 and r["applied_seq"] == 5
    assert r["skipped_ops"] == 4
    assert r["skipped_seqs"] == [1, 2, 3, 5]
    assert r["readings_table_writes"] == 1
    state = client.get("/state").json()
    assert state["applied_seq"] == 5 and state["pending_ops"] == 0
    assert state["retained_deleted_count"] == 0
    # elided ids leave no row at all; only the surviving reading is visible
    view = client.get("/points/P1/readings").json()
    assert [i["id"] for i in view["items"]] == [13]


def test_backlog_pairing_is_confined_to_the_limit_window(client):
    # seq 1: insert 21, seq 2: insert 22 -> the first limit=2 batch cannot see
    # the deletes, so it must write both rows; no pairing crosses the boundary.
    ingest(
        client,
        insert(21, "P1", 1.0),
        insert(22, "P1", 2.0),
        delete(21),
        delete(22),
    )
    first = client.post("/replay", json={"limit": 2}).json()
    assert first["applied"] == 2
    assert first["skipped_ops"] == 0 and first["skipped_seqs"] == []
    assert first["readings_table_writes"] == 2

    # now 21/22 already exist, so their deletes are ordinary deletes
    second = client.post("/replay", json={}).json()
    assert second["applied"] == 2
    assert second["skipped_ops"] == 0
    assert second["readings_table_writes"] == 2
    assert client.get("/points/P1/readings").json()["items"] == []


def test_insert_cut_off_before_delete_still_gets_written(client):
    # limit stops on the insert, so the later delete cannot pair with it.
    ingest(client, insert(31, "P1", 1.0), delete(31), insert(32, "P1", 2.0))
    first = client.post("/replay", json={"limit": 1}).json()
    assert first["applied"] == 1 and first["readings_table_writes"] == 1
    assert [i["id"] for i in client.get("/points/P1/readings").json()["items"]] == [31]
    # id 31 now exists: its delete is a real delete; 32 is a real insert
    second = client.post("/replay", json={}).json()
    assert second["skipped_ops"] == 0 and second["readings_table_writes"] == 2
    assert [i["id"] for i in client.get("/points/P1/readings").json()["items"]] == [32]


def test_retained_deleted_id_counts_as_present_so_pair_is_not_elided(client):
    ingest(client, insert(41, "P1", 1.0), insert(42, "P1", 2.0))
    client.post("/replay", json={})
    export = client.post("/exports", json={"point": "P1"}).json()
    # 41 becomes a retained tombstone pinned by the export
    ingest(client, delete(41))
    client.post("/replay", json={})

    # re-inserting the retained id is a genuine conflict, not an elidable pair
    ingest(client, insert(41, "P1", 9.0), delete(41))
    r = client.post("/replay", json={})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["error"] == "replay_failed" and detail["seq"] == 4
    assert detail["rolled_back"] is True
    # whole batch rolled back: watermark, tombstone and export are untouched
    state = client.get("/state").json()
    assert state["applied_seq"] == 3
    assert [d["id"] for d in state["retained_deleted_readings"]] == [41]
    assert client.get(f"/exports/{export['export_id']}/readings").status_code == 200


def test_skipped_ops_still_advance_watermark_and_count_as_applied(client):
    ingest(client, insert(51, "P1", 1.0), delete(51), insert(52, "P1", 2.0))
    r = client.post("/replay", json={}).json()
    assert r["applied"] == 3 and r["applied_seq"] == 3
    assert r["skipped_ops"] == 2 and r["readings_table_writes"] == 1
    state = client.get("/state").json()
    assert state["applied_seq"] == 3 and state["pending_ops"] == 0
    assert [i["id"] for i in client.get("/points/P1/readings").json()["items"]] == [52]


def test_duplicate_insert_inside_backlog_still_fails_and_rolls_back(client):
    # 71 forms an elidable pair (seq 1 + seq 4); 72 is inserted twice with no
    # delete between them, so the ordered dedup check must still fail at seq 3.
    ingest(
        client,
        insert(71, "P1", 1.0),
        insert(72, "P1", 2.0),
        insert(72, "P1", 3.0),
        delete(71),
    )
    r = client.post("/replay", json={})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["seq"] == 3
    state = client.get("/state").json()
    assert state["applied_seq"] == 0 and state["pending_ops"] == 4
    assert client.get("/points/P1/readings").json()["items"] == []


def test_reinsert_after_a_closed_backlog_pair_still_legal(client):
    # seq1/seq4 pair is elided; after the delete closes it, a fresh insert of
    # the same id at seq5 is a normal legal insert, not a duplicate.
    ingest(
        client,
        insert(81, "P1", 1.0),
        insert(82, "P1", 2.0),
        insert(83, "P1", 3.0),
        delete(81),
        insert(81, "P1", 4.0),
    )
    r = client.post("/replay", json={}).json()
    assert r["applied"] == 5
    assert r["skipped_ops"] == 2
    assert r["skipped_seqs"] == [1, 4]
    assert r["readings_table_writes"] == 3
    assert sorted(i["id"] for i in client.get("/points/P1/readings").json()["items"]) == [
        81,
        82,
        83,
    ]


def test_fail_at_seq_hits_even_elided_ops_and_rolls_back(client):
    # both pairs would be elided, but fail_at_seq=3 (a delete that would have
    # skipped its write) must still be checked in original order and roll back.
    ingest(
        client,
        insert(91, "P1", 1.0),
        insert(92, "P1", 2.0),
        delete(91),
        delete(92),
    )
    r = client.post("/replay", json={"fail_at_seq": 3})
    assert r.status_code == 409
    assert r.json()["detail"]["seq"] == 3
    state = client.get("/state").json()
    assert state["applied_seq"] == 0 and state["pending_ops"] == 4
    assert state["retained_deleted_count"] == 0
    assert client.get("/points/P1/readings").json()["items"] == []
    # retry without the fault: the whole batch now elides as planned
    r = client.post("/replay", json={}).json()
    assert r["applied"] == 4 and r["skipped_ops"] == 4
    assert r["readings_table_writes"] == 0
    assert client.get("/state").json()["pending_ops"] == 0


def test_empty_replay_reports_elision_accounting_fields(client):
    r = client.post("/replay", json={}).json()
    assert r == {
        "applied": 0,
        "applied_seq": 0,
        "revoked_exports": [],
        "skipped_ops": 0,
        "skipped_seqs": [],
        "readings_table_writes": 0,
    }


def test_httpx_client_smoke():
    # ensure the pinned httpx/starlette test stack is importable for the harness
    assert httpx.__version__
