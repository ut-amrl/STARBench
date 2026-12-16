"""Offline compatibility tests for pose memories and the evaluator."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from starbench.eval_utils import Evaluator
from starbench.recordings import DIM, Recording, load_pose


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def bag(tmp_path):
    path = tmp_path / "data" / "scene4_1234567890abcdef"
    folder = path / "0"
    poses = {}
    rows = []
    for i, key in enumerate(("0000", "0002")):
        pos = [1, 2, 3]
        theta = np.pi / 2 if not i else 0
        q = [0, 0, 0, 1] if not i else [0, 2**-0.5, 0, 2**-0.5]
        poses[key] = dict(
            root_position=pos,
            root_rotation=q,
            root_forward=[i, 0, 1 - i],
            nav_position=[1, 3, 2],
            camera_position=[1, 4, 3],
            camera_rotation=q,
            theta=theta,
        )
        rows.append(
            dict(
                start_frame=key,
                end_frame=key,
                time=int(key) / 5,
                base_position=pos,
                base_rotation=q,
                theta=theta,
                base_caption="view " + key,
            )
        )
    write(folder / "poses.json", {"camera": {"name": "FIRST_PERSON"}, "frames": poses})
    write(folder / "sceneInfo.json", {"frameRate": 5})
    for mode in ["nframe1", "gt"]:
        write(folder / f"caption_qwen4_{mode}.json", rows)
        np.savez(
            folder / f"embedding_nemotron_{mode}.npz",
            frame_ids=np.array([0, 2], np.int32),
            embeddings=np.eye(2, DIM, dtype=np.float32),
        )
    return path


def test_lookup_and_retrieval(bag):
    rec = Recording(bag)
    first, second = rec.observations(50)
    assert first["position"] == second["position"] == [1, 3, 2]
    assert first["theta"] == np.pi / 2 and second["theta"] == 0
    assert second["time"] == 50.4
    assert second["frame_id"] == "0002"
    assert rec.frame(2)["image_path"].endswith("Action_0002_0_normal.png")
    assert not second["caption_embedding"].flags.writeable
    assert load_pose(bag, 2)["theta"] == second["theta"]
    (result,) = rec.search(second["caption_embedding"] * 5, k=1)
    assert result["score"] == 1 and result["frame_id"] == "0002"
    with pytest.raises(KeyError):
        rec.frame(1)
    for query in [np.ones(5), np.zeros(DIM), np.full(DIM, np.nan)]:
        with pytest.raises(ValueError):
            rec.search(query)


def test_mixed_rows_fail_closed(bag):
    np.savez(
        bag / "0" / "embedding_nemotron_gt.npz",
        frame_ids=[2, 0],
        embeddings=np.eye(2, DIM, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="mismatch"):
        Recording(bag, "oracle")
    path = bag / "0" / "caption_qwen4_nframe1.json"
    rows = json.loads(path.read_text())
    rows[1]["theta"] = 1
    write(path, rows)
    with pytest.raises(ValueError, match="disagree"):
        Recording(bag)


def test_repeated_visits_and_shared_task_ids(tmp_path, bag):
    tasks = tmp_path / "tasks"
    index = tasks / "tasks_summary.csv"
    for key in ("spatial", "spatial_interactive", "common_sense"):
        query = dict(instance_class="book", task="Find the book.", bagname_current=bag.name)
        if key != "common_sense":
            query.update(instance_name="Book_1")
        write(
            tasks / key / "aabbccdd.json",
            dict(
                tasks=[query],
                bagnames=[bag.name, bag.name],
                bag_time_mapping=[[bag.name, ["2025-02-03", "09:00"]], [bag.name, ["2025-02-03", "12:00"]]],
            ),
        )
    index.write_text(
        "task_uid,task_family,task_type\naabbccdd,visible,spatial\n"
        "aabbccdd,interactive,spatial\naabbccdd,common_sense,NA\n"
    )
    ev = Evaluator("test", tasks, bag.parent, tmp_path / "out", index, "oracle", "qwen4")
    assert len(ev) == 3
    assert [t["task_family"] for t in ev] == ["visible", "interactive", "common_sense"]
    assert ev[2]["target_obj_uid"] is None
    first = datetime(2025, 2, 3, 9, tzinfo=timezone.utc).timestamp()
    assert [r["time"] - first for r in ev[0]["obs_stream"]] == pytest.approx([0, 0.4, 10800, 10800.4])
    assert [r["frame_id"] for r in ev[0]["obs_stream"]] == ["0000", "0002", "0000", "0002"]
    assert ev[0]["scene_id"] == 4 and ev[0]["target_obj_uid"] == "Book_1"


def test_legacy_recording(tmp_path, bag):
    rows = [
        dict(
            base_position=[1, 2, 3], start_frame="0000", base_caption="legacy", base_caption_embedding=[0.5]
        )
    ]
    write(bag / "0" / "caption_gpt4o_gt.json", rows)
    tasks = tmp_path / "tasks"
    write(
        tasks / "spatial" / "aabbccdd.json",
        dict(
            tasks=[
                dict(
                    instance_class="toy",
                    instance_name="Toy_1",
                    task="Find a toy.",
                    bagname_current=bag.name,
                )
            ],
            bagnames=[bag.name],
            bag_time_mapping=[[bag.name, ["2025-02-03", "09:00"]]],
        ),
    )
    index = tasks / "tasks_summary.csv"
    index.write_text("task_uid,task_family,task_type\naabbccdd,visible,spatial\n")
    ev = Evaluator("test", tasks, bag.parent, tmp_path / "out", index, "oracle", "gpt4o")
    (row,) = ev[0]["obs_stream"]
    assert row["position"] == [1, 3, 2] and row["caption_embedding"] == [0.5]
    assert "theta" not in row


def test_task_retrieval_preserves_visit_and_execution(bag):
    from starbench.replay_memory import retrieve_task

    visits = [[bag.name, ["2025-02-03", t]] for t in ["09:00", "12:00"]]
    task = dict(bagnames=[bag.name, bag.name], bag_time_mapping=visits, execution_bagname=bag.name)
    vector = Recording(bag).vectors[1]
    obs, target = retrieve_task(bag.parent, task, vector, "realistic")
    assert target == bag and obs["frame_id"] == "0002" and obs["visit"] == 0
    obs, _ = retrieve_task(bag.parent, task, vector, "oracle", 1)
    assert obs["visit_start"] == visits[1][1] and obs["theta"] == 0
    start = datetime(2025, 2, 3, 12, tzinfo=timezone.utc).timestamp()
    assert obs["time"] == start + 0.4
    with pytest.raises(IndexError):
        retrieve_task(bag.parent, task, vector, "oracle", 2)


def test_prior_search_excludes_latest_only_and_replays_in_execution_scene(bag):
    import shutil
    from starbench.replay_memory import retrieve_task

    execution = bag.parent / "scene4_abcdef1234567890"
    shutil.copytree(bag, execution)
    np.savez(
        execution / "0" / "embedding_nemotron_nframe1.npz",
        frame_ids=[0, 2],
        embeddings=np.eye(3, DIM, dtype=np.float32)[1:],
    )
    visits = [[bag.name, ["2025-02-03", "09:00"]], [execution.name, ["2025-02-03", "12:00"]]]
    task = dict(
        bagnames=[bag.name, execution.name], bag_time_mapping=visits, execution_bagname=execution.name
    )
    query = Recording(execution).vectors[1]
    best, target = retrieve_task(bag.parent, task, query, "realistic")
    assert best["visit"] == 1 and target == execution
    prior, target = retrieve_task(bag.parent, task, query, "realistic", prior_only=True)
    assert prior["visit"] == 0 and prior["recording"] == bag.name and target == execution
    visits[0][0] = execution.name
    task["bagnames"][0] = execution.name
    prior, target = retrieve_task(bag.parent, task, query, "realistic", prior_only=True)
    assert prior["visit"] == 0 and prior["frame_id"] == "0002" and target == execution
    with pytest.raises(ValueError, match="no prior"):
        task.update(bagnames=[execution.name], bag_time_mapping=visits[1:])
        retrieve_task(bag.parent, task, query, "realistic", prior_only=True)
