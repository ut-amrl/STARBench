"""Frame-aligned STARBench v2 memories. Loading and ranking require no ROS installation.

Positions returned as 'position' are [Unity X, Unity Z, Unity Y]. Pass them
and 'theta' directly to navigate(). Other transforms use Unity XYZ and XYZW.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np

ENCODER = "nvidia/Nemotron-3.5-Embed-1B-NVFP4"
DIM = 2048
MODES = {"realistic": "nframe1", "oracle": "gt"}


def visit_timestamp(date, clock):
    """Convert the date and start time in bag_time_mapping to UTC Unix seconds."""
    start = datetime.strptime(f"{date} {clock}", "%Y-%m-%d %H:%M")
    return start.replace(tzinfo=timezone.utc).timestamp()


def encode_query(text, endpoint="http://127.0.0.1:18424"):
    """Encode a search query with Nemotron's query prefix and normalize it."""
    if not text.strip():
        raise ValueError("Empty search query")
    payload = {
        "model": ENCODER,
        "input_type": "query",
        "embedding_types": ["float"],
        "truncate": "END",
        "inputs": [{"content": [{"type": "text", "text": text}]}],
    }
    req = Request(
        endpoint.rstrip("/") + "/v2/embed",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as response:
        vector = json.load(response)["embeddings"]["float"][0]
    return _normalize(vector)


def _normalize(query):
    v = np.asarray(query, dtype=np.float32)
    norm = np.linalg.norm(v)
    if v.shape != (DIM,) or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Expected a nonzero finite {DIM}-dimensional query vector")
    return v / norm


def _pose(key, pose):
    x, height, z = pose["root_position"]
    theta = pose["theta"]
    if not np.isfinite(
        [
            x,
            height,
            z,
            theta,
            *pose["root_rotation"],
            *pose["camera_position"],
            *pose["camera_rotation"],
            *pose["root_forward"],
        ]
    ).all() or pose["nav_position"] != [x, z, height]:
        raise ValueError(f"Invalid pose at frame {key}")
    return {
        "frame_id": key,
        "position": [x, z, height],
        "theta": theta,
        "root_position": list(pose["root_position"]),
        "root_rotation": list(pose["root_rotation"]),
        "root_forward": list(pose["root_forward"]),
        "camera_position": list(pose["camera_position"]),
        "camera_rotation": list(pose["camera_rotation"]),
    }


def load_pose(bag, frame):
    """Read a single native avatar pose, including when only media are installed."""
    key = f"{int(frame):04d}"
    data = json.loads((Path(bag) / "0" / "poses.json").read_text())
    return dict(_pose(key, data["frames"][key]), camera=data["camera"]["name"])


class Recording:
    """One <data_dir>/<bag> directory. Native frame IDs may have gaps."""

    def __init__(self, bag, caption_type="realistic"):
        self.bag = Path(bag)
        folder = self.bag / "0"
        mode = MODES[caption_type]
        self.captions = json.loads((folder / f"caption_qwen4_{mode}.json").read_text())
        data = json.loads((folder / "poses.json").read_text())
        self.camera = data["camera"]["name"]
        self.poses = data["frames"]
        self.fps = json.loads((folder / "sceneInfo.json").read_text())["frameRate"]
        self.keys = sorted(self.poses, key=int)
        with np.load(folder / f"embedding_nemotron_{mode}.npz", allow_pickle=False) as f:
            self.vectors = f["embeddings"]
            frame_ids = f["frame_ids"]
        expected = np.asarray([int(k) for k in self.keys])
        if (
            not self.keys
            or self.fps <= 0
            or not np.array_equal(expected, frame_ids)
            or self.vectors.shape != (len(expected), DIM)
            or self.vectors.dtype != np.float32
            or not np.isfinite(self.vectors).all()
            or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1.0, atol=1e-5)
            or [r["start_frame"] for r in self.captions] != self.keys
            or [r["end_frame"] for r in self.captions] != self.keys
        ):
            raise ValueError(f"Frame, caption or embedding mismatch in {self.bag}")
        for key, row in zip(self.keys, self.captions):
            pose = self.poses[key]
            if (
                row["base_position"] != pose["root_position"]
                or row["base_rotation"] != pose["root_rotation"]
                or row["theta"] != pose["theta"]
                or row["time"] != int(key) / self.fps
                or not row["base_caption"].strip()
            ):
                raise ValueError(f"Caption and pose disagree at {key} in {self.bag}")
        self.vectors.flags.writeable = False
        self._index = {k: i for i, k in enumerate(self.keys)}

    def __len__(self):
        return len(self.keys)

    def frame(self, frame_id, start_time=0.0):
        """Look up a native frame ID, independent of its row in the embedding matrix."""
        key = f"{int(frame_id):04d}"
        return self._row(self._index[key], start_time)

    def _row(self, i, start_time):
        key = self.keys[i]
        return dict(
            _pose(key, self.poses[key]),
            recording=self.bag.name,
            camera=self.camera,
            time=start_time + int(key) / self.fps,
            caption=self.captions[i]["base_caption"],
            caption_embedding=self.vectors[i],
            image_path=str(self.bag / "0" / f"Action_{key}_0_normal.png"),
        )

    def observations(self, start_time=0.0):
        """Iterate all captures at their native 5 Hz timestamps."""
        for i in range(len(self)):
            yield self._row(i, start_time)

    def search(self, query_vector, k=5, start_time=0.0):
        """Return the k largest cosine matches as observations ready to replay."""
        if k < 1:
            raise ValueError("k must be positive")
        scores = self.vectors @ _normalize(query_vector)
        return [
            dict(self._row(i, start_time), score=float(scores[i]))
            for i in np.argsort(-scores, kind="stable")[:k]
        ]
