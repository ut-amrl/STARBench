"""Retrieve a STARBench observation and optionally navigate to it through ROS.

    python -m starbench.replay_memory starbench_data/scene4_134e5fdd2ccdea8b --frame 0207
    python -m starbench.replay_memory starbench_data/scene4_134e5fdd2ccdea8b \
        --query "Kitchen sink next to dish soap" --output view.png

For a complete task history pass the starbench_data directory and a task JSON.
Search uses the question text by default. The returned time is in UTC Unix
seconds, as in the evaluator. The live view uses the execution scene and camera
mount. Interactive tasks can switch from a lower camera to a higher one.
Use --prior-only to select a pose from before the execution visit.

    python -m starbench.replay_memory starbench_data --task starbench_tasks/spatial/9b9165cd.json

Without --output, print the matching pose without importing ROS. With --output,
source ROS 1 or ROS 2 and run the VirtualHome bridge before invoking this client.
The scene is reset before navigation. The default is the recorded scene. To
test a remembered pose under another arrangement, pass --in-recording.
"""

import argparse
import json
from pathlib import Path

from .recordings import Recording, encode_query, load_pose, visit_timestamp


def live_image(bag, obs):
    import numpy as np
    from .eval_utils import USE_ROS2, set_virtulhome_scene
    from .tracing import clear_task_trace

    if USE_ROS2:
        import rclpy
        from .action_ros2_utils import navigate
    else:
        import rospy
        from .action_utils import navigate

        rospy.init_node("starbench_replay_memory", anonymous=True)
    graph = (bag / "0" / "graph.json").resolve(strict=True)
    try:
        if not set_virtulhome_scene(str(graph), int(bag.name.split("_")[0][5:])):
            raise RuntimeError(f"Could not load {graph}")
        response = navigate(obs["position"], obs["theta"])
        if response is None or not response.success or len(response.pano_images) != 1:
            raise RuntimeError("Expected one mounted-camera navigation result")
        msg = response.pano_images[0]
        if msg.encoding != "bgr8" or msg.step < msg.width * 3:
            raise ValueError(f"Unexpected image encoding or row length: {msg.encoding}, {msg.step}")
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        return rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3).copy()
    finally:
        clear_task_trace("NO_TASK")
        if USE_ROS2 and rclpy.ok():
            rclpy.shutdown()


def retrieve_task(data_dir, task, query_vector, mode, visit=None, *, prior_only=False):
    """Select an observation by similarity only. Never use the target's identity."""
    visits = task["bag_time_mapping"]
    if [entry[0] for entry in visits] != task["bagnames"]:
        raise ValueError("Inconsistent recording names and visit times")
    if prior_only:
        if visit is not None:
            raise ValueError("Specify an individual visit or search all earlier visits")
        if len(visits) < 2:
            raise ValueError("This task has no prior visits")
        # A repeated recording can still appear in the earlier visit stream.
        visits = visits[:-1]
    if visit is not None and visit not in range(len(visits)):
        raise IndexError("Visit is outside this task history")
    best = None
    seen = set()
    for i, (name, stamp) in enumerate(visits):
        # Repeated visits have exactly the same vectors. A tie resolves to
        # the earliest occurrence, matching the sorted observation stream.
        if (visit is not None and visit != i) or name in seen:
            continue
        seen.add(name)
        if Path(name).name != name or not name.startswith("scene"):
            raise ValueError(f"Invalid recording name {name}")
        rec = Recording(data_dir / name, mode)
        (obs,) = rec.search(query_vector, k=1, start_time=visit_timestamp(*stamp))
        if best is None or obs["score"] > best["score"]:
            best = dict(obs, visit=i, visit_start=stamp)
    if best is None or task["execution_bagname"] != task["bagnames"][-1]:
        raise ValueError("Missing or inconsistent execution visit")
    return best, data_dir / task["execution_bagname"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", type=Path, help="A bag, or the starbench_data directory with --task")
    parser.add_argument("--task", type=Path, help="Search the visits in this STARBench task JSON")
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--visit", type=int, help="Limit a task search to one zero-based visit index")
    window.add_argument(
        "--prior-only", action="store_true", help="Search only the visits before the execution visit"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frame", type=int, help="Native frame number from poses.json")
    selection.add_argument("--query", help="Search captions using the Nemotron query encoder")
    parser.add_argument("--mode", default="realistic", choices=("realistic", "oracle"))
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:18424", help="Nemotron /v2/embed server base URL"
    )
    parser.add_argument(
        "--in-recording", type=Path, help="Navigate in another recording of the same apartment"
    )
    parser.add_argument(
        "--output", type=Path, help="Request a live mounted-camera image and write it to this file"
    )
    args = parser.parse_args()
    target = args.in_recording or args.recording
    if args.in_recording and not args.output:
        parser.error("Use --in-recording with --output")
    if (args.visit is not None or args.prior_only) and not args.task:
        parser.error("Visit filters require --task")
    if args.task:
        if args.in_recording or args.frame is not None:
            parser.error("--task selects the execution recording and searches by text")
        task = json.loads(args.task.read_text())
        query = args.query or task["tasks"][0]["task"]
        obs, target = retrieve_task(
            args.recording,
            task,
            encode_query(query, args.endpoint),
            args.mode,
            args.visit,
            prior_only=args.prior_only,
        )
        obs.update(task_path=str(args.task), query=query, execution_recording=target.name)
        del obs["caption_embedding"]
    elif args.frame is not None:
        obs = load_pose(args.recording, args.frame)
        obs["recording"] = args.recording.name
    elif args.query:
        bag = Recording(args.recording, args.mode)
        (obs,) = bag.search(encode_query(args.query, args.endpoint), k=1)
        del obs["caption_embedding"]
    else:
        parser.error("Provide a frame, a query or a task")
    if target.name.split("_")[0] != obs["recording"].split("_")[0]:
        parser.error("A pose can only be replayed in the same apartment")
    if args.output:
        import cv2

        if args.output.exists():
            parser.error(f"Choose a new output image path. {args.output} already exists.")
        image = live_image(target, obs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), image):
            raise OSError(f"Could not save {args.output}")
        obs.update(live_recording=target.name, live_image=str(args.output))
        target_poses = target / "0" / "poses.json"
        if target_poses.is_file():
            obs["live_camera"] = json.loads(target_poses.read_text())["camera"]["name"]
    print(json.dumps(obs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
