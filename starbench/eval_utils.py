import os
import csv
import glob
from pathlib import Path
import json
import re
import sys
import importlib
import importlib.util
from typing import Any

from .recordings import Recording, visit_timestamp

ROS_VERSION = os.environ.get("ROS_VERSION", "").strip()
if ROS_VERSION == "2":
    USE_ROS2 = True
elif ROS_VERSION == "1":
    USE_ROS2 = False
else:
    USE_ROS2 = importlib.util.find_spec("rclpy") is not None

_ros2_ctx = {"inited": False, "node": None}


def _ensure_ros2_node() -> Any:
    import rclpy
    if not _ros2_ctx["inited"]:
        if not rclpy.ok():
            rclpy.init(args=None)
        _ros2_ctx["inited"] = True
    if _ros2_ctx["node"] is None:
        _ros2_ctx["node"] = rclpy.create_node("eval_utils")
    return _ros2_ctx["node"]


def _set_virtualhome_scene_ros2(graph_path: str, scene_id: int = None) -> bool:
    import rclpy
    from amrl_msgs.srv import ChangeVirtualHomeGraphSrv
    node = _ensure_ros2_node()
    service_name = "/moma/change_virtualhome_graph"
    client = node.create_client(ChangeVirtualHomeGraphSrv, service_name)
    while not client.wait_for_service(timeout_sec=1.0):
        node.get_logger().info(f"Waiting for service {service_name}...")

    request = ChangeVirtualHomeGraphSrv.Request()
    request.graph_path = graph_path
    if scene_id is not None:
        request.scene_id = scene_id

    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future)
    if future.exception() is not None:
        print("Service call failed:", future.exception())
        return False
    response = future.result()
    return bool(response.success)

def set_virtulhome_scene(graph_path: str, scene_id: int = None) -> bool:
    """
    Set the virtual home scene by changing the graph.
    """
    graph_path = str(Path(graph_path).resolve())
    if USE_ROS2:
        return _set_virtualhome_scene_ros2(graph_path=graph_path, scene_id=scene_id)

    import rospy
    from amrl_msgs.srv import ChangeVirtualHomeGraphSrv, ChangeVirtualHomeGraphSrvRequest
    rospy.wait_for_service("/moma/change_virtualhome_graph", timeout=10)
    try:
        change_graph_service = rospy.ServiceProxy("/moma/change_virtualhome_graph", ChangeVirtualHomeGraphSrv)
        request = ChangeVirtualHomeGraphSrvRequest()
        request.graph_path = graph_path
        if scene_id is not None:
            request.scene_id = scene_id
        response = change_graph_service(request)
        return response.success
    except rospy.ServiceException as e:
        print("Service call failed:", e)
        return False
    
def import_ros_service_module():
    """
    Dynamically adds the virtualhome demo folder to sys.path 
    and imports the module.
    """
    # 1. Get the path of the current file (eval_utils.py)
    current_file = Path(__file__).resolve()
    
    # 2. Go up the tree to find the Project Root. 
    # Based on your image: outputs_test -> evaluation -> ROOT
    project_root = current_file.parents[2] 
    
    # 3. Construct path to the demo folder
    # Structure: root/virtualhome/virtualhome/demo
    demo_path = os.path.join(project_root, "virtualhome", "virtualhome", "demo")
    
    if not os.path.exists(demo_path):
        raise FileNotFoundError(f"Could not find virtualhome demo path at: {demo_path}")

    # 4. Add to sys.path so Python can find 'start_ros_service' AND its sibling 'ros_utils'
    sys.path.append(str(demo_path))
    
    # 5. Import the module
    return importlib.import_module("start_ros2_service" if USE_ROS2 else "start_ros_service")

class BaseRobot:
    def __init__(self, actions):
        self.actions = actions
        self.action_trace = []

    def on_action(self, rec: dict):
        self.action_trace.append(rec)

    def run(self, task):
        raise NotImplementedError

class Evaluator:
    def __init__(self, 
                 agent_name: str,
                 benchmark_dir: str, 
                 data_dir: str, 
                 output_dir: str, 
                 task_file: str, 
                 caption_type: str,
                 captioner_type: str,
                 task_families: list = ["visible", "interactive", "common_sense"],
                 task_types: list = ["class_based", "attribute_based", "spatial", "spatial_temporal", "spatial_frequentist"],
                 force_rerun: bool = False,
                 task_uids_to_include: list = None # If specified, only include tasks with these uids
    ):
        """
        Initialize the Evaluator with configuration parameters and load metadata.
        Args:
            benchmark_dir (str): Path to the benchmark directory containing task definitions
            data_dir (str): Path to the directory containing evaluation data
            output_dir (str): Path to the directory where evaluation results will be saved
            task_file (str): Path to the task configuration file
            task_families (list): ["visible", "interactsive", "common_sense"] 
            task_types (list): ["class_based", "attribute_based", "spatial", "spatial_temporal", "spatial_frequentist"]
            caption_type (str): "oracle" or "realistic" caption type
            captioner_type (str): "gpt4o", "molmo" or "qwen4" captioner type
            force_rerun (bool): Whether to force re-running evaluations even if results exist
        Sets up the evaluator instance by storing configuration parameters and loading
        both task metadata and data metadata based on the provided parameters.
        """
        
        self.benchmark_dir = benchmark_dir
        if not os.path.exists(benchmark_dir):
            raise FileNotFoundError(f"Benchmark directory not found: {benchmark_dir}")
        self.data_dir = data_dir
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        self.task_file = task_file
        if not os.path.exists(task_file):
            raise FileNotFoundError(f"Task file not found: {task_file}")
        
        self.task_families = task_families
        self.task_types = task_types
        
        self.caption_type = caption_type
        if caption_type not in ["oracle", "realistic"]:
            raise ValueError(f"Invalid caption_type: {caption_type}. Must be 'oracle' or 'realistic'.")
        self.captioner_type = captioner_type
        if captioner_type not in ["gpt4o", "molmo", "qwen4"]:
            raise ValueError(f"Invalid captioner_type: {captioner_type}. Must be 'gpt4o', 'molmo' or 'qwen4'.")
        
        self.force_rerun = force_rerun
        
        self.task_metadata = Evaluator.load_task_metadata(
            task_file_path=self.task_file, 
            benchmark_dir=self.benchmark_dir,
            task_families=self.task_families,
            task_types=self.task_types,
            task_uids_to_include=task_uids_to_include
        )
        self.data_metadata = Evaluator.load_data_metadata(
            data_dir=self.data_dir,
            caption_type=self.caption_type,
            captioner_type=self.captioner_type
        )
        
        self.agent_name = agent_name
        
        if self.force_rerun:
            for task_type, task_paths in self.task_metadata.items():
                for task_path in task_paths:
                    task_id = Path(task_path).stem
                    results_dir = os.path.join(self.output_dir, task_type, task_id)
                    # Patterns to match
                    patterns = [
                        f"results_{self.agent_name}_*.json",
                        f"{self.agent_name}_*.log"
                    ]
                    if os.path.exists(results_dir):
                        for pattern in patterns:
                            files_to_delete = glob.glob(os.path.join(results_dir, pattern))
                            for f in files_to_delete:
                                try:
                                    os.remove(f)
                                    print(f"🗑️ Deleted: {f}")
                                except Exception as e:
                                    print(f"⚠️ Failed to delete {f}: {e}")
        
        self._task_indices = self._all_task_paths()
                                    
    def __len__(self):
        """Returns the total number of tasks across all groups."""
        total_tasks = 0
        for task_list in self.task_metadata.values():
            total_tasks += len(task_list)
        return total_tasks
    
    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for Evaluator with {len(self)} tasks.")
        task_t, task_path = self._task_indices[idx]
        task_m = json.loads(Path(task_path).read_text())
        if len(task_m["tasks"]) != 1:
            raise ValueError(f"Expected one task in {task_path}")
        if task_m["bagnames"] != [m[0] for m in task_m["bag_time_mapping"]]:
            raise ValueError(f"Misaligned recording names and timestamps in {task_path}")

        # A recording may occur several times. Decode it once, then create
        # observations at *each* occurrence's timestamp in the original order.
        obs_stream = []
        recordings = {}
        for dataname, (date, clock) in task_m["bag_time_mapping"]:
            start = visit_timestamp(date, clock)
            if dataname not in self.data_metadata:
                raise FileNotFoundError(f"Missing {self.captioner_type} {self.caption_type} captions for {dataname}")
            bag = Path(self.data_dir) / dataname
            if self.captioner_type == "qwen4":
                if dataname not in recordings:
                    recordings[dataname] = Recording(bag, self.caption_type)
                obs_stream.extend(recordings[dataname].observations(start))
                continue

            # Preserve the legacy clock and schema for the v1 captions.
            rows = json.loads(Path(self.data_metadata[dataname]).read_text())
            for i, row in enumerate(rows):
                x, height, z = row["base_position"]
                frame = row["start_frame"]
                obs_stream.append({
                    "time": start + float(i), "position": [x, z, height],
                    "caption": row["base_caption"], "caption_embedding": row["base_caption_embedding"],
                    "image_path": str(bag / "0" / f"Action_{frame}_0_normal.png"),
                })

        task = task_m["tasks"][0]
        
        task_desc = task["task"]
        target_obj_cls = task["instance_class"]
        if task_t != "common_sense":
            target_obj_uid = task["instance_name"]
        else:
            target_obj_uid = None
        
        bagname_current = task["bagname_current"]
        match = re.match(r'scene(\d+)_', bagname_current)
        if match:
            scene_id = int(match.group(1))
        else:
            raise ValueError(f"Could not extract scene ID from bagname: {bagname_current}")
        graph_path = os.path.join(self.data_dir, bagname_current, "0", "graph.json")
        
        if task_t == "common_sense":
            task_family = "common_sense"
            task_type = None
        elif "interactive" in task_t:
            task_family = "interactive"
            task_type = task_t.replace("_interactive", "")
        else:
            task_family = "visible"
            task_type = task_t
            
        task_uid = Path(task_path).stem
        return {
            "task_uid": task_uid,
            "obs_stream": obs_stream,
            "task_desc": task_desc,
            "target_obj_cls": target_obj_cls,
            "target_obj_uid": target_obj_uid,
            "scene_id": scene_id,
            "graph_path": graph_path,
            "task_family": task_family,
            "task_type": task_type,
        }
        
    def _all_task_paths(self):
        paths = []
        for task_t, task_list in self.task_metadata.items():
            for task_path in task_list:
                paths.append((task_t, task_path))
        return paths
                
    @staticmethod
    def load_task_metadata(
        task_file_path: str, 
        benchmark_dir: str, 
        task_families: list = ["visible", "interactive", "common_sense"], 
        task_types: list = ["class_based", "attribute_based", "spatial", "spatial_temporal", "spatial_frequentist"],
        task_uids_to_include: list = None
    ):
        
        # 1. Initialize allowed keys based on input arguments
        task_groups = []
        if "visible" in task_families and task_types:
            task_groups += task_types
        if "interactive" in task_families and task_types:
            task_groups += [f"{task_type}_interactive" for task_type in task_types]
        if "common_sense" in task_families:
            task_groups += ["common_sense"]
            
        # Initialize dict with specific allowed keys to ensure we only load what is requested
        task_dict = {k: [] for k in task_groups}
            
        # 2. Read CSV
        if not os.path.exists(task_file_path):
            raise FileNotFoundError(f"Task summary file not found: {task_file_path}")
            
        with open(task_file_path, newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                uid = row["task_uid"]
                if task_uids_to_include is not None and uid not in task_uids_to_include:
                    continue
                family = row["task_family"]
                key = "common_sense" if family == "common_sense" else row["task_type"]
                if family == "interactive":
                    key += "_interactive"
                if key in task_dict:
                    task_dict[key].append(os.path.join(benchmark_dir, key, f"{uid}.json"))
        return task_dict
    
    @staticmethod
    def load_data_metadata(data_dir: str, caption_type: str, captioner_type: str):
        """_summary_

        Args:
            data_dir (str): path to data directory
            caption_type (str): "gt" (for oracle) or "caption" (for realistic)
            captioner_type (str): "gpt4o", "molmo" or "qwen4"

        Returns:
            dict: mapping from dataname to metadata files
        """
        caption_t = "gt" if caption_type == "oracle" else "nframe1"
        
        result = {}
        for dataname in os.listdir(data_dir):
            data_path = os.path.join(data_dir, dataname)
            if not os.path.isdir(data_path):
                continue  # skip non-directory entries
            simulation_data_dir = os.path.join(data_path, "0")

            caption_file = os.path.join(simulation_data_dir, f"caption_{captioner_type}_{caption_t}.json")
            if os.path.exists(caption_file):
                result[dataname] = caption_file
        return result
    
    def before_evaluate_one_task(self, task: dict):
        if not set_virtulhome_scene(graph_path=task["graph_path"], scene_id=task["scene_id"]):
            raise RuntimeError(f"Failed to set VirtualHome scene for scene_id: {task['scene_id']}. Please make sure the VirtualHome simulator is running and the graph path is correct.")
    
    def after_evaluate_one_task(self, task: dict, result: dict):
        return task["target_obj_uid"] == result.get("picked_obj", "")
    
    def evaluate_one_task(self, robot: BaseRobot, task: dict):
        """
        Evaluate a single task. This method must be implemented by subclasses.
        
        Args:
            task (dict): Task dictionary containing task information
            
        Raises:
            NotImplementedError: This method must be overridden by subclasses
        """
        raise NotImplementedError("Subclasses must implement evaluate_one_task method")
    
    def evaluate(self, robot: BaseRobot):
        """
        Evaluate all tasks in the evaluator.
        """
        from tqdm import tqdm
        n_success = 0
        n_evaluated = 0
        for task in tqdm(self, total=len(self), desc="Evaluating tasks"):
            self.before_evaluate_one_task(task)
            result = self.evaluate_one_task(robot, task)
            success = self.after_evaluate_one_task(task, result)
            n_success += int(success)
            n_evaluated += 1
            success_rate = n_success / n_evaluated * 100
            tqdm.write(f"Success rate so far: {success_rate:.1f}% ({n_success}/{n_evaluated})")
            