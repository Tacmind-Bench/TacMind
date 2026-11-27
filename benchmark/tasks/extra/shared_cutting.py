"""All-seam food variants in Extra8's accepted GSmini cutting scene.

Only food bodies and their cohesion graph vary. The existing knife, sleeve,
board, robot, sensors, cameras and in-hand reset are reused without retuning.
"""

from copy import deepcopy
import json
import math

from benchmark.tasks.extra.scene_assets import SOURCE
from benchmark.tasks.extra.cutting import CuttingRuntime, cut_gate, cutting_goal, point_velocity

PREFIX = "shared_cutting_"
FAST_CONTACT_FOODS = {'cucumber_6', 'carrot'}
FAST_STROKE_FOODS = FAST_CONTACT_FOODS | {'baguette_2', 'cucumber_7'}
GATE_FIELDS = ("plane_distance_m", "flesh_distance_m", "normal_alignment",
               "edge_height_m", "release_height_m", "minimum_height_m",
               "food_speed_m_s", "blade_vz_m_s", "contact_force_n", "grasped")


def motion_recipe(food):
    """Keep the validated baguette stroke; use the lowest edge and force feedback for other foods."""
    if food == "baguette_1":
        return "straight-press"
    return "deep-seam-contact"


def contact_command(recipe, offset, contact_stage, gate):
    """Bound lateral progress and avoid driving a rigid cap from above."""
    if recipe == "deep-seam-contact":
        contact_stage |= (gate["edge_height_m"]
                          < gate["release_height_m"]-.0005)
        if contact_stage:
            contact = gate["contact_force_n"]
            if contact < .08:
                offset = min(.0048, offset+.0001)
            elif contact > .3:
                offset = max(0., offset-.0001)
    return offset, contact_stage


def food_manifest(food):
    path = SOURCE / "robobench/suites/cutting/assets" / food / "manifest.json"
    return json.loads(path.read_text())


def food_pairs(manifest):
    """Original grid-neighbour welds, including both axes of a dice task."""
    pieces = [(i, meta) for i, meta in enumerate(manifest["pieces"]) if meta is not None]
    by_cell = {tuple(meta["cell"]): k for k, (_, meta) in enumerate(pieces)}
    pairs = []
    for a, (_, meta) in enumerate(pieces):
        ci, cj = meta["cell"]
        for axis, neighbour, index in ((0, (ci+1, cj), ci), (1, (ci, cj+1), cj)):
            if neighbour in by_cell:
                b = by_cell[neighbour]
                ca, cb = meta["centroid"], pieces[b][1]["centroid"]
                point = [(ca[d]+cb[d])/2 for d in range(3)]
                point[axis] = manifest[("planes_x", "planes_y")[axis]][index]
                pairs.append(dict(a=a, b=b, axis=axis, point=point))
    return pairs


def resolve_task(original, template):
    """Resolve one source food in the unchanged Extra8 non-food scene."""
    source = original["source"]
    food = source["variant"]
    manifest = food_manifest(food)
    pairs = food_pairs(manifest)
    task = deepcopy(template)
    task["task_id"] = original["task_id"]
    task["task_name"] = original["task_name"]
    task["source"] = deepcopy(source)
    task["language_instruction"] = original["language_instruction"].replace(
        "Grasp the knife and ", "Use the knife held in the gripper to ")
    task["scene_template"] = {"suite": "tac_extra", "task_id": 8}
    task["reset_contract"]["anchor_m"] = deepcopy(template["objects"]["mechanism"]["initial_position"])
    pieces = [(i, m) for i, m in enumerate(manifest["pieces"]) if m is not None]
    names = ["mechanism" if k == len(pieces)//2 else f"piece_{i}" for k, (i, _) in enumerate(pieces)]
    # Preserve the source food preset: bananas rest on their side; other scans
    # retain their authored flat-bottom orientation and original dimensions.
    banana = food == "banana" or food.startswith("banana_")
    quat = [2**-.5, 2**-.5, 0., 0.] if banana else [1., 0., 0., 0.]
    rotate = (lambda v: [v[0], -v[2], v[1]]) if banana else (lambda v: list(v))
    bounds = manifest["bounds"]
    min_z = bounds[0][1] if banana else bounds[0][2]
    z = task["episode_config"]["board_top_m"] + .001 - min_z
    board_x, board_y, _ = template["objects"]["board"]["initial_position"]
    if food == "banana_2":
        # This scan's origin is offset from the middle of its long axis.
        center_x, center_y, _ = rotate([(lo + hi) / 2 for lo, hi in zip(*bounds)])
        board_x -= center_x
        board_y -= center_y
    specimen = template["objects"]["piece_0"]
    objects = {}
    for name, (index, meta) in zip(names, pieces):
        spec = deepcopy(specimen)
        center = meta["centroid"]
        position = rotate(center)
        position[0] += board_x
        position[1] += board_y
        position[2] += z
        spec.update(type=f"{PREFIX}{food}_{index}", initial_position=position,
                    initial_quat=quat, initial_region=f"{name}_region",
                    view_bounds_local_m=[[b[d]-center[d] for d in range(3)] for b in bounds])
        objects[name] = spec
    objects.update({name: task["objects"][name] for name in ("knife", "board")})
    task["objects"] = objects
    task["visual_profile"]["materials"] = {k:v for k,v in task["visual_profile"]["materials"].items()
                                             if k in objects or k in task["fixtures"]}
    cfg = task["episode_config"]
    # Original all-plane tasks retain their 1800 s budget; Extra8/9 are unchanged.
    cfg.update(food=food, shared_scene=True, food_names=names, food_piece_indices=[i for i, _ in pieces],
               food_pairs=pairs,
               original_task_type=source["scene"], timeout_s=original["episode_config"]["timeout_s"],
               cut_plane_index=0, cutting_model="shared-scene-contact-gated-all-seams-v1",
               shared_controller=motion_recipe(food),
               depth_past_center_m=0. if source["scene"] == "dice" or banana or food.startswith("carrot") else .01)
    goal = task["goals"][0]
    goal.update(required_cuts=len(pairs), target_pieces=len(pieces), plane_index=None,
                board_membership_measure="source-body-root")
    del goal["minimum_separation_m"]
    task["goals"][0] = cutting_goal(task)
    task["physical_design"] = (
        "User-requested Extra8 scene reuse. Original food meshes and collision geometry are referenced unchanged. "
        "All original x/y grid-neighbour cohesion joints must be physically cut. Board membership retains the "
        "pinned source grader's body-root footprint/above-board test; mesh penetration remains diagnostic. "
        "The accepted knife/sleeve, board, sensors and physical in-hand reset are reused. No episode pose writes or attachments.")
    return task


def food_asset(asset_type):
    """A hierarchy-only entry layer; keep the source collision vertices intact."""
    import os

    from benchmark.catalog import ASSETS
    from benchmark.tasks.extra.scene_assets import asset_path, staged_usd
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    food, index = asset_type.removeprefix(PREFIX).rsplit("_", 1)
    source = asset_path(SOURCE / "robobench/suites/cutting/assets" / food / f"piece_{int(index)}.usd")
    if not source.is_file():
        raise FileNotFoundError(source)
    output = ASSETS / "objects" / asset_type / f"{asset_type}.usda"
    reference = os.path.relpath(source.resolve(), output.parent)
    if output.is_file():
        layer = Sdf.Layer.OpenAsAnonymous(str(output))
        body = layer.GetPrimAtPath("/Asset/Piece")
        if body and list(body.referenceList.GetAddedOrExplicitItems()) == [Sdf.Reference(reference)]:
            return output
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_usd(output) as temporary:
        stage = Usd.Stage.CreateNew(str(temporary))
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, "Z")
        root = UsdGeom.Xform.Define(stage, "/Asset")
        stage.SetDefaultPrim(root.GetPrim())
        body = stage.DefinePrim("/Asset/Piece", "Xform")
        body.GetReferences().AddReference(reference)
        UsdPhysics.MassAPI.Apply(body).CreateDensityAttr(900.)
        stage.GetRootLayer().Save()
    return output


class SharedCuttingRuntime(CuttingRuntime):
    """Extra8 physical grasp/cut feedback, generalized to the original food graph."""

    def __init__(self, env):
        import numpy as np

        self.env, self.config = env, env.task["episode_config"]
        self.manifest = food_manifest(self.config["food"])
        self.names = self.config["food_names"]
        self.centroids = np.array([self.manifest["pieces"][i]["centroid"]
                                   for i in self.config["food_piece_indices"]])
        self.pairs = self.config["food_pairs"]
        seams = [(pair["a"], pair["b"], pair["point"]) for pair in self.pairs]
        self._initialize_pieces("pair", seams)

    def reset(self):
        self._reset_cut_history()
        self.active_pair = 0
        self.gates = [[0.]*len(GATE_FIELDS) for _ in self.joints]
        self.gate_valid = [False]*len(self.joints)

    def aim(self, index=None):
        import numpy as np
        index = self.active_pair if index is None else index
        pair = self.pairs[index]
        p, frame = self.pose(self.pieces[pair["a"]])
        local = np.array(pair["point"])
        return p+frame.apply(local-self.centroids[pair["a"]]), frame

    def update(self):
        import numpy as np
        env = self.env
        grasped = self.grasp_load_path()["valid"]
        kp, kr = self.pose(self.knife)
        self.tool_lifted |= bool(grasped and kp[2]>self.knife_reset_z+.03)
        if env._resetting:
            return
        edges = kp + kr.apply(self.edge_local)
        blade_normal = kr.apply([0.,0.,1.])
        velocity = self.knife.data.root_lin_vel_w[0].cpu().numpy()
        omega = self.knife.data.root_ang_vel_w[0].cpu().numpy()
        com = self.knife.data.root_com_pos_w[0].cpu().numpy()
        force = env.scene["knife_food_contact"].data.force_matrix_w_history[0, :, 0].norm(dim=-1)
        board_p, board_r = self.pose(env.scene["board"])
        board_top = float((board_p+board_r.apply([0.,0.,.012]))[2])
        self.gate_valid = [False]*len(self.joints)
        for index, pair in enumerate(self.pairs):
            if self.cut[index]:
                continue
            aim, frame = self.aim(index)
            nearest = edges[np.linalg.norm(edges[:,:2]-aim[:2],axis=1).argmin()]
            world_to_piece = frame.inv()
            delta = world_to_piece.apply(nearest-aim)
            normal = world_to_piece.apply(blade_normal)
            axis = pair["axis"]
            # Each seam needs actual force against one of its own two pieces.
            contact = float((force[:,pair["a"]]+force[:,pair["b"]]).max())
            gate = dict(plane_distance_m=float(delta[axis]), flesh_distance_m=float(delta[1-axis]),
                normal_alignment=float(normal[axis]), edge_height_m=float(nearest[2]),
                release_height_m=max(float(aim[2])-self.config["depth_past_center_m"],board_top+.0015),
                minimum_height_m=board_top-.0002,
                food_speed_m_s=max(float(self.pieces[i].data.root_lin_vel_w[0].norm()) for i in (pair["a"],pair["b"])),
                blade_vz_m_s=float(point_velocity(velocity,omega,nearest,com)[2]),
                contact_force_n=contact,grasped=bool(grasped and self.tool_lifted))
            self.gates[index] = [float(gate[name]) for name in GATE_FIELDS]
            self.gate_valid[index] = True
            if index==self.active_pair:
                self.last_gate=gate
            if cut_gate(**gate,config=self.config):
                self.joints[index].GetJointEnabledAttr().Set(False)
                self.cut[index]=True

    def metrics(self):
        from scipy.cluster.hierarchy import DisjointSet

        board_position, board_rotation = self.pose(self.env.scene["board"])
        world_to_board = board_rotation.inv()
        metrics, poses, _ = self._measure_cut(board_position, world_to_board)
        # Source slice/dice goals grade body roots on the board.
        centers = world_to_board.apply([position - board_position for position, _ in poses])
        on_board = (abs(centers[:, 0]) < .23) & (abs(centers[:, 1]) < .17) & (centers[:, 2] > .012)
        components = DisjointSet(range(len(self.pieces)))
        for cut, pair in zip(self.cut, self.pairs):
            if not cut:
                components.merge(pair["a"], pair["b"])
        metrics.update(target_plane_released=all(self.cut), pieces_count=components.n_subsets,
                       all_pieces_on_board=bool(on_board.all()))
        return metrics


def execute(env,motion):
    """Lift, physically cut every seam, finish each stroke, withdraw and settle."""
    import numpy as np
    from benchmark.tasks.extra.gsmini import _lift_tool, _wait_for
    from benchmark.tasks.success import GoalNotReached

    from scipy.spatial.transform import Rotation

    runtime=env.cutting
    quaternion=None
    recipe=runtime.config["shared_controller"]
    _,frame=runtime.aim(0)
    normal=frame.apply([1.,0.,0.])
    yaw=math.atan2(normal[1],normal[0])+math.pi/2
    env.expert_phase=0
    _lift_tool(env,motion,yaw)
    edge_index=(abs(runtime.edge_local[:,0]-.1).argmin()
                if recipe=="straight-press" else runtime.edge_world()[:,2].argmin())
    edge_local=runtime.edge_local[edge_index]
    def move_edge(target, duration, edge):
        tcp=env.scene["ee_frame"].data.target_pos_w[0,0].cpu().numpy()
        # A yaw change rotates the tool lever too, including the nominal
        # top-down grasp. Solve for the edge point in the desired hand frame.
        current=runtime.rotation(env.scene["ee_frame"].data.target_quat_w[0,0].cpu().tolist())
        desired=runtime.rotation(quaternion if quaternion is not None else
                                 [0.,math.cos(yaw/2),math.sin(yaw/2),0.])
        goal=np.asarray(target)-desired.apply(current.inv().apply(edge-tcp))
        motion.move(goal,yaw,duration=duration,quaternion=quaternion)
    # Score light ends/corners while the original food graph supports them.
    # Every original seam and the native physical cut gates remain required.
    food=runtime.config["food"]
    if food=="carrot":
        descent_lead=.00225
    elif food in {"banana","parsnip"}:
        descent_lead=.002
    elif food=="baguette_1":
        descent_lead=.004
    elif food=="zucchini_1":
        descent_lead=.0025
    else:
        descent_lead=.005
    fast_stroke=food in FAST_STROKE_FOODS
    completed_score=food in {"banana","baguette_1","parsnip","potato","zucchini_1"}
    short_transfers=food in {"cucumber_7","banana","baguette_1","parsnip","potato","zucchini_1"}
    ordered_plane_stroke=food in {"banana","banana_2","banana_4","bread_loaf","carrot_2",
                                  "carrot_purple","cucumber_7","parsnip","sweet_potato"}
    # Cut the near parsnip seam before removing its support lets it roll
    # toward the arm and forces a folded approach posture.
    small_first=food=="tomato" or (ordered_plane_stroke and food!="parsnip")
    follow_plane=food in {"carrot","banana_1"} or ordered_plane_stroke
    plane_feedback=food=="lotus_root"
    order=list(range(len(runtime.pairs)))
    if small_first:
        masses=[float(piece.data.default_mass.sum()) for piece in runtime.pieces]
        order.sort(key=lambda i:masses[runtime.pairs[i]["a"]]+masses[runtime.pairs[i]["b"]])
        print(f"[SHARED CUT ORDER] {order}",flush=True)
    if food=="potato":
        groups={}
        for index in order:
            pair=runtime.pairs[index]
            groups.setdefault((pair["axis"],round(pair["point"][pair["axis"]],6)),[]).append(index)
        leaders=[]
        for (axis,_),indices in sorted(groups.items(),key=lambda item:(-item[0][0],item[0][1])):
            leaders.append((min if axis==0 else max)(indices,key=lambda i:runtime.pairs[i]["point"][1-axis]))
        order=leaders+[i for i in order if i not in leaders]
    for index in order:
        pair=runtime.pairs[index]
        if runtime.cut[index]:
            continue
        runtime.active_pair=index
        aim,frame=runtime.aim()
        normal=frame.apply([1.,0.,0.] if pair["axis"]==0 else [0.,1.,0.])
        desired=math.atan2(normal[1],normal[0])+math.pi/2
        desired=yaw+(desired-yaw+math.pi/2)%math.pi-math.pi/2
        tcp=env.scene["ee_frame"].data.target_pos_w[0,0].cpu().numpy()
        current=runtime.rotation(env.scene["ee_frame"].data.target_quat_w[0,0].cpu().tolist())
        kp,kr=runtime.pose(runtime.knife)
        lever=current.inv().apply(kp+kr.apply(edge_local)-tcp)
        reference=np.asarray(runtime.reset_grip_expected)
        candidates=(desired,desired+math.pi if desired<yaw else desired-math.pi)
        def reach_cost(angle):
            rotation=runtime.rotation([0.,math.cos(angle/2),math.sin(angle/2),0.])
            wrist=aim-rotation.apply(lever)
            return np.linalg.norm(wrist[:2]-reference[:2])
        desired=min(candidates,key=reach_cost)
        env.expert_phase=1
        # The preceding control step measured the entire food assembly for the success monitor.
        clearance=env.progress.result["metrics"]["knife_clearance_m"]
        if clearance < .05 and not short_transfers:
            motion.move(tcp+[0.,0.,.05-clearance],yaw,duration=2.,quaternion=quaternion)
        yaw=desired
        current=runtime.rotation(env.scene["ee_frame"].data.target_quat_w[0,0].cpu().tolist())
        knife_position,knife=runtime.pose(runtime.knife)
        nominal=runtime.rotation([0.,math.cos(yaw/2),math.sin(yaw/2),0.])
        world_to_hand=current.inv()
        predicted=(nominal*world_to_hand*knife).apply([0.,0.,1.])
        target_normal=normal if np.dot(normal,predicted)>=0 else -normal
        quaternion=None
        alignment_degrees=12. if food in {"tomato","lotus_root"} else 2.
        if np.dot(predicted,target_normal)<math.cos(math.radians(alignment_degrees)):
            correction,_=Rotation.align_vectors([target_normal],[predicted])
            x,y,z,w=(correction*nominal).as_quat()
            quaternion=[w,x,y,z]
            print(f"[SHARED TILT] pair={index} correction_deg={math.degrees(correction.magnitude()):.3f}",flush=True)
        # Place every blade-edge sample above the actual food before descent.
        desired_hand=runtime.rotation(quaternion) if quaternion is not None else nominal
        desired_knife=desired_hand*world_to_hand*knife
        edge_offsets=desired_knife.apply(runtime.edge_local-edge_local)[:,2]
        edges=knife_position+knife.apply(runtime.edge_local)
        food_top=float(edges[:,2].min()-env.progress.result["metrics"]["knife_clearance_m"])
        approach=aim.copy()
        approach[2]=max(aim[2]+.005,food_top+.010-float(edge_offsets.min()))
        move_edge(approach,3.,edges[edge_index])
        env.expert_phase=2
        floor=runtime.config["board_top_m"]+.001
        command_offset=(.002 if food=="baguette_1" else .0015) if recipe=="straight-press" else 0.
        contact_stage=False
        plane_correction=0.
        board_recoveries=0
        recovery_z=None
        # The final banana seam remains in contact while progressing slowly.
        # Allow that physical stroke to finish without changing the cut gate.
        kp,kr=runtime.pose(runtime.knife)
        edge=kp+kr.apply(edge_local)
        stroke_z=float(edge[2])
        for _ in range(400 if food == "banana" else 240):
            if runtime.cut[index]:
                break
            kp,kr=runtime.pose(runtime.knife);edge=kp+kr.apply(edge_local)
            aim,live_frame=runtime.aim()
            gate=runtime.last_gate
            if recovery_z is not None and gate["edge_height_m"]>=gate["minimum_height_m"]+.002:
                recovery_z=None
            if (recovery_z is None and gate["edge_height_m"]<=floor and gate["blade_vz_m_s"]>=0.
                    and gate["contact_force_n"]>=runtime.config["knife_food_contact_threshold_n"]):
                board_recoveries+=1
                if board_recoveries>3:
                    raise GoalNotReached(f"Knife repeatedly reached the board before pair {index} released: {gate}")
                recovery_z=float(edge[2])+.005
                print(f"[SHARED BOARD RECOVERY] pair={index} count={board_recoveries}",flush=True)
            target=aim.copy()
            clearance=env.progress.result["metrics"]["knife_clearance_m"]
            increment=min(.004,clearance-.006) if clearance>.008 else .002
            lead=.005 if (fast_stroke or completed_score) and clearance>.008 else descent_lead
            stroke_z=max(floor,edge[2]-lead,stroke_z-increment)
            target[2]=recovery_z if recovery_z is not None else stroke_z
            # Source colliders have a real pre-score gap. The offset remains
            # inside the unchanged plane tolerance and earns actual food force.
            command_offset,contact_stage=contact_command(
                recipe,command_offset,contact_stage,runtime.last_gate)
            if follow_plane or plane_feedback:
                live_normal=live_frame.apply([1.,0.,0.] if pair["axis"]==0 else [0.,1.,0.])
                if plane_feedback:
                    # Measure the actual controlled edge, not a gate sample
                    # that may switch to another point along the blade.
                    plane=float(np.dot(edge-aim,live_normal))
                    increment=max(-.0003,min(.0003,.4*(command_offset-plane)))
                    plane_correction=max(-.003,min(.003,plane_correction+increment))
                offset=command_offset+plane_correction
                if follow_plane:
                    horizontal=live_normal[:2]
                    denominator=float(horizontal@horizontal)
                    if denominator<.25:
                        raise GoalNotReached("Food cut plane is too horizontal for a vertical board stroke")
                    # Descending at constant XY leaves a tilted food plane.
                    target[:2]+=horizontal*(offset-live_normal[2]*(target[2]-aim[2]))/denominator
                else:
                    target+=live_normal*offset
            else:
                target+=normal*command_offset
            move_edge(target,env.step_dt,edge)
        if not runtime.cut[index]:
            raise GoalNotReached(f"Physical cutting did not release pair {index}: {runtime.last_gate}")
        cut_line=aim.copy()
        finish_z=float(edge[2])
        for _ in range(90):
            edges=runtime.edge_world()
            if edges[:,2].min()<=floor+.001:
                break
            edge=edges[edge_index]
            finish_z=max(floor,edge[2]-descent_lead,finish_z-.002)
            target=cut_line.copy();target[2]=finish_z
            move_edge(target,env.step_dt,edge)
        else:
            raise GoalNotReached(f"Knife could not finish cutting pair {index}")
        env.expert_phase=3
        tcp=env.scene["ee_frame"].data.target_pos_w[0,0].cpu().numpy()
        clearance_target=(.015 if short_transfers and not all(runtime.cut)
                          else .047 if food in {"banana","baguette_1","potato","zucchini_1"} else .055)
        retreat=max(.02,clearance_target-env.progress.result["metrics"]["knife_clearance_m"])
        motion.move(tcp+[0.,0.,retreat],yaw,duration=3.,quaternion=quaternion)
        print(f"[SHARED CUT] pair={index} released={sum(runtime.cut)}/{len(runtime.cut)}",flush=True)
    env.expert_phase=4
    # Lift again only while the blade is still loading a separated piece.
    for _ in range(3):
        if env.progress.result["metrics"]["knife_food_contact_force_n"] < runtime.config["knife_food_contact_threshold_n"]:
            break
        tcp=env.scene["ee_frame"].data.target_pos_w[0,0].cpu().numpy()
        motion.move(tcp+[0.,0.,.02],yaw,duration=2.,quaternion=quaternion)
    if not _wait_for(motion,lambda result:result["success"],5.):
        raise GoalNotReached(f"Cut food did not settle on the board: {env.read_task_state()}")
