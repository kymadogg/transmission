import numpy as np
import trimesh

from ompl import base as ob
from ompl import geometric as og
from pathlib import Path

# Load meshes in the same units and coordinate frame.
# These should be collision meshes, not necessarily detailed render meshes. (whoops...)
object_mesh = trimesh.load("object.stl", force="mesh")
base_mesh = trimesh.load("collision.stl", force="mesh")

# simplified for collision
collision_object = object_mesh.copy()
center = collision_object.bounds.mean(axis=0)

collision_object.apply_translation(-center)
collision_object.apply_scale([0.99, 0.99, 1.0])
collision_object.apply_translation(center)

base_collision = trimesh.collision.CollisionManager()
base_collision.add_object("base", base_mesh)

# bounds
bounds = ob.RealVectorBounds(3)
bounds.setLow(0, -200)
bounds.setHigh(0, 350)
bounds.setLow(1, -120)
bounds.setHigh(1, 220)
bounds.setLow(2, 0)
bounds.setHigh(2, 500)

space = ob.SE3StateSpace()
space.setBounds(bounds)

def state_to_transform(state):
    """Build a 4x4 pose transform from an OMPL SE(3) state."""
    s = state

    # OMPL's Python bindings expose the quaternion through rotation().
    # Confirm these accessors against your installed OMPL binding version.
    q = s.rotation()
    quat_xyzw = np.array([q.x, q.y, q.z, q.w], dtype=float)

    # trimesh expects quaternion order [w, x, y, z].
    rotation = trimesh.transformations.quaternion_matrix(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
    )

    rotation[:3, 3] = [s.getX(), s.getY(), s.getZ()]
    return rotation

setup = og.SimpleSetup(space)

def is_state_valid(state):
    pose = state_to_transform(state)
    return not base_collision.in_collision_single(collision_object, transform=pose)

setup.setStateValidityChecker(is_state_valid)

start = space.allocState() 
start.setXYZ(-100, 0, 240.5)
theta = np.radians(90 / 2)
q = start.rotation()
q.x, q.y, q.z, q.w = 0, np.sin(theta), 0, np.cos(theta)


goal = space.allocState() 
goal.setXYZ(-100, 0, 347.5)
theta = np.radians(115 / 2) # use more precisie value b/c tight tolerances?
q = goal.rotation() 
q.x, q.y, q.z, q.w = 0, np.sin(theta), 0, np.cos(theta)

collides, contacts = base_collision.in_collision_single( #type:ignore
    object_mesh,
    transform=state_to_transform(start),
    return_data=True
) #type:ignore

goal_collides, goal_contacts = base_collision.in_collision_single( # type: ignore
    object_mesh,
    transform=state_to_transform(goal),
    return_data=True
) # type: ignore

print("Goal collides:", goal_collides, "| contacts:", len(goal_contacts))

print("Bounds:", space.getBounds())
print("Start within bounds:", space.satisfiesBounds(start))
print("Goal within bounds:", space.satisfiesBounds(goal))

setup.setStartAndGoalStates(start, goal)
si = setup.getSpaceInformation()
planner = og.RRTConnect(setup.getSpaceInformation())
planner.setRange(1.0) # in mm
setup.setPlanner(planner)

# longest valid segment in meters (for planning)
space.setLongestValidSegmentFraction(0.01)

# debug for collison
si = setup.getSpaceInformation()
print("FCL collision:", collides)
print("Validity callback:", is_state_valid(start))
print("OMPL accepts start:", si.isValid(start))
print("OMPL accepts goal:", si.isValid(goal))

print("Contacts:", len(contacts))
for contact in contacts[:10]: #type:ignore
    print("point:", contact.point, "depth:", contact.depth, "meshes:", contact.names)

def extract_planner_graph(simple_setup):
    data = ob.PlannerData(simple_setup.getSpaceInformation())
    simple_setup.getPlannerData(data)

    nodes = []
    edges = []

    for i in range(data.numVertices()):
        state = data.getVertex(i).getState()
        q = state.rotation()
        nodes.append([
            state.getX(), state.getY(), state.getZ(),
            q.x, q.y, q.z, q.w,
        ])

        for target in data.getEdges(i):
            edges.append([i, target])

    return (
        np.asarray(nodes, dtype=float).reshape((-1, 7)),
        np.asarray(edges, dtype=np.int64).reshape((-1, 2)),
    )


midpoint = goal  # current pose: (-100, 0, 347.5), 115° about Y

final_goal = space.allocState()
final_goal.setXYZ(-200, -25, 423.75)

q_start = start.rotation()
q_final = final_goal.rotation()
q_final.x, q_final.y, q_final.z, q_final.w = (
    q_start.x, q_start.y, q_start.z, q_start.w
)


def render_scene():
    scene = trimesh.Scene()
    scene.add_geometry(base_mesh, geom_name="fixed_parts")

    start_mesh = object_mesh.copy()
    start_mesh.visual.face_colors = [40, 180, 90, 180]  # green #type:ignore
    scene.add_geometry(
        start_mesh, #type:ignore
        geom_name="primary_start",
        transform=state_to_transform(start)
    )

    goal_mesh = object_mesh.copy()
    
    goal_mesh.visual.face_colors = [220, 60, 60, 180]  # red #type:ignore
    scene.add_geometry(
        goal_mesh, #type:ignore
        geom_name="primary_goal",
        transform=state_to_transform(goal)
    )

    final_mesh = object_mesh.copy()
    final_mesh.visual.face_colors = [60, 100, 230, 180]  # blue #type:ignore
    scene.add_geometry(
        final_mesh, #type:ignore
        geom_name="primary_final_goal",
        transform=state_to_transform(final_goal),
    )

    scene_bounds = scene.bounds
    center = scene_bounds.mean(axis=0)
    diagonal = np.linalg.norm(scene_bounds[1] - scene_bounds[0])

    camera = scene.set_camera(
        angles=np.radians([45, 0, 30]),
        center=center,
        distance=1.5 * diagonal,
        resolution=(1280, 900)
    )

    camera.z_far = 10 * diagonal

    scene.show()

render_scene()

all_nodes = []
all_edges = []
node_leg_ids = []
edge_leg_ids = []
offset = 0

for leg_index, (leg_start, leg_goal) in enumerate([(start, midpoint), (midpoint, final_goal)]):    

    leg = og.SimpleSetup(space)
    leg.setStateValidityChecker(is_state_valid)
    leg.setStartAndGoalStates(leg_start, leg_goal, 0.01)


    planner = og.RRTConnect(leg.getSpaceInformation())
    planner.setRange(5.0)
    leg.setPlanner(planner)

    leg.solve(500.0)

    nodes, edges = extract_planner_graph(leg)
    all_nodes.append(nodes)
    all_edges.append(edges + offset)
    node_leg_ids.extend([leg_index] * len(nodes))
    edge_leg_ids.extend([leg_index] * len(edges))
    offset += len(nodes)
    
    if not leg.haveExactSolutionPath():
        print("RRT did not find an exact path for this leg")
    
    print(leg.getSolutionPath())

np.savez_compressed(
    "planner_trees.npz",
    nodes=np.concatenate(all_nodes, axis=0),
    edges=np.concatenate(all_edges, axis=0),
    node_leg_ids=np.asarray(node_leg_ids, dtype=np.int64),
    edge_leg_ids=np.asarray(edge_leg_ids, dtype=np.int64),
)

print("Final goal in bounds:", space.satisfiesBounds(final_goal))
print("Final goal collision:", not is_state_valid(final_goal))
print("Final goal OMPL-valid:", leg.getSpaceInformation().isValid(final_goal))
