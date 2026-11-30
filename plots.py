from pathlib import Path
import trimesh
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


poses = np.array([
    [-100, 0, 240.5, 0, 0.707107, 0, 0.707107],
    [-95.9036, 0.989144, 237.847, -0.0184837, 0.701683, -0.00362737, 0.712241],
    [-96.0884, 0.944522, 242.793, -0.0176633, 0.708908, -0.00346635, 0.705071],
    [-96.2747, 0.899545, 247.78, -0.0168344, 0.716117, -0.00330368, 0.69777],
    [-96.461, 0.854567, 252.766, -0.0160037, 0.723249, -0.00314067, 0.690394],
    [-96.6472, 0.80959, 257.752, -0.0151713, 0.730305, -0.00297732, 0.682946],
    [-96.8335, 0.764613, 262.738, -0.0143374, 0.737284, -0.00281366, 0.675425],
    [-97.0198, 0.719636, 267.724, -0.0135019, 0.744184, -0.00264969, 0.667833],
    [-97.206, 0.674659, 272.71, -0.012665, 0.751005, -0.00248545, 0.66017],
    [-97.3923, 0.629681, 277.696, -0.0118267, 0.757747, -0.00232094, 0.652437],
    [-97.5786, 0.584704, 282.682, -0.0109872, 0.764409, -0.00215619, 0.644635],
    [-97.7648, 0.539727, 287.668, -0.0101465, 0.770989, -0.00199121, 0.636764],
    [-97.9511, 0.49475, 292.654, -0.00930473, 0.777488, -0.00182602, 0.628826],
    [-98.1373, 0.449772, 297.64, -0.00846199, 0.783904, -0.00166063, 0.620822],
    [-98.3236, 0.404795, 302.626, -0.00761835, 0.790238, -0.00149507, 0.612751],
    [-98.5099, 0.359818, 307.612, -0.0067739, 0.796487, -0.00132935, 0.604616],
    [-98.6961, 0.314841, 312.598, -0.00592873, 0.802653, -0.00116349, 0.596416],
    [-98.8824, 0.269863, 317.584, -0.00508294, 0.808733, -0.000997508, 0.588154],
    [-99.0687, 0.224886, 322.57, -0.00423661, 0.814727, -0.000831418, 0.579829],
    [-99.2549, 0.179909, 327.556, -0.00338982, 0.820635, -0.00066524, 0.571442],
    [-99.4412, 0.134932, 332.542, -0.00254268, 0.826456, -0.000498992, 0.562995],
    [-99.6275, 0.0899545, 337.528, -0.00169527, 0.83219, -0.000332691, 0.554488],
    [-99.8137, 0.0449772, 342.514, -0.00084768, 0.837835, -0.000166354, 0.545923],
    [-100, 0, 347.5, 0, 0.843391, 0, 0.5373],
    [-103.823, -0.85935, 350.593, 0.000795525, 0.839245, 0.00294959, 0.543745],
    [-107.645, -1.7187, 353.686, 0.001591, 0.835042, 0.00589897, 0.550153],
    [-110.327, -5.87557, 353.908, 0.0392978, 0.849823, 0.0145097, 0.525401],
    [-114.251, -6.31662, 356.96, 0.0380463, 0.845629, 0.0180512, 0.532108],
    [-118.175, -6.75766, 360.013, 0.0367918, 0.84137, 0.0215913, 0.538773],
    [-120.55, -2.88994, 362.014, 0.0608393, 0.854523, 0.0371939, 0.514496],
    [-122.73, -5.23033, 365.84, 0.0621185, 0.847915, 0.0337877, 0.525395],
    [-126.375, -6.17867, 369.104, 0.0482407, 0.845347, 0.0291615, 0.531235],
    [-130.02, -7.12701, 372.369, 0.0343506, 0.842564, 0.0245278, 0.53694],
    [-132.921, -8.07411, 376.251, -0.00909302, 0.86195, -0.00176275, 0.506909],
    [-129.115, -10.232, 378.628, -0.0106694, 0.852692, 0.00835249, 0.522238],
    [-129.06, -12.5753, 382.991, -0.0130655, 0.876398, 0.003116, 0.481401],
    [-126.008, -15.2964, 385.794, -0.00793437, 0.858512, 0.0245877, 0.512142],
    [-125.988, -18.5566, 389.565, -0.0203864, 0.862729, 0.0199938, 0.504859],
    [-128.813, -20.4646, 393.12, 0.0147775, 0.892932, 0.0355829, 0.448539],
    [-132.073, -20.7641, 396.839, -0.0107312, 0.875811, 0.0312587, 0.481521],
    [-129.794, -23.9928, 399.886, -0.00384813, 0.877393, 0.0367587, 0.478346],
    [-126.125, -26.7624, 401.772, -0.0217597, 0.873296, 0.0621607, 0.482718],
    [-126.805, -31.4127, 400.127, -0.0340095, 0.866585, 0.0531603, 0.495024],
    [-129.646, -34.8264, 402.282, -0.0404228, 0.895979, 0.0501959, 0.439395],
    [-132.301, -38.6263, 400.612, -0.0855572, 0.880003, 0.102165, 0.455891],
], dtype=float)


data_path = Path(__file__).with_name("planner_trees.npz")

with np.load(data_path) as data:
    nodes = data["nodes"]            
    edges = data["edges"]            
    node_leg_ids = data["node_leg_ids"]
    edge_leg_ids = data["edge_leg_ids"]

if nodes.ndim != 2 or nodes.shape[1] < 3 or len(nodes) == 0:
    raise ValueError(f"Expected non-empty nodes with at least 3 columns; got {nodes.shape}")

if edges.ndim != 2 or edges.shape[1] != 2:
    raise ValueError(f"Expected edges with shape (N, 2); got {edges.shape}")

positions = nodes[:, :3]
leg_ids = np.unique(node_leg_ids)
cmap = plt.get_cmap("tab10")
colors = {int(leg_id): cmap(int(leg_id) % 10) for leg_id in leg_ids}

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

for leg_id in np.unique(edge_leg_ids):
    mask = edge_leg_ids == leg_id
    leg_edges = edges[mask]

    if len(leg_edges) == 0:
        continue

    segments = np.stack(
        (positions[leg_edges[:, 0]], positions[leg_edges[:, 1]]),
        axis=1,
    )
    ax.add_collection3d(
        Line3DCollection(
            segments,
            colors=[colors[int(leg_id)]],
            linewidths=0.7,
            alpha=0.65
        )
    )


for leg_id in leg_ids:
    mask = node_leg_ids == leg_id
    leg_positions = positions[mask]
    ax.scatter(
        leg_positions[:, 0],
        leg_positions[:, 1],
        leg_positions[:, 2],
        color=[colors[int(leg_id)]],
        s=5,
        alpha=0.8
    )

path_points = np.asarray(poses, dtype=float)
if path_points.ndim != 2 or path_points.shape[1] < 3 or len(path_points) == 0:
    raise ValueError(f"Expected a non-empty path array with at least 3 columns; got {path_points.shape}")

path_xyz = path_points[:, :3]

ax.plot(
    path_xyz[:, 0],
    path_xyz[:, 1],
    path_xyz[:, 2],
    color="black",
    linewidth=3,
    marker="o",
    markersize=3,
    label="Solution path"
)


object_mesh = trimesh.load(
    Path(__file__).with_name("object.stl"), force="mesh"
)
base_mesh = trimesh.load(
    Path(__file__).with_name("collision.stl"), force="mesh"
)


def mesh_triangles_at_pose(mesh, pose):
    x, y, z, qx, qy, qz, qw = pose
    transform = trimesh.transformations.quaternion_matrix([qw, qx, qy, qz])
    transform[:3, 3] = [x, y, z]
    return mesh.vertices[mesh.faces] @ transform[:3, :3].T + transform[:3, 3]


start_triangles = mesh_triangles_at_pose(object_mesh, poses[0])
end_triangles = mesh_triangles_at_pose(object_mesh, poses[-1])

ax.add_collection3d(Poly3DCollection(
    base_mesh.triangles, facecolor="gray", edgecolor="none", alpha=0.16
))
ax.add_collection3d(Poly3DCollection(
    start_triangles, facecolor="limegreen", edgecolor="none", alpha=0.35
))
ax.add_collection3d(Poly3DCollection(
    end_triangles, facecolor="dodgerblue", edgecolor="none", alpha=0.8
))

all_positions = np.vstack((
    positions,
    path_xyz,
    base_mesh.vertices,
    start_triangles.reshape(-1, 3),
    end_triangles.reshape(-1, 3),
))
lower = all_positions.min(axis=0)
upper = all_positions.max(axis=0)
center = (lower + upper) / 2
half_span = max((upper - lower).max() / 2, 1.0)

ax.set_xlim(center[0] - half_span, center[0] + half_span)
ax.set_ylim(center[1] - half_span, center[1] + half_span)
ax.set_zlim(center[2] - half_span, center[2] + half_span)
ax.set_box_aspect((1, 1, 1))

ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_zlabel("Z (mm)")
ax.set_title("RRTConnect planner trees")

legend = [
    Line2D(
        [0], [0],
        color=colors[int(leg_id)],
        marker="o",
        markersize=5,
        label=f"Leg {int(leg_id) + 1}",
    )
    for leg_id in leg_ids
]
legend.append(Line2D([0], [0], color="black", linewidth=3, marker="o", label="Solution path"))
legend.extend([
    Patch(facecolor="gray", alpha=0.4, label="Fixed assembly"),
    Patch(facecolor="limegreen", alpha=0.5, label="Gearbox at start"),
    Patch(facecolor="dodgerblue", alpha=0.8, label="Gearbox at last path pose"),
])
ax.legend(handles=legend)
plt.tight_layout()
plt.show()