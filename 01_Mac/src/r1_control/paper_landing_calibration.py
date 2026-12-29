"""Pose-gated XY landing residuals measured in the legacy tabletop frame."""

import numpy as np


# Recording, ring, sheet center XY, heading of numbered ring 1 to 4,
# measured post-release XY minus logged prediction, and recency weight.
REPLAY_SAMPLES = np.array([
    (92731, 1, -3.28, -315.47, -9.20, 1.13, -2.21, 0.12),
    (92731, 2, -3.47, -315.34, -9.07, -0.03, -1.71, 0.12),
    (92731, 3, -2.95, -315.41, -9.40, -1.97, -0.88, 0.12),
    (92731, 4, 5.35, -328.75, -27.65, -2.77, 0.20, 0.12),
    (92731, 5, -3.67, -316.00, -9.12, 0.07, 1.60, 0.12),
    (92731, 0, -2.85, -315.03, -8.64, 1.13, -0.83, 0.12),
    (92731, 1, -3.26, -315.40, -9.13, -0.97, 1.01, 0.12),
    (92731, 2, 33.00, -303.16, -52.00, -1.61, 1.78, 0.12),
    (92731, 3, 33.47, -302.42, -52.33, -1.44, -0.77, 0.12),
    (92731, 4, 32.99, -303.03, -51.71, 0.94, -2.51, 0.12),
    (92731, 0, -2.35, -365.81, -97.82, -2.34, 0.17, 0.12),
    (95249, 1, -75.13, -351.04, -5.78, 1.21, -4.74, 0.12),
    (95249, 2, -75.42, -351.36, -5.57, 0.02, -4.37, 0.12),
    (95249, 3, -75.52, -351.02, -5.90, -1.08, -2.56, 0.12),
    (102808, 0, -28.68, -353.18, -8.49, 11.79, -5.32, 1.0),
    (102808, 1, -47.92, -393.58, -5.99, 9.09, -7.29, 1.0),
    (102808, 2, -49.04, -394.02, -6.04, 8.31, -6.92, 1.0),
    (102808, 3, -47.31, -393.48, -6.39, 7.24, -5.59, 1.0),
    (102956, 0, -10.88, -354.62, -10.04, 9.99, -2.91, 1.0),
    (102956, 1, -11.18, -355.07, -10.26, 8.74, -10.54, 1.0),
    (102956, 2, -11.19, -354.53, -10.48, 7.07, -5.79, 1.0),
    (102956, 3, -10.88, -354.13, -10.72, 4.17, -5.90, 1.0),
    (102956, 4, -22.13, -305.13, 32.35, 7.27, -6.74, 1.0),
    (102956, 5, -21.76, -305.66, 31.23, 5.46, -5.76, 1.0),
    (102956, 0, -21.53, -305.33, 30.87, 9.00, -5.97, 1.0),
])


# Independent R7.10 run: residual after the existing compensation.
# Scopes are tight because paper registration and local mechanics both changed.
LATEST_RESIDUALS = np.array([
    (0, -3.87, -353.29, -6.33, 8.47, -6.63),
    (0, -77.81, -338.57, -14.47, 10.81, -3.87),
    (2, -77.92, -338.62, -15.41, 8.36, -9.54),
    (3, -77.49, -338.21, -15.49, 4.37, -5.12),
    (4, -77.90, -338.19, -15.28, 7.75, -4.48),
    (5, -86.95, -359.54, -61.98, 14.14, -6.51),
    (0, -87.29, -359.54, -60.65, 10.38, -4.52),
])

# 10:53 run, R7.11. Cycle, ring, paper center XY, heading, and measured
# global-camera deposit minus the verified target center. This is residual
# error after the earlier compensation, not another estimate of that bias.
LATEST_TARGET_ERRORS = np.array([
    (0, 0, -50.16, -333.31, -16.86, 5.39, -2.54),
    (0, 1, -50.18, -333.95, -16.45, 6.20, -1.31),
    (0, 2, -49.99, -333.88, -16.62, 9.22, -3.79),
    (0, 3, -50.12, -333.91, -16.70, 5.61, -5.28),
    (0, 4, -50.03, -333.76, -16.66, 4.45, 2.77),
    (0, 5, -50.05, -333.83, -16.68, 12.64, -2.76),
    (1, 0, -2.14, -331.46, -55.88, 9.01, -9.33),
    (1, 1, -2.23, -331.49, -55.96, 5.76, -4.90),
    (1, 2, -2.22, -331.43, -55.98, 4.07, -4.48),
    (1, 3, -1.98, -331.30, -56.26, 5.89, -3.92),
    (1, 4, -1.77, -331.25, -56.28, 13.52, -5.66),
    (1, 5, -1.84, -331.36, -56.17, 9.57, -7.56),
    (2, 0, -1.05, -355.31, -0.11, 4.40, -2.63),
    (2, 1, -0.84, -355.04, -0.08, 3.74, -3.64),
    (2, 2, -0.94, -354.96, -0.16, 5.61, -3.75),
    (2, 3, -0.81, -355.38, -0.31, 4.82, -2.14),
    (2, 4, -0.97, -354.87, -0.03, 4.97, -2.29),
    (2, 5, 5.79, -350.54, -9.58, 7.78, -4.69),
    (3, 0, 5.82, -350.59, -9.45, 0.16, -0.45),
    (3, 1, 5.97, -350.43, -9.50, 6.99, -4.32),
    (3, 2, 1.95, -312.36, 30.55, 4.44, -5.43),
    (3, 3, 1.40, -312.39, 31.17, 5.04, -6.30),
    (3, 4, 37.12, -329.81, -37.63, 7.85, -0.42),
    (3, 5, 37.00, -329.30, -37.63, 8.31, -5.22),
    (4, 0, 11.21, -343.66, -98.56, 9.99, -4.98),
    (4, 1, 8.68, -333.49, 167.35, 8.39, -3.27),
    (4, 2, 8.26, -333.22, 167.50, 6.77, -7.97),
    (4, 3, 8.66, -333.53, 167.34, 6.88, -7.41),
    (4, 4, 8.60, -333.45, 167.39, 7.97, -4.19),
    (4, 5, 8.51, -333.78, 167.38, 9.70, 3.42),
    (5, 0, 24.50, -319.85, 144.71, 9.89, -9.35),
    (5, 1, 24.51, -319.92, 144.54, 5.47, -4.40),
    (5, 2, 37.22, -360.39, 149.07, 7.61, -7.95),
])


# 11:13 rehearsal after the R7.12 correction. Only in-recording release
# pairs with an exact post-release visual receipt. Columns: cycle, ring,
# sheet center XY, heading, and actual minus intended target XY.
AFTER_R712_ERRORS = np.array([
    (0, 0, -6.4613, -336.3138, -65.8489, 9.0008, -4.9749),
    (0, 1, -6.5738, -336.0678, -65.7996, 5.3245, -8.7195),
    (0, 2, -6.5911, -336.0651, -65.6067, 3.744, -5.092),
    (0, 3, -6.6372, -336.2229, -65.6228, 5.1608, -4.0591),
    (0, 4, -6.7145, -336.0894, -65.6578, 6.3553, 2.6901),
    (0, 5, -6.6481, -336.2525, -65.6279, 9.6065, -8.6153),
    (1, 0, -6.5858, -336.1374, -65.5489, 0.2969, -5.1467),
    (1, 1, -6.699, -336.1849, -65.4214, 6.0891, -6.5465),
    (1, 2, -6.7135, -336.2385, -65.6174, 3.0575, -0.6265),
    (1, 3, -6.656, -336.2313, -65.6484, -2.2877, 0.0976),
    (1, 4, -6.6555, -336.1855, -65.5507, 3.3794, 0.7486),
    (1, 5, -6.7288, -336.2775, -65.6024, 5.3818, 0.5281),
    (2, 0, -6.6855, -336.3261, -65.7217, 3.3423, -4.9759),
    (2, 1, -6.6317, -336.2797, -65.6338, 4.9428, 0.7061),
    (2, 2, -6.5813, -336.3706, -65.3834, -1.4733, -0.6735),
    (2, 3, -6.5541, -336.0875, -65.6181, 1.0595, -2.0641),
    (2, 4, -6.842, -335.8092, -65.2602, -1.8436, -1.8988),
    (2, 5, -0.6787, -357.5576, -100.9389, 7.0821, -4.1493),
    (3, 0, -0.4938, -358.035, -101.1524, 6.7297, -3.8936),
    (3, 1, -0.4119, -358.0525, -101.1787, 8.0966, -0.1404),
    (3, 2, -0.7868, -357.9652, -100.6867, 4.3553, -0.4849),
    (3, 3, -29.9371, -348.3987, -129.8832, 4.9175, -1.8768),
    (3, 4, -29.9108, -348.3514, -129.8665, 5.2193, -3.5225),
    (3, 5, -29.8168, -348.2655, -129.7908, 4.6266, -9.8927),
    (4, 0, -29.9711, -348.2387, -129.8887, 7.6518, -6.1267),
    (4, 1, -29.9753, -348.2416, -129.9027, 6.8162, -6.771),
    (4, 2, -31.576, -347.192, -127.4769, 11.3989, -2.5226),
    (4, 3, -6.1544, -333.2634, -76.2216, 6.1881, -0.4951),
    (4, 4, -6.3704, -333.3872, -76.2152, 4.5604, -5.4418),
])


# 11:30 rehearsal with the preceding correction enabled. These post-release
# residuals are scoped to the measured tabletop pose of the same ring.
AFTER_R713_ERRORS = np.array([
    (2, -78.4343, -326.6802, -64.2822, 8.0526, -6.4998),
    (3, -78.5635, -326.8136, -64.0917, 6.4325, -10.7616),
    (4, -78.5084, -326.7995, -64.2157, 12.3667, -6.6236),
    (5, -78.4097, -326.9139, -64.0388, 15.0696, -6.4777),
    (0, -78.5901, -326.782, -64.2252, 7.0033, -2.2573),
    (1, -38.1462, -348.484, -90.473, 8.9926, 2.3244),
    (2, -37.886, -292.8572, -65.1596, 4.6475, -8.1191),
    (3, -37.9727, -293.2581, -64.9881, 7.6438, -2.8696),
    (4, -37.8764, -293.3195, -65.2047, 10.9388, -7.6127),
    (5, -36.8049, -292.0026, -65.2033, 10.4907, -10.0437),
])


# 13:37 rehearsal, matched releases and visual deposit receipts.
AFTER_R715_ERRORS = np.array([
    (0, 5, -15.813, -347.3132, -64.2097, 6.0919, -3.2234),
    (1, 0, -15.8775, -347.5312, -64.1984, 2.579, 2.132),
    (1, 1, -15.8999, -347.5628, -63.6354, 1.8812, -0.7378),
    (1, 2, -15.7011, -347.332, -64.1236, 5.0835, -3.1773),
    (1, 3, -15.7575, -347.2486, -64.2267, 4.9584, -1.9506),
    (1, 4, -15.8113, -347.3248, -63.9916, 5.4242, -2.4597),
    (1, 5, -15.878, -347.6639, -63.8569, 3.724, -0.8549),
    (2, 0, -52.4941, -344.0891, 113.5548, 5.7573, -3.9229),
    (2, 1, -52.8827, -344.099, 113.6178, 14.1771, -3.7897),
    (2, 2, -52.4698, -343.9234, 113.5281, 15.8416, -2.5546),
    (2, 3, -52.4165, -344.3249, 113.9481, 9.5558, -9.594),
    (2, 4, -52.3196, -344.2085, 113.6777, 6.177, -1.703),
    (2, 5, -30.7445, -287.7061, 78.4558, 8.2055, -3.8376),
    (3, 0, -30.8759, -287.6894, 78.5527, 7.4724, -5.8782),
    (3, 1, -9.7028, -319.2842, 81.7967, 8.9899, -8.9291),
    (3, 2, 1.3201, -306.2124, 50.6645, 2.0129, -2.6741),
    (3, 5, -107.6294, -297.9229, 72.3777, 7.0721, 2.4204),
    (4, 0, -52.5483, -335.252, 107.383, 14.1926, -4.6263),
    (4, 1, -52.5261, -335.493, 107.37, 10.2772, -2.5759),
    (4, 2, -69.5704, -338.6811, 127.0216, 16.2123, -3.1084),
])


def sheet_pose(layout):
    """Summarize an ordered six-ring layout without rotating XY errors."""
    if layout is None:
        return None
    xy=np.asarray(layout,dtype=float)
    if xy.shape!=(6,2) or not np.isfinite(xy).all():
        return None
    axis=xy[3]-xy[0]
    if np.linalg.norm(axis)<45.:
        return None
    heading=np.degrees(np.arctan2(axis[1],axis[0]))
    return np.r_[xy.mean(axis=0),heading]


def _pose_weight(pose, centers, headings):
    distance=np.linalg.norm(centers-pose[:2],axis=-1)
    angle=np.abs((headings-pose[2]+180.)%360.-180.)
    return np.clip((65.-distance)/35.,0.,1.)*np.clip((40.-angle)/25.,0.,1.)


def local_pose_gain(current, previous):
    if current is None or previous is None:
        return 0.
    return float(_pose_weight(current,previous[:2],previous[2]))


def _mean_vector(values, weights):
    return np.sum(values*weights[:,None],axis=0)/weights.sum()


def replay_bias(ring, layout, *, samples=REPLAY_SAMPLES):
    """Return a conservative table-frame correction near measured poses."""
    pose=sheet_pose(layout)
    if pose is None or ring is None or not len(samples):
        return np.zeros(2)
    weights=_pose_weight(pose,samples[:,2:4],samples[:,4])*samples[:,7]
    support=weights.max()
    if support<.01:
        return np.zeros(2)
    values=np.clip(samples[:,5:7],-15.,15.)
    pooled=_mean_vector(values,weights)
    same_ring=samples[:,1]==ring
    specific=weights*same_ring
    strength=specific.max()
    estimate=pooled
    if strength>.01:
        blend=.75*strength
        estimate=(1.-blend)*pooled+blend*_mean_vector(values,specific)
    # A positive observed residual requires decreasing the initial aim.
    # The caller subtracts this bias from the observed ring center.
    correction=estimate*support*(.18+.17*strength)
    magnitude=np.linalg.norm(correction)
    return correction*min(1.,4./max(magnitude,1.e-9))


def recent_residual_bias(ring,layout):
    """Incremental correction from one subsequent run, in tabletop XY."""
    pose=sheet_pose(layout)
    rows=LATEST_RESIDUALS[LATEST_RESIDUALS[:,0]==ring]
    if pose is None or not len(rows):
        return np.zeros(2)
    distance=np.linalg.norm(rows[:,1:3]-pose[:2],axis=1)
    angles=np.abs((rows[:,3]-pose[2]+180.)%360.-180.)
    weights=np.clip((45.-distance)/30.,0.,1.)*np.clip((25.-angles)/18.,0.,1.)
    if weights.max()<.01:
        return np.zeros(2)
    correction=.18*weights.max()*_mean_vector(rows[:,4:6],weights)
    length=np.linalg.norm(correction)
    return correction*min(1.,2.5/max(length,1.e-9))

def latest_target_bias(ring, layout, *, samples=LATEST_TARGET_ERRORS):
    """Conservative incremental aim correction using verified global deposits."""
    pose=sheet_pose(layout)
    if pose is None or ring is None or not len(samples):
        return np.zeros(2)

    centers=samples[:,2:4]
    offsets=samples[:,5:7]
    distance=np.linalg.norm(centers-pose[:2],axis=1)
    # A weak table-frame term is backed by the persistent direction of the
    # error even as the paper rotates. Its support is restricted to the
    # observed workspace. The stronger term also requires a matching heading.
    nearby=np.clip((62.-distance)/32.,0.,1.)
    heading_matched=_pose_weight(pose,centers,samples[:,4])
    same_ring=samples[:,1]==ring
    adjustment=np.zeros(2)
    for weights,gain in ((nearby,.12),(heading_matched,.18)):
        support=weights.max()
        if support<.01:
            continue
        pooled=_mean_vector(offsets,weights)
        specific=weights*same_ring
        ring_support=specific.max()
        if ring_support>=.01:
            blend=.65*ring_support
            pooled=(1.-blend)*pooled+blend*_mean_vector(offsets,specific)
        adjustment+=gain*support*pooled
    norm=np.linalg.norm(adjustment)
    return adjustment*min(1.,3./max(norm,1.e-9))


def after_r712_bias(ring, layout, *, samples=AFTER_R712_ERRORS):
    """Bounded additional correction based on similar poses of this ring."""
    pose=sheet_pose(layout)
    if pose is None or ring is None or not len(samples):
        return np.zeros(2)
    rows=samples[samples[:,1]==ring]
    if not len(rows):
        return np.zeros(2)
    distance=np.linalg.norm(rows[:,2:4]-pose[:2],axis=1)
    angle=np.abs((rows[:,4]-pose[2]+180.)%360.-180.)
    weights=np.clip((44.-distance)/29.,0.,1.)*np.clip((30.-angle)/22.,0.,1.)
    support=weights.max()
    if support<.01:
        return np.zeros(2)
    errors=rows[:,5:7]
    first=_mean_vector(errors,weights)
    residual=np.linalg.norm(errors-first,axis=1)
    weights*=np.minimum(1.,4./np.maximum(residual,1.e-9))
    confidence=weights.sum()/(weights.sum()+.75)
    correction=.50*support*confidence*_mean_vector(errors,weights)
    length=np.linalg.norm(correction)
    return correction*min(1.,3.4/max(length,1.e-9))


def after_r713_bias(ring, layout, *, samples=AFTER_R713_ERRORS):
    """Incremental aim bias for the sparse latest observations."""
    pose=sheet_pose(layout)
    if pose is None or ring is None or not len(samples):
        return np.zeros(2)
    rows=samples[samples[:,0]==ring]
    if not len(rows):
        return np.zeros(2)
    distance=np.linalg.norm(rows[:,1:3]-pose[:2],axis=1)
    angle=np.abs((rows[:,3]-pose[2]+180.)%360.-180.)
    weights=np.clip((32.-distance)/20.,0.,1.)*np.clip((18.-angle)/13.,0.,1.)
    support=weights.max()
    if support<.01:
        return np.zeros(2)
    correction=.22*support*_mean_vector(rows[:,4:6],weights)
    length=np.linalg.norm(correction)
    return correction*min(1.,2.5/max(length,1.e-9))


def after_r715_bias(ring,layout,*,samples=AFTER_R715_ERRORS):
    """Local correction of measured residual after the earlier aim bias."""
    pose=sheet_pose(layout)
    if pose is None or ring is None or not len(samples):
        return np.zeros(2)
    distance=np.linalg.norm(samples[:,2:4]-pose[:2],axis=1)
    angle=np.abs((samples[:,4]-pose[2]+180.)%360.-180.)
    weights=np.clip((42.-distance)/28.,0.,1.)*np.clip((25.-angle)/18.,0.,1.)
    support=weights.max()
    if support<.01:
        return np.zeros(2)
    errors=samples[:,5:7]
    pooled=_mean_vector(errors,weights)
    specific=weights*(samples[:,1]==ring)
    correction=.10*support*pooled
    if specific.max()>=.01:
        correction+=.18*specific.max()*_mean_vector(errors,specific)
    return correction*min(1.,3./max(np.linalg.norm(correction),1.e-9))
