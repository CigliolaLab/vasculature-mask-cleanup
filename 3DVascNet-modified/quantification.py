# Original software: 3DVascNet
# Original authors/copyright holders:
# https://github.com/HemaxiN/3DVascNet/
# https://huggingface.co/datasets/Hemaxi/3DVesselSegmentation
#
# Original publication:
# @article{narotamo20243dvascnet,
#   title={3DVascNet: An Automated Software for Segmentation and Quantification of Mouse Vascular Networks in 3D},
#   author={Narotamo, Hemaxi and Silveira, Margarida and Franco, Cl{\'a}udio A},
#   journal={Arteriosclerosis, Thrombosis, and Vascular Biology},
#   year={2024},
#   publisher={Am Heart Assoc}
# }
#
# Modified by: Cigliola Lab
# Modification year: 2026
#
# Modifications include:
# - Gaussian smoothing of 3D binary segmentation masks.
# - Iterative pruning of short skeleton branches.
# - Removal of small disconnected skeleton fragments.
# - Additional branch-level radius measurements and CSV output.
# - Changes to mask orientation and vascular density calculations.
#
# This file is a modified version of software distributed
# under the GNU General Public License version 3.
#
# SPDX-License-Identifier: GPL-3.0-only
#
# See the accompanying LICENSE file for the full license.

#3D Retinal Vasculature Quantification
import pandas as pd
from skimage.morphology import binary_erosion, binary_dilation, convex_hull_image, skeletonize_3d, label
from skimage import draw
from skimage.measure import regionprops
import cv2
from skan import Skeleton, summarize
import numpy as np
import os
from scipy import signal
import tifffile
import scipy.ndimage as ndi
from ConcaveHull import concaveHull
from PIL import Image, ImageDraw
from scipy.sparse.csgraph import shortest_path
from skan.csr import skeleton_to_csgraph
from scipy import ndimage

masks_dir = r'./vasculature_masks/'
resolution_file = r'./resolution.xlsx'

# Modification: Mask smoothing parameters
SMOOTH_SIGMA = 1.0
SMOOTH_THRESHOLD = 0.5

# Modification: Pruning parameters
MIN_SPUR_LENGTH = 15       # um
MIN_FRAGMENT_SIZE = 15     # voxels
MAX_PRUNING_PASSES = 10

resolution = pd.read_excel(resolution_file)

#Function for the computation of the number of bifurcations and end points
def branching_points(branch_data):
    branch_points=0
    end_points=0
    node_origin = branch_data['node-id-src'].values.tolist()
    node_destination = branch_data['node-id-dst'].values.tolist()
    all_nodes = node_origin + node_destination
    aux_list = np.array(all_nodes)
    bpoints_id = []
    epoints_id = []
    for element in np.unique(aux_list):
        occur = all_nodes.count(element)
        if occur>=3:
            branch_points=branch_points+1
            bpoints_id.append(element)
        elif occur==1:
            end_points=end_points+1
            epoints_id.append(element)
    return branch_points, bpoints_id, end_points, epoints_id


def radius_3d_main(skeleton, branch_data, mask, boundary):
    pixel_graph, coordinates_ = skeleton_to_csgraph(skeleton, spacing=[1,1,1])
    dist_matrix, predecessors = shortest_path(pixel_graph, directed=True, indices=branch_data['node-id-src'].to_numpy(), return_predecessors=True)
    #dist_matrix has size (#sourceids as in len(branch_data['node-id-src']), #all nodes in the skeleton)
    
    ## iterate through each branch and check the direction
    all_major = []
    all_minor = []
    all_radii = []
    branch_records = [] # Modification: Inspecting all branch parameters

    for i in range(len(branch_data)):
        
        #node indices (i is the node-id-src, because it was used before to compute dist_matrix and predecessors)
        b =  int(branch_data.iloc[i]['node-id-dst']) 

        # Check if there is a path between the two nodes (a and b)
        if np.isinf(dist_matrix[i, b]):
            print("No path exists between node a and node b.")
            continue
        else:
            # Reconstruct the path from a to b
            path = [(coordinates_[0][b], coordinates_[1][b], coordinates_[2][b])]
            b = predecessors[i, b]
            while b >= 0:
                path.insert(0, (coordinates_[0][b], coordinates_[1][b], coordinates_[2][b]))
                b = predecessors[i, b]

            path = np.asarray(path)
            #print("Shortest path:", path)        

            #compute the direction of the branch
            delta_x = (branch_data.iloc[i]['image-coord-src-0'])-(branch_data.iloc[i]['image-coord-dst-0'])
            delta_y = (branch_data.iloc[i]['image-coord-src-1'])-(branch_data.iloc[i]['image-coord-dst-1'])
            delta_z = (branch_data.iloc[i]['image-coord-src-2'])-(branch_data.iloc[i]['image-coord-dst-2'])

            direction_unit = np.asarray([delta_x, delta_y, delta_z])
            direction_unit = direction_unit / np.linalg.norm(direction_unit)

            major_axes, minor_axes, radii = compute_radii_aux(path, mask, boundary, direction_unit)

            # Modification: Appending branch records
            branch_records.append({
                'branch-id':        i,
                'node-id-src':      branch_data.iloc[i]['node-id-src'],
                'node-id-dst':      branch_data.iloc[i]['node-id-dst'],
                'branch-length':    branch_data.iloc[i]['branch-distance'],
                'branch-type':      branch_data.iloc[i].get('branch-type', np.nan),
                'n-radius-samples': len(radii),
                'mean-radius':      np.mean(radii) if radii else np.nan,
                'mean-major-axis':  np.mean(major_axes) if major_axes else np.nan,
                'mean-minor-axis':  np.mean(minor_axes) if minor_axes else np.nan,
            })

            all_major = all_major + major_axes
            all_minor = all_minor + minor_axes
            all_radii = all_radii + radii
                
    return np.asarray(all_major), np.asarray(all_minor), np.asarray(all_radii), pd.DataFrame(branch_records) # Modification: Dataframe is branch records

def extract_2d_slice(segmentation_mask, boundary, point, direction_unit, radius=20):
    D = np.dot(direction_unit, point)
    min_point = np.maximum(point - radius, [0, 0, 0])
    max_point = np.minimum(point + radius, segmentation_mask.shape)
    
    grid_x, grid_y, grid_z = np.meshgrid(
        np.arange(min_point[0], max_point[0]),
        np.arange(min_point[1], max_point[1]),
        np.arange(min_point[2], max_point[2]),
        indexing='ij')
    
    voxel_centers = np.column_stack((grid_x.ravel(), grid_y.ravel(), grid_z.ravel()))
    distances = np.abs(np.dot(voxel_centers, direction_unit) - D)
    plane = (distances < 0.5).reshape(grid_x.shape)
    
    out_mask = np.zeros(plane.shape)
    out_mask = np.logical_and(plane, segmentation_mask[min_point[0]:max_point[0], min_point[1]:max_point[1], min_point[2]:max_point[2]])
    
    out_boundary = np.zeros(boundary.shape)
    out_boundary = np.logical_and(plane, boundary[min_point[0]:max_point[0], min_point[1]:max_point[1], min_point[2]:max_point[2]])
    
    new_point = point * (min_point == 0) + radius * (min_point != 0)

    return out_boundary, out_mask, new_point

def compute_radii_aux(path, mask, boundary, direction_unit):
    major_axes = []
    minor_axes = []
    radii = []
    tam_ = np.shape(path)[0]
    first_point = True
    for p in range(int(tam_/2), tam_):

        point = np.asarray(path[p])

        aux_boundary, aux_mask, point = extract_2d_slice(mask, boundary, point, direction_unit)

        aux_mask = label(aux_mask)
        
        l = aux_mask[point[0], point[1], point[2]]
        
        aux_boundary[aux_mask!=l] = 0
        
        indices_ = np.argwhere(aux_boundary) # get indices of the contour

        if np.shape(indices_)[0]>0:

            all_distances = np.sqrt(np.sum((indices_ - point)**2, axis=-1)) #Euclidean distance
            #from the point to each point in the boundary

            major_curr = np.max(all_distances)
            minor_curr = np.min(all_distances)
            
            if first_point:
                major_axes.append(major_curr)
                minor_axes.append(minor_curr)
                radii.append(np.mean(all_distances))
                first_point = False
            else:
                delta_radius_major = np.abs(major_curr-major_axes[-1])
                delta_radius_minor = np.abs(minor_curr-minor_axes[-1])
                if delta_radius_major<4:
                    major_axes.append(major_curr)
                    minor_axes.append(minor_curr)
                    radii.append(np.mean(all_distances))
                else:
                    break
            
    path = np.flip(path,0)
    for p in range(int(tam_/2), tam_):

        point = np.asarray(path[p])

        aux_boundary, aux_mask, point = extract_2d_slice(mask, boundary, point, direction_unit)

        aux_mask = label(aux_mask)
        
        l = aux_mask[point[0], point[1], point[2]]
        
        aux_boundary[aux_mask!=l] = 0
        
        indices_ = np.argwhere(aux_boundary) # get indices of the contour

        if np.shape(indices_)[0]>0:

            all_distances = np.sqrt(np.sum((indices_ - point)**2, axis=-1)) #Euclidean distance
            #from the point to each point in the boundary
            
            major_curr = np.max(all_distances)
            minor_curr = np.min(all_distances)
            
            if first_point:
                major_axes.append(major_curr)
                minor_axes.append(minor_curr)
                radii.append(np.mean(all_distances))
                first_point = False
            else:
                delta_radius_major = np.abs(major_curr-major_axes[-1])
                delta_radius_minor = np.abs(minor_curr-minor_axes[-1])
                if delta_radius_major<4:
                    major_axes.append(major_curr)
                    minor_axes.append(minor_curr)
                    radii.append(np.mean(all_distances))
                else:
                    break

    return major_axes, minor_axes, radii

def compute_chull(mask):
    ry = 100
    rx = 100
    #mask = tifffile.imread(msk)
    mask = np.max(mask, axis=-1)
    print('mask shape: {}'.format(np.shape(mask)))
    x,y = np.shape(mask)
    mask = cv2.resize(mask, (ry,rx)) #resize the mask to decrease computational cost
    mask[mask!=0] = 255.0
    mask_edges = mask - (ndimage.morphology.binary_erosion(mask)*255.0) #obtain the edges to compute concave hull

    #get the coordinates (x,y) of the points belonging to the edges of the mask
    rows, cols = np.where(mask_edges == 255)
    cols = np.expand_dims(cols, axis=-1)
    rows = np.expand_dims(rows, axis=-1)
    points_2d = np.concatenate((cols, rows), axis=-1)

    #compute the concaveHull
    hull = concaveHull(points_2d,5)   #https://github.com/sebastianbeyer/concavehull

    #convert the points into a binary mask (chull)
    polygon = []
    for i in range(np.shape(hull)[0]):
        polygon.append(hull[i][0])
        polygon.append(hull[i][1])

    if sum(polygon)==0:
        chull = convex_hull_image(mask)
        final_chull = ((chull/np.max(chull))*1).astype('uint8')
    else:
        img = Image.new('L', (ry,rx), 0)
        ImageDraw.Draw(img).polygon(polygon, outline=1, fill=1)
        chull = np.array(img)

        #resize to the original size
        chull = cv2.resize(chull,(y,x))

        #save the concave hull
        chull = (chull*255.0).astype('uint8')

        #invert the convex hull for post-processing
        chull = 255.0 - chull

        properties = regionprops(label(chull))

        a=[]
        for r in properties:
            a.append(r.area)

        max_ = max(a)

        properties = [a for a in properties if a.area >= 0.05*max_]
        ## remove small regions from the mask as well
        chull_proc = np.zeros(np.shape(chull))
        for r in properties:
            chull_proc[r._label_image==r.label]=1

        #erode the processed chull
        chull_proc = chull_proc.astype('uint8')
        kernel = np.ones((55,55),np.uint8)
        chull_proc = cv2.erode(chull_proc,kernel,iterations = 1)

        #invert again
        chull_proc = 1-chull_proc
        chull_proc = (chull_proc*255.0).astype('uint8')

        #median filter to reduce staircase like borders
        final_chull = signal.medfilt2d(chull_proc, 55)
    
        final_chull = final_chull/np.max(final_chull)
        final_chull = (final_chull*1).astype('uint8')

    return final_chull

def _branch_paths(skel_arr, branch_data):
    """
    Reconstruct the voxel path belonging to every Skan branch.
    Returns a dict keyed by branch_data row index.
    """
    pixel_graph, coordinates_ = skeleton_to_csgraph(
        skel_arr,
        spacing=[1, 1, 1]
    )

    dist_matrix, predecessors = shortest_path(
        pixel_graph,
        directed=True,
        indices=branch_data['node-id-src'].to_numpy(),
        return_predecessors=True
    )

    paths = {}

    for i in range(len(branch_data)):
        b = int(branch_data.iloc[i]['node-id-dst'])
        if np.isinf(dist_matrix[i, b]):
            continue
        path = [
            (
                coordinates_[0][b],
                coordinates_[1][b],
                coordinates_[2][b]
            )
        ]
        bb = predecessors[i, b]
        while bb >= 0:
            path.insert(
                0,
                (
                    coordinates_[0][bb],
                    coordinates_[1][bb],
                    coordinates_[2][bb]
                )
            )
            bb = predecessors[i, bb]
        paths[branch_data.index[i]] = np.asarray(
            path,
            dtype=int
        )

    return paths

def smooth_binary_mask(mask, sigma=1.0, threshold=0.5):
    """
    Smooth a 3D binary mask using a Gaussian filter followed
    by re-thresholding.

    Parameters
    ----------
    mask : ndarray
        3D binary mask.

    sigma : float or tuple
        Gaussian sigma in voxels. A scalar applies equal
        smoothing in X, Y, and Z.

    threshold : float
        Threshold used to convert the blurred image back
        into a binary mask.

    Returns
    -------
    smoothed : ndarray
        Smoothed binary mask as uint8.
    """

    binary = (mask != 0).astype(np.float32)

    blurred = ndi.gaussian_filter(
        binary,
        sigma=sigma
    )

    smoothed = blurred >= threshold

    return smoothed.astype(np.uint8)

def _spur_prune(
        skel_arr,
        min_length=15,
        max_iterations=10,
        spacing=(1, 1, 1)
):
    """
    Iteratively remove short endpoint-to-junction skeleton branches.

    Parameters
    ----------
    skel_arr : ndarray
        Binary 3D skeleton.

    min_length : float
        Minimum terminal branch length to preserve.
        With spacing=(1,1,1) after isotropic resampling,
        this is in micrometers.

    max_iterations : int
        Maximum number of pruning passes.

    spacing : tuple
        Physical spacing used by Skan.

    Returns
    -------
    pruned : ndarray
        Pruned binary skeleton.

    iterations_run : int
        Number of pruning passes performed.

    total_removed : int
        Number of skeleton voxels removed.
    """

    pruned = (skel_arr > 0).astype(np.uint8)
    iterations_run = 0
    total_removed = 0

    for _ in range(max_iterations):
        if pruned.sum() == 0:
            break
        skel_obj = Skeleton(pruned, spacing=spacing)
        branch_data = summarize(skel_obj)
        
        if len(branch_data) == 0:
            break
        # Determine graph-node degree.
        degree = {}
        nodes = (
            branch_data['node-id-src'].tolist()
            + branch_data['node-id-dst'].tolist()
        )

        for node in nodes:
            degree[node] = degree.get(node, 0) + 1
        # Skan branch-type 1 = endpoint-to-junction.
        spur_rows = branch_data[
            (branch_data['branch-type'] == 1)
            & (branch_data['branch-distance'] < min_length)
        ]

        if len(spur_rows) == 0:
            break
        paths = _branch_paths(pruned, branch_data)
        removed_this_round = 0

        for idx in spur_rows.index:
            coords = paths.get(idx)
            if coords is None or len(coords) == 0:
                continue
            src = int(branch_data.loc[idx, 'node-id-src'])
            dst = int(branch_data.loc[idx, 'node-id-dst'])
            # Preserve the junction voxel itself.

            if degree.get(src, 0) >= 3:
                coords_to_clear = coords[1:]
            elif degree.get(dst, 0) >= 3:
                coords_to_clear = coords[:-1]
            else:
                coords_to_clear = coords

            if len(coords_to_clear) == 0:
                continue
            pruned[tuple(coords_to_clear.T)] = 0
            removed_this_round += len(coords_to_clear)

        total_removed += removed_this_round
        iterations_run += 1

        if removed_this_round == 0:
            break

    return pruned, iterations_run, total_removed

def _remove_small_fragments(skel_arr, min_size=15):
    """
    Remove disconnected skeleton components smaller than min_size voxels.
    Uses 26-connectivity in 3D.
    """
    if min_size <= 0:
        return skel_arr, 0

    labeled = label(skel_arr, connectivity=3)

    if labeled.max() == 0:
        return skel_arr, 0

    sizes = np.bincount(labeled.ravel())
    # Ignore background.
    sizes[0] = 0
    keep = sizes >= min_size
    cleaned = keep[labeled].astype(np.uint8)

    n_removed = int(
        np.sum(
            (sizes > 0)
            & (sizes < min_size)
        )
    )

    return cleaned, n_removed

ellipsoid = draw.ellipsoid(9,9,3, spacing=(1,1,1), levelset=False)
ellipsoid = ellipsoid.astype('uint8')
ellipsoid = ellipsoid[1:-1,1:-1,1:-1]

vessel_features = pd.DataFrame(columns=('Image', 'Group', 'Branching Points Density',
                                  'Vessel Density %', 'Avascular Volume %', 
                                  'Mean Branch Length', 'Mean Vessel Radius'))

i=0

mask_files = sorted(f for f in os.listdir(masks_dir) if f.lower().endswith(('.tif', '.tiff')))

for msk_name in mask_files:
    print('Mask Name: {}'.format(msk_name))
    
    #get the resolution information
    aux_res = resolution[resolution['Image'] == msk_name]
    dimx = aux_res['resx'].values[0]
    dimy = aux_res['resy'].values[0]
    dimz = aux_res['resz'].values[0]
    print('dimensions: {} {} {}'.format(dimx, dimy, dimz))

    #mask and region of interest (ROI)
    mask = tifffile.imread(os.path.join(masks_dir, msk_name))
    mask[mask!=0] = 1
    mask = mask.astype('uint8')

    #perform 3D morphological closing operation on the mask
    #mask = binary_dilation(mask, ellipsoid) # Modification: Disabling this line
    #mask = binary_erosion(mask, ellipsoid) # Modification: Disabling this line
    mask = mask*1
    mask = mask.astype('uint8')
    mask = np.transpose(mask, axes=(2,1,0)) #Modification: Converting masks from ZYX to XYZ
    
    print('Mask Shape: {}'.format(np.shape(mask)))

    chull = compute_chull(mask)

    # Perform resampling using cubic interpolation
    mask = ndi.zoom(mask, (dimx, dimy, dimz), order=0, mode='nearest')

    voxels_before_smoothing = int(mask.sum())

    # Modification: Smooth resampled mask
    mask = smooth_binary_mask(
        mask,
        sigma=SMOOTH_SIGMA,
        threshold=SMOOTH_THRESHOLD
    )

    voxels_after_smoothing = int(mask.sum())

    print(
        'Mask smoothing: '
        '{} -> {} voxels ({:+d})'.format(
            voxels_before_smoothing,
            voxels_after_smoothing,
            voxels_after_smoothing - voxels_before_smoothing
        )
    )

    chull = cv2.resize(chull, (np.shape(mask)[1], np.shape(mask)[0]))

    ch3d = convex_hull_image(mask)

    mask_roi = np.zeros(np.shape(mask))
    chull_3d = np.zeros(np.shape(mask))
    for z in range(0, np.shape(mask)[2]):
        chull_3d[:,:,z] = np.logical_and(chull, ch3d[:,:,z])
        mask_roi[:,:,z] = np.logical_and(mask[:,:,z], chull_3d[:,:,z]) #select the region of interest

    mask_roi = (mask_roi*1).astype('uint8')
    chull_3d = (chull_3d*1).astype('uint8')

    print('skeletonization')
    skeleton = skeletonize_3d(mask_roi)
    skeleton = skeleton.astype('uint8')

    # Modification: Graph pruning
    skeleton_before = int(skeleton.sum())

    skeleton, pruning_passes, spur_voxels_removed = _spur_prune(
        skeleton,
        min_length=MIN_SPUR_LENGTH,
        max_iterations=MAX_PRUNING_PASSES,
        spacing=(1, 1, 1)
    )

    # Remove small disconnected skeleton fragments.
    skeleton, fragments_removed = _remove_small_fragments(
        skeleton,
        min_size=MIN_FRAGMENT_SIZE
    )

    skeleton_after = int(skeleton.sum())

    print(
        'Skeleton pruning: '
        '{} -> {} voxels; '
        '{} spur voxels removed; '
        '{} fragments removed; '
        '{} pruning passes'.format(
            skeleton_before,
            skeleton_after,
            spur_voxels_removed,
            fragments_removed,
            pruning_passes
        )
    )

    #compute the vascular density and avascular area
    mask[chull_3d==0] = 100 #ignore the area outside the ROI
    total_area = len(chull_3d[chull_3d==1]) #total area of the ROI 
    physical_area = total_area * dimx * dimy * dimz #physical area of the ROI in um^3 ## Modification EDIT
    vasc_dens = (len(mask[mask==1]) / (total_area) ) * 100 #vascular density ## Modification EDIT
    avas_area = (len(mask[mask==0]) / (total_area) ) * 100 #avascular area ## Modification EDIT

    #features extracted based on the skeleton using the skan package
    branch_data = summarize(Skeleton(skeleton, spacing=[1,1,1]))
    bpoints, bids, epoints, eids = branching_points(branch_data)
    
    print('Skeletons Features Computed')
    mask[chull_3d==0] = 0
    mask = (mask*1).astype('uint8')

    ellipsoid = draw.ellipsoid(1,1,1, spacing=(1,1,1), levelset=False)
    ellipsoid = ellipsoid.astype('uint8')

    er = binary_erosion(mask, ellipsoid)
    boundaries = mask - er

    major_axes_final, minor_axes_final, radii_final, branch_df = radius_3d_main(skeleton, branch_data, mask, boundaries) # Modification: branch_df is branch records
    
    #add the features to the pandas dataframe
    vessel_features.loc[i] = [msk_name, msk_name.split('_')[0], bpoints/physical_area, ## Modification
                                      vasc_dens, avas_area, 
                                     (branch_data['branch-distance']).mean(), np.mean(radii_final)]
    i +=1

vessel_features.to_csv('./features3d.csv', index=False, sep=';')  #um and concave hull do gt, masks cycçlegan 10092022,postprocessed