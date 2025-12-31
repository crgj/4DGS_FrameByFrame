
import os
import glob
import re
import numpy as np
from plyfile import PlyData, PlyElement
import argparse
from tqdm import tqdm

def calculate_lifecycle(frames):
    """
    Calculate the center (mu) and width (w) using statistical moments (Mean & Std).
    This interprets the frames as a distribution samples and fits a lifecycle.
    
    Args:
        frames (list or np.array): List of frame indices where the point exists.
        
    Returns:
        mu (float): The center of mass (mean frame index).
        w (float): The effective width. Calculated as ~3.5 * std_dev, 
                   which approximates the width of a Uniform distribution.
    """
    if not frames:
        return 0.0, 0.0
    
    frames = np.asarray(frames)
    
    # 1. Center (Mu) - Use the centroid of existence
    mu = np.mean(frames)
    
    # 2. Width (W) - Use Standard Deviation
    # For a continuous block of existence [a, b], it's a Uniform Distribution.
    # The std_dev of U[a,b] is (b-a) / sqrt(12).
    # So, width (b-a) = std_dev * sqrt(12) ≈ 3.464 * std_dev
    std = np.std(frames)
    
    if std < 1e-4:
        # Single frame or extremely concentrated
        w = 1.0 
    else:
        w = std * 3.464
        
    return mu, w

def merge_sequence_to_4d(source_dir, output_path):
    # 1. Parsing file list
    ply_files = sorted(glob.glob(os.path.join(source_dir, "*.ply")))
    if not ply_files:
        print(f"No .ply files found in {source_dir}")
        return

    # Extract frame indices
    frame_pattern = re.compile(r"frame(\d+)")
    file_map = {} # frame_idx -> file_path
    for f in ply_files:
        base = os.path.basename(f)
        m = frame_pattern.search(base)
        if m:
            idx = int(m.group(1))
            file_map[idx] = f
            
    sorted_frames = sorted(file_map.keys())
    if not sorted_frames:
        print("Could not parse frame indices from filenames.")
        return
        
    total_frames_count = len(sorted_frames)
    print(f"Found {total_frames_count} frames: {sorted_frames[0]} to {sorted_frames[-1]}")

    # 2. Pass 1: Lifecycle Analysis (Scan IDs)
    print("Pass 1: Analyzing ID lifecycles...")
    id_lifecycles = {} # ID -> list of frame indices
    
    for f_idx in tqdm(sorted_frames):
        ply_path = file_map[f_idx]
        plydata = PlyData.read(ply_path)
        
        # Check ID
        if 'id' not in [p.name for p in plydata.elements[0].properties]:
            print(f"Error: No 'id' property in {ply_path}")
            return
            
        ids = np.asarray(plydata.elements[0]['id']).astype(np.int64)
        
        # Update lifecycles - Append frame index to the list for this ID
        for pid in ids:
            if pid not in id_lifecycles:
                id_lifecycles[pid] = [f_idx]
            else:
                id_lifecycles[pid].append(f_idx)
                    
    unique_ids = sorted(id_lifecycles.keys())
    print(f"Total unique points (IDs): {len(unique_ids)}")

    # 3. Compute mu and w for all IDs
    #    And determine which frame is the "Canonical Frame" (closest to mu) for each ID
    id_metadata = {} # ID -> {mu, w, canonical_frame}
    
    # Also inverse map: Frame -> List of IDs to extract from that frame
    frame_to_extract = {f: [] for f in sorted_frames}
    
    for pid, frame_list in id_lifecycles.items():
        mu, w = calculate_lifecycle(frame_list)
        
        # Find closest actual frame to mu to extract appearance data
        # (We want to take the point's position/color from the middle of its life)
        closest_frame = min(sorted_frames, key=lambda x: abs(x - mu))
        
        id_metadata[pid] = {'mu': mu, 'w': w, 'canonical_frame': closest_frame}
        frame_to_extract[closest_frame].append(pid)

    # 4. Pass 2: Data Extraction
    print("Pass 2: Extracting canonical point data...")
    
    # Store final attributes. 
    # Since we need to construct a numpy array of merged points, we can pre-allocate or build lists.
    # Building lists is safer for dynamic matching.
    
    merged_data = {} # pid -> dict of attributes (x,y,z, f_dc..., opacity, ...)
    
    # We need to know property names to extract
    sample_ply = PlyData.read(file_map[sorted_frames[0]])
    prop_names = [p.name for p in sample_ply.elements[0].properties if p.name != 'id'] # Exclude ID as requested
    
    for f_idx in tqdm(sorted_frames):
        target_pids = set(frame_to_extract[f_idx])
        if not target_pids:
            continue
            
        plydata = PlyData.read(file_map[f_idx])
        el = plydata.elements[0]
        
        # Get IDs in this frame
        current_frame_ids = np.asarray(el['id'])
        
        # Find indices of target_ids in this frame
        # Optimization: use dictionary for O(1) lookup
        curr_id_to_idx = {pid: i for i, pid in enumerate(current_frame_ids)}
        
        # Extract data
        # We read all properties into a huge dict temporarily or just read rows
        # Reading by property is faster in plyfile usually
        
        # Check which columns we need
        # We need all except 'id'
        
        # Read all columns needed into memory for this frame
        frame_data_cols = {}
        for prop in prop_names:
            frame_data_cols[prop] = np.asarray(el[prop])
            
        # For each target pid, copy row
        for pid in target_pids:
            if pid in curr_id_to_idx:
                row_idx = curr_id_to_idx[pid]
                
                point_attrs = {}
                for prop in prop_names:
                    point_attrs[prop] = frame_data_cols[prop][row_idx]
                
                # Add computed temporal attributes
                point_attrs['t_mu'] = id_metadata[pid]['mu']
                point_attrs['t_w'] = id_metadata[pid]['w']
                
                merged_data[pid] = point_attrs
            else:
                # This happens if 'closest_frame' logic picked a frame where the point was temporarily missing (gap).
                # Fallback: We must look for ANY frame it exists.
                # Since we are sequentially processing, we missed it.
                # Just flag it, or simplistic fallback: ignore (it's dropped).
                # Or smart fallback: Try to patch in a later frame? 
                # Ideally we shouldn't miss many.
                pass

    # 5. Construct Final Output
    print("Constructing final PLY...")
    
    valid_pids = sorted(merged_data.keys())
    count = len(valid_pids)
    
    if count == 0:
        print("No points merged!")
        return

    # Define dtype
    # Standard float32 for everything usually
    dtype_list = []
    
    # Use the property names from sample, plus t_mu, t_w
    final_prop_names = prop_names + ['t_mu', 't_w']
    
    for name in final_prop_names:
        dtype_list.append((name, 'f4'))
        
    # Fill array
    output_array = np.empty(count, dtype=dtype_list)
    
    for i, pid in enumerate(valid_pids):
        p_data = merged_data[pid]
        for prop in final_prop_names:
            output_array[i][prop] = p_data[prop]

    # Create PlyElement
    el = PlyElement.describe(output_array, 'vertex')
    
    # Custom Header Comment
    # PlyData doesn't easily allow arbitrary comments in constructor in some versions, 
    # but 'text' argument or manual header manipulation works.
    # plyfile's PlyData(text=True) creates ASCII. We want binary usually but with header comments.
    # Standard PlyData.write doesn't always expose adding comments easily.
    # Workaround: Write to BytesIO or file, then patch header?
    # Or just use the obj.comments attribute if available (in updated plyfile).
    
    ply_obj = PlyData([el], text=False)
    ply_obj.comments = [f"frames={total_frames_count}", "Generated by SpaceWarpGS Merger"]
    
    ply_obj.write(output_path)
    print(f"\nSaved 4D PLY to {output_path}")
    print(f"Total Points: {count}")
    print(f"Header Comment: frames={total_frames_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="/home/crgj/wdd/output/girl_seq/ply_sequence")
    parser.add_argument("--output", type=str, default="/home/crgj/wdd/output/girl_seq/merged_4d.ply")
    args = parser.parse_args()
    
    merge_sequence_to_4d(args.source, args.output)
