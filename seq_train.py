import os
import sys
import subprocess
import glob
import argparse
import shutil

#WDD 2025-12-31 逐帧训练自动化调度脚本

def main():
    parser = argparse.ArgumentParser(description="Sequential 3DGS Training Orchestrator")
    parser.add_argument("-s", "--source_root", required=True, help="Path to the root data directory (contains frame_XXXXXX folders)")
    parser.add_argument("-o", "--output_root", required=True, help="Path to the root output directory")
    parser.add_argument("--k", type=int, default=10, help="Keyframe interval")
    parser.add_argument("--iter_first", type=int, default=30000)
    parser.add_argument("--iter_key", type=int, default=10000)
    parser.add_argument("--iter_nonkey", type=int, default=2000)
    parser.add_argument("--lambda_pos", type=float, default=0.1)
    parser.add_argument("--lambda_pos2", type=float, default=0.5)
    
    args, unknown = parser.parse_known_args()

    # 1. 搜寻所有帧目录
    frame_dirs = sorted(glob.glob(os.path.join(args.source_root, "frame*")))
    if not frame_dirs:
        print(f"No frame directories found in {args.source_root}")
        return

    print(f"Found {len(frame_dirs)} frames. Starting sequential training...")

    prev_ply = None
    prev_prev_ply = None

    for i, frame_path in enumerate(frame_dirs):
        frame_name = os.path.basename(frame_path)
        output_dir = os.path.join(args.output_root, frame_name)
        
        # 2. 准备 sparse 目录兼容性
        # 2. 准备 sparse 目录兼容性
        sparse_path = os.path.join(frame_path, "sparse")
        shared_sparse = os.path.join(args.source_root, "sparse")
        
        if os.path.exists(shared_sparse):
            # Clean up existing link or empty dir to ensure correctness
            if os.path.islink(sparse_path):
                os.unlink(sparse_path)
            elif os.path.isdir(sparse_path) and not os.listdir(sparse_path):
                os.rmdir(sparse_path)
            
            if not os.path.exists(sparse_path):
                print(f"Creating symlink for sparse in {frame_name}")
                os.symlink("../sparse", sparse_path)

        # 3. 确定当前帧策略
        is_first = (i == 0)
        is_key = (i % args.k == 0)
        iters = args.iter_first if is_first else (args.iter_key if is_key else args.iter_nonkey)
        
        # 4. 构建训练命令
        cmd = [
            sys.executable, "train.py",
            "-s", frame_path,
            "-m", output_dir,
            "--iterations", str(iters)
        ]
        
        # 增加未解析的参数 (如 --port等)
        cmd.extend(unknown)

        if not is_first:
            # Warm-start
            cmd.extend(["--init_ply", prev_ply])
            # Temporal Regularization
            cmd.extend(["--temporal_ref_1", prev_ply])
            cmd.extend(["--lambda_temp_pos", str(args.lambda_pos)])
            
            if prev_prev_ply and args.lambda_pos2 > 0:
                cmd.extend(["--temporal_ref_2", prev_prev_ply])
                cmd.extend(["--lambda_temp_pos2", str(args.lambda_pos2)])
            
            # 拓扑控制
            if not is_key:
                cmd.append("--freeze_topology") # 非关键帧冻结拓扑
        
        print(f"\n>>> Training {frame_name} | Iters: {iters} | Keyframe: {is_key}")
        print(f"Command: {' '.join(cmd)}")
        
        # 执行训练
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Training failed for {frame_name}")
            break

        # 5. 更新参考 PLY 路径
        # 假设输出路径结构为 output_dir/point_cloud/iteration_XXXX/point_cloud.ply
        last_ply = os.path.join(output_dir, "point_cloud", f"iteration_{iters}", "point_cloud.ply")
        if not os.path.exists(last_ply):
            # 尝试搜索最大迭代数
                latest_iter_dir = sorted(iters_dirs, key=lambda x: int(x.split('_')[-1]))[-1]
                last_ply = os.path.join(latest_iter_dir, "point_cloud.ply")

        # WDD 2025-12-31 Copy final PLY to common sequence directory
        if os.path.exists(last_ply):
            seq_ply_dir = os.path.join(args.output_root, "ply_sequence")
            os.makedirs(seq_ply_dir, exist_ok=True)
            dst_ply = os.path.join(seq_ply_dir, f"{frame_name}.ply")
            shutil.copy2(last_ply, dst_ply)
            print(f"Copied {last_ply} -> {dst_ply}")
        else:
            print(f"Warning: Could not find output PLY for {frame_name}")

        prev_prev_ply = prev_ply
        prev_ply = last_ply

    print("\nSequential training task complete.")

if __name__ == "__main__":
    main()
