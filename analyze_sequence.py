
import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import glob
from plyfile import PlyData
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter

# Set page config
st.set_page_config(page_title="3DGS 序列分析工具", layout="wide")

st.title("3DGS 序列分析仪表盘 (Sequential 3DGS Analysis)")

st.markdown("""
本工具用于分析 Frame-by-Frame 训练生成的 PLY 序列。
""")

# Sidebar for configuration
st.sidebar.header("配置")
default_path = "/home/crgj/wdd/output/girl_seq/ply_sequence"
input_dir = st.sidebar.text_input("PLY 序列目录", value=default_path)

@st.cache_data
def load_and_analyze_data(directory):
    if not os.path.exists(directory):
        return None, None, "目录不存在 (Directory not found)."

    ply_files = sorted(glob.glob(os.path.join(directory, "*.ply")))
    if not ply_files:
        return None, None, "未找到 .ply 文件 (No .ply files found)."

    # Parse filenames
    frame_pattern = re.compile(r"frame(\d+)")
    
    frames_data = []
    all_ids_lifetime = Counter()
    frame_id_sets = {} 
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_files = len(ply_files)
    
    # Store ID sets for adjacent frame comparison
    prev_ids = None
    
    for i, ply_path in enumerate(ply_files):
        filename = os.path.basename(ply_path)
        match = frame_pattern.search(filename)
        
        frame_idx = int(match.group(1)) if match else i
        
        status_text.text(f"正在处理 (Processing): {filename}...")
        
        # Read PLY
        try:
            plydata = PlyData.read(ply_path)
            vertex_element = plydata.elements[0]
            num_points = vertex_element.count
            
            # Check for ID property
            has_id = 'id' in [p.name for p in vertex_element.properties]
            
            current_ids = set()
            id_min = -1
            id_max = -1
            
            if has_id:
                ids = np.asarray(vertex_element['id'])
                current_ids = set(ids)
                if len(ids) > 0:
                    id_min = int(ids.min())
                    id_max = int(ids.max())
                else:
                    id_min, id_max = 0, 0
                
                # Update global lifetime counter
                all_ids_lifetime.update(current_ids)
                
                frame_id_sets[frame_idx] = current_ids
            
            # Frame-to-Frame analysis
            overlap_count = 0
            overlap_ratio = 0.0
            new_points = 0
            lost_points = 0
            
            if prev_ids is not None and has_id:
                intersection = current_ids.intersection(prev_ids)
                overlap_count = len(intersection)
                if len(prev_ids) > 0:
                    overlap_ratio = overlap_count / len(prev_ids)
                
                new_points = len(current_ids - prev_ids)
                lost_points = len(prev_ids - current_ids)
            elif prev_ids is None:
                 new_points = num_points

            frames_data.append({
                "Filename": filename,
                "Frame Index": frame_idx,
                "Point Count": num_points,
                "Has ID": has_id,
                "Overlap Count": overlap_count,
                "Overlap Ratio": overlap_ratio,
                "New Points": new_points,
                "Lost Points": lost_points,
                "ID Min": id_min,
                "ID Max": id_max
            })
            
            prev_ids = current_ids
            
        except Exception as e:
            st.error(f"读取错误 {filename}: {e}")
        
        progress_bar.progress((i + 1) / total_files)

    status_text.text("分析完成 (Analysis Complete).")
    progress_bar.empty()
    
    df = pd.DataFrame(frames_data)
    if not df.empty:
        df = df.sort_values("Frame Index")
    
    return df, frame_id_sets, all_ids_lifetime

if st.sidebar.button("开始分析 (Run Analysis)"):
    df, frame_id_sets, result = load_and_analyze_data(input_dir)
    
    if isinstance(result, str): # Error message
        st.error(result)
    else:
        all_ids_lifetime = result
        max_id_global = df["ID Max"].max() if not df.empty else 0
        all_frames = sorted(df["Frame Index"].unique())
        
        # 1. Basic Stats
        st.header("1. 基础统计 (Basic Stats)")
        col1, col2, col3 = st.columns(3)
        col1.metric("总帧数", len(df))
        col2.metric("最大 ID 编号", int(max_id_global))
        col3.metric("总点云数峰值", df["Point Count"].max())
        
        # 2. Consistency
        st.header("2. 时序一致性 (Temporal Consistency)")
        fig_consistency = go.Figure()
        fig_consistency.add_trace(go.Bar(x=df["Frame Index"], y=df["New Points"], name="新增点", marker_color='#60a5fa'))
        fig_consistency.add_trace(go.Bar(x=df["Frame Index"], y=df["Lost Points"], name="消失点", marker_color='#ef4444'))
        fig_consistency.add_trace(go.Scatter(x=df["Frame Index"], y=df["Overlap Ratio"], name="重叠率", line=dict(color='#22c55e', width=3), yaxis='y2'))
        fig_consistency.update_layout(yaxis2=dict(overlaying='y', side='right', range=[0, 1.1]))
        st.plotly_chart(fig_consistency, use_container_width=True)

        # 3. ID Trend
        st.header("3. ID 增长趋势")
        st.plotly_chart(px.line(df, x="Frame Index", y="ID Max", title="Max ID Trend"), use_container_width=True)
        
        # 4. Lifetime
        st.header("4. 寿命分布")
        lifetimes = list(all_ids_lifetime.values())
        st.plotly_chart(px.histogram(x=lifetimes, nbins=len(df), title="点存活帧数分布"), use_container_width=True)

        # 5. Individual Life Lines (Pulse View)
        st.header("5. 单点生存状态脉冲图 (Life Signals)")
        st.markdown("""
        此图展示选中 ID 的"生存信号"。
        *   **高电平 (1)**: 点存在
        *   **低电平 (0)**: 点消失
        不同的 ID 在 Y 轴上垂直堆叠。
        """)
        
        col_start, col_count = st.columns(2)
        start_id = col_start.number_input("起始 ID", min_value=0, max_value=int(max_id_global), value=0, step=10)
        count_id = col_count.number_input("查看数量", min_value=5, max_value=100, value=20)
        
        end_id = start_id + count_id
        target_ids = list(range(start_id, end_id))
        
        pulse_fig = go.Figure()
        
        # Create full timeline
        timeline = np.array(all_frames)
        
        # For each target ID, create the step line
        for i, pid in enumerate(target_ids):
            # Status array: 0 or 1 for each frame
            status = []
            for f in timeline:
                is_alive = 1 if (pid in frame_id_sets.get(f, set())) else 0
                status.append(is_alive)
            
            status = np.array(status)
            
            # We offset the line by 'i' so they stack
            # Base y = i
            # Pulse height = 0.8
            y_values = np.array([i] * len(status), dtype=float)
            y_values += status * 0.8
            
            # Use 'vh' line shape for step-like appearance
            pulse_fig.add_trace(go.Scatter(
                x=timeline, 
                y=y_values,
                mode='lines',
                line_shape='hv', # Horizontal then Vertical steps
                name=f"ID {pid}",
                line=dict(width=2),
                hoverinfo='x+name'
            ))

        pulse_fig.update_layout(
            title=f"ID {start_id} - {end_id} 生存信号 (Digital Pulse)",
            xaxis_title="Frame Index",
            yaxis_title="ID Offset (Stacked)",
            height=max(400, count_id * 30), # Auto height based on count
            showlegend=False,
            yaxis=dict(
                tickmode='array',
                tickvals=list(range(len(target_ids))),
                ticktext=[str(pid) for pid in target_ids]
            )
        )
        
        st.plotly_chart(pulse_fig, use_container_width=True)

else:
    st.info("请点击左侧 '开始分析'。")
