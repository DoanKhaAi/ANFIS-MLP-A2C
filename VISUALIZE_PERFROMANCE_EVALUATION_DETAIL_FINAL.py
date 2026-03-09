import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.lines import Line2D

# Định nghĩa đường dẫn đến các file
file_paths = {
    'Density 20%': 'evaluation-results\\comparison_detailed_episodes_density20.xlsx',
    'Density 30%': 'evaluation-results\\comparison_detailed_episodes_density30.xlsx',
    'Density 40%': 'evaluation-results\\comparison_detailed_episodes_density40.xlsx'
}

# Màu sắc cho 3 phương pháp
colors = {
    'NSFPN-ANFIS (Our Method)': '#2E86AB',  # Xanh dương
    'Rule-Based Fuzzy': '#A23B72',           # Tím
    'ANFIS-Direct': '#F18F01'                # Cam
}

# Tên hiển thị cho các phương pháp
display_names = {
    'NSFPN-ANFIS (Our Method)': 'Our Method',
    'Rule-Based Fuzzy': 'Rule-Based',
    'ANFIS-Direct': 'ANFIS-Direct'
}

# Tên các sheet chứa dữ liệu cho từng phương pháp
method_sheets = {
    'NSFPN-ANFIS (Our Method)': 'NSFPN-ANFIS (Our Method)',
    'Rule-Based Fuzzy': 'Rule-Based Fuzzy',
    'ANFIS-Direct': 'ANFIS-Direct'
}

# Kiểm tra các file có tồn tại không
for density, file_path in file_paths.items():
    if not os.path.exists(file_path):
        print(f"Không tìm thấy file tại đường dẫn: {file_path}")
        print("Vui lòng kiểm tra lại đường dẫn hoặc tên file.")
        exit()

# Dictionary để lưu dữ liệu từ các file
data_by_density = {}

# Đọc dữ liệu từ các file
for density, file_path in file_paths.items():
    print(f"Đang đọc dữ liệu từ file {density}...")
    data_by_density[density] = {}
    
    # Đọc từng sheet cho mỗi phương pháp
    for method, sheet_name in method_sheets.items():
        try:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            data_by_density[density][method] = df
            print(f"  - Đã đọc sheet {sheet_name} cho phương pháp {display_names[method]}")
        except Exception as e:
            print(f"  - Lỗi khi đọc sheet {sheet_name}: {e}")
            data_by_density[density][method] = None

# ============================================
# HÌNH 1: Biểu đồ Success (dạng cột với 2 đường)
# ============================================
fig1, axes1 = plt.subplots(1, 3, figsize=(24, 6))
fig1.suptitle('Success Rate Comparison Across Different Obstacle Densities', fontweight='bold', fontsize=16)

for idx, (density, data) in enumerate(data_by_density.items()):
    ax = axes1[idx]
    
    # Lấy dữ liệu Success từ 3 phương pháp
    success_data = {}
    max_len = 0
    
    for method, df in data.items():
        if df is not None and 'Success' in df.columns:
            success_data[method] = df['Success'].values
            max_len = max(max_len, len(success_data[method]))
    
    x = np.arange(max_len)
    
    # Vị trí 2 đường cho mỗi phương pháp
    y_positions = {
        'NSFPN-ANFIS (Our Method)': 0.75,
        'Rule-Based Fuzzy': 0.45,
        'ANFIS-Direct': 0.15
    }
    
    # Vẽ 3 đường ngang chính (màu đen)
    for y in y_positions.values():
        ax.axhline(y=y, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # Vẽ các cột dọc (vertical lines) cho tất cả các trial
    for i in range(max_len):
        ax.axvline(x=i, ymin=0, ymax=1, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Vẽ các vạch màu cho mỗi phương pháp khi Success = 1
    for method, y_pos in y_positions.items():
        if method in success_data:
            success_indices = np.where(success_data[method] == 1)[0]
            y_min = y_pos - 0.1
            y_max = y_pos + 0.1
            for i in success_indices:
                if i < max_len:
                    ax.vlines(x=i, ymin=y_min, ymax=y_max, 
                             color=colors[method], linewidth=1, alpha=0.7, zorder=4)
    
    # Tạo legend cho các phương pháp với tên hiển thị
    legend_elements = [Line2D([0], [0], color=colors[method], lw=2, label=display_names[method]) 
                      for method in colors.keys()]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8, framealpha=0.9)
    
    # Tùy chỉnh biểu đồ
    ax.set_xlim(-2, max_len + 2)
    ax.set_ylim(0, 0.9)
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([display_names[method] for method in y_positions.keys()], 
                       rotation=90, va='center', fontsize=8)
    ax.set_xlabel('Episode Number', fontsize=10)
    ax.set_title(f'{density}', fontweight='bold', fontsize=12)
    ax.grid(False)
    ax.set_facecolor('#f8f9fa')

plt.tight_layout()
plt.subplots_adjust(wspace=0.15)
filename1 = 'Image/methods_comparison_success.png'
os.makedirs('Image', exist_ok=True)
plt.savefig(filename1, dpi=300, bbox_inches='tight')
print(f"Đã lưu hình 1 tại: {filename1}")
plt.show()

# ============================================
# HÌNH 2: Biểu đồ Steps to Goal (dạng đường)
# ============================================
fig2, axes2 = plt.subplots(1, 3, figsize=(24, 6))
fig2.suptitle('Steps to Goal Comparison Across Different Obstacle Densities', fontweight='bold', fontsize=16)

for idx, (density, data) in enumerate(data_by_density.items()):
    ax = axes2[idx]
    
    # Vẽ biểu đồ đường cho Steps_to_Goal
    for method, df in data.items():
        if df is not None and 'Steps_to_Goal' in df.columns:
            steps_data = df['Steps_to_Goal'].values
            x = np.arange(len(steps_data))
            
            # Xử lý giá trị NaN (trong ANFIS-Direct có thể có NaN)
            valid_indices = ~np.isnan(steps_data)
            if np.any(valid_indices):
                x_valid = x[valid_indices]
                steps_valid = steps_data[valid_indices]
                
                ax.plot(x_valid, steps_valid, marker='o', linestyle='-', linewidth=1.5, 
                       markersize=3, color=colors[method], label=display_names[method], alpha=0.7)
    
    # Tùy chỉnh biểu đồ
    ax.set_xlabel('Episode Number', fontsize=10)
    ax.set_ylabel('Steps to Goal', fontsize=10)
    ax.set_title(f'{density}', fontweight='bold', fontsize=12)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_facecolor('#f8f9fa')

plt.tight_layout()
plt.subplots_adjust(wspace=0.15)
filename2 = 'Image/methods_comparison_steps.png'
plt.savefig(filename2, dpi=300, bbox_inches='tight')
print(f"Đã lưu hình 2 tại: {filename2}")
plt.show()

# ============================================
# HÌNH 3: Biểu đồ Collision Rate (dạng đường)
# ============================================
fig3, axes3 = plt.subplots(1, 3, figsize=(24, 6))
fig3.suptitle('Collision Rate Comparison Across Different Obstacle Densities', fontweight='bold', fontsize=16)

for idx, (density, data) in enumerate(data_by_density.items()):
    ax = axes3[idx]
    
    # Vẽ biểu đồ đường cho Collision_Rate
    for method, df in data.items():
        if df is not None and 'Collision_Rate' in df.columns:
            collision_data = df['Collision_Rate'].values
            x = np.arange(len(collision_data))
            
            # Xử lý giá trị NaN
            valid_indices = ~np.isnan(collision_data)
            if np.any(valid_indices):
                x_valid = x[valid_indices]
                collision_valid = collision_data[valid_indices]
                
                ax.plot(x_valid, collision_valid, marker='s', linestyle='-', linewidth=1.5, 
                       markersize=3, color=colors[method], label=display_names[method], alpha=0.7)
    
    # Tùy chỉnh biểu đồ
    ax.set_xlabel('Episode Number', fontsize=10)
    ax.set_ylabel('Collision Rate (%)', fontsize=10)
    ax.set_title(f'{density}', fontweight='bold', fontsize=12)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_facecolor('#f8f9fa')

plt.tight_layout()
plt.subplots_adjust(wspace=0.15)
filename3 = 'Image/methods_comparison_collision.png'
plt.savefig(filename3, dpi=300, bbox_inches='tight')
print(f"Đã lưu hình 3 tại: {filename3}")
plt.show()

# ============================================
# HÌNH 4: Biểu đồ Summary Statistics (dạng cột)
# ============================================
fig4, axes4 = plt.subplots(2, 3, figsize=(18, 10))
fig4.suptitle('Summary Statistics Comparison Across Methods and Densities', fontweight='bold', fontsize=16)

# Đọc dữ liệu từ sheet Summary_Statistics
summary_data = {}
for density, file_path in file_paths.items():
    try:
        df_summary = pd.read_excel(file_path, sheet_name='Summary_Statistics')
        summary_data[density] = df_summary
    except Exception as e:
        print(f"Lỗi khi đọc Summary_Statistics từ {density}: {e}")
        summary_data[density] = None

metrics = [
    ('Avg_Collision_Rate', 'Average Collision Rate (%)', axes4[0, :]),
    ('Std_Collision_Rate', 'Std Collision Rate (%)', axes4[1, :])
]

for row_idx, (metric, ylabel, ax_row) in enumerate(metrics):
    for col_idx, (density, ax) in enumerate(zip(data_by_density.keys(), ax_row)):
        if summary_data[density] is not None:
            df = summary_data[density]
            methods = df['Method'].values
            values = df[metric].values
            
            # Tạo danh sách tên hiển thị
            display_methods = [display_names.get(m, m.split()[0]) for m in methods]
            
            x = np.arange(len(methods))
            bars = ax.bar(x, values, color=[colors.get(m, '#808080') for m in methods], alpha=0.7)
            
            ax.set_xlabel('Method', fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f'{density}', fontweight='bold', fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(display_methods, rotation=45, ha='right', fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            
            # Thêm giá trị lên đầu cột
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.1f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
filename4 = 'Image/methods_comparison_summary.png'
plt.savefig(filename4, dpi=300, bbox_inches='tight')
print(f"Đã lưu hình 4 tại: {filename4}")
plt.show()

# ============================================
# In thống kê tóm tắt
# ============================================
print("\n" + "="*60)
print("THỐNG KÊ TÓM TẮT CHO CÁC PHƯƠNG PHÁP")
print("="*60)

for density, data in summary_data.items():
    if data is not None:
        print(f"\n{density}:")
        print("-"*40)
        for _, row in data.iterrows():
            method = row['Method']
            display_method = display_names.get(method, method)
            print(f"\n{display_method}:")
            print(f"  Success Rate: {row['Avg_Success_Rate']:.1f}%")
            print(f"  Steps to Goal (avg): {row['Avg_Steps_When_Success']:.2f}")
            print(f"  Collision Rate (avg): {row['Avg_Collision_Rate']:.2f}%")
            print(f"  Reward (avg): {row['Avg_Reward']:.1f}")