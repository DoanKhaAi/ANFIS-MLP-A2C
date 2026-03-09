import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ====================== DỮ LIỆU ======================
# Mật độ mê cung
maze_densities = ['20%', '30%', '40%']
x = np.arange(len(maze_densities))  # vị trí trên trục X
width = 0.25  # độ rộng của mỗi cột

# Tên phương pháp
methods = ['Our method', 'Rule-Based', 'ANFIS Direct']

# Dữ liệu Success Rate (SR) - phần trăm
sr_data = np.array([
    [100, 100, 100],    # NSF-ANFIS
    [100, 100, 0],      # Rule-Based 
    [0, 4, 7]           # ANFIS Direct
])

# Dữ liệu Average Steps to Goal (ASG)
asg_data = np.array([
    [18.21, 18.13, 18.90],   # NSF-ANFIS
    [18.00, 18.00, 200.00],  # Rule-Based Fuzzy
    [200.00, 159.75, 168.29] # ANFIS Direct
])

# Dữ liệu Coverage Rate (CR)
cr_data = np.array([
    [2.34, 2.17, 18.43],     # NSF-ANFIS
    [0, 0, 0],               # Rule-Based Fuzzy
    [84.58, 68.41, 57.28]    # ANFIS Direct
])

# Màu sắc cho từng phương pháp (tuân thủ nguyên tắc tiếp cận màu sắc)
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # Blue, Orange, Green
# Giải thích: #1f77b4 (xanh dương đậm), #ff7f0e (cam), #2ca02c (xanh lá)

# ====================== THIẾT LẬP FIGURE ======================
fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

# Cải thiện chất lượng đồ họa
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# ====================== BIỂU ĐỒ 1: SUCCESS RATE (SR) ======================
ax1 = axes[0]

# Vẽ các cột cho từng phương pháp
for i in range(len(methods)):
    offset = (i - 1) * width  # Căn giữa nhóm cột
    bars = ax1.bar(x + offset, sr_data[i], width, 
                   label=methods[i], color=colors[i],
                   edgecolor='black', linewidth=0.8,
                   zorder=3)  # zorder cao hơn grid
    
    # Thêm giá trị số trên đỉnh cột
    for j, rect in enumerate(bars):
        height = rect.get_height()
        if height > 0:  # Chỉ hiển thị giá trị > 0
            va_pos = 'bottom' if height < 95 else 'top'
            y_pos = height + 1 if height < 95 else height - 3
            color = 'black' if height < 95 else 'black'
            ax1.text(rect.get_x() + rect.get_width()/2., y_pos,
                    f'{int(height)}%' if methods[i] != 'ANFIS Direct' else f'{height}%',
                    ha='center', va=va_pos, fontsize=9, fontweight='bold',
                    color=color, zorder=4)

# Cấu hình trục
ax1.set_xlabel('Maze Density', fontweight='bold')
ax1.set_ylabel('Success Rate (%)', fontweight='bold')
ax1.set_title('(a) Success Rate (SR)', fontweight='bold', pad=12)
ax1.set_xticks(x)
ax1.set_xticklabels(maze_densities)
ax1.set_ylim([0, 110])
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
ax1.yaxis.set_major_locator(plt.MultipleLocator(20))

# Thêm grid
ax1.grid(True, axis='y', linestyle='--', alpha=0.4, linewidth=0.6, zorder=0)
ax1.set_axisbelow(True)

# Thêm đường baseline 100%
ax1.axhline(y=100, color='red', linestyle=':', alpha=0.5, linewidth=1, zorder=1)

# ====================== BIỂU ĐỒ 2: AVERAGE STEPS TO GOAL (ASG) ======================
ax2 = axes[1]

for i in range(len(methods)):
    offset = (i - 1) * width
    bars = ax2.bar(x + offset, asg_data[i], width,
                   label=methods[i], color=colors[i],
                   edgecolor='black', linewidth=0.8,
                   zorder=3)
    
    # Thêm giá trị số (chỉ hiển thị cho giá trị < 50)
    for j, rect in enumerate(bars):
        height = rect.get_height()
        
        ax2.text(rect.get_x() + rect.get_width()/2., height + 3,
                f'{height:.2f}' if height % 1 != 0 else f'{int(height)}',
                ha='center', va='bottom', fontsize=9, fontweight='bold',
                color='black', zorder=4)

# Cấu hình trục
ax2.set_xlabel('Maze Density', fontweight='bold')
ax2.set_ylabel('Average Steps', fontweight='bold')
ax2.set_title('(b) Average Steps to Goal (ASG)', fontweight='bold', pad=12)
ax2.set_xticks(x)
ax2.set_xticklabels(maze_densities)
ax2.set_ylim([0, 220])
ax2.yaxis.set_major_locator(plt.MultipleLocator(40))

# Grid
ax2.grid(True, axis='y', linestyle='--', alpha=0.4, linewidth=0.6, zorder=0)
ax2.set_axisbelow(True)

# ====================== BIỂU ĐỒ 3: COVERAGE RATE (CR) ======================
ax3 = axes[2]

for i in range(len(methods)):
    offset = (i - 1) * width
    bars = ax3.bar(x + offset, cr_data[i], width,
                   label=methods[i], color=colors[i],
                   edgecolor='black', linewidth=0.8,
                   zorder=3)
    
    # Thêm giá trị số (không hiển thị giá trị 0)
    for j, rect in enumerate(bars):
        height = rect.get_height()
        if height > 0.5:  # Bỏ qua giá trị 0
            va_pos = 'bottom' if height < 80 else 'top'
            y_pos = height + 1.5 if height < 80 else height - 4
            color = 'black' if height < 80 else 'black'
            ax3.text(rect.get_x() + rect.get_width()/2., y_pos,
                    f'{height:.2f}',
                    ha='center', va=va_pos, fontsize=9, fontweight='bold',
                    color=color, zorder=4)

# Cấu hình trục
ax3.set_xlabel('Maze Density', fontweight='bold')
ax3.set_ylabel('Coverage Rate', fontweight='bold')
ax3.set_title('(c) Coverage Rate (CR)', fontweight='bold', pad=12)
ax3.set_xticks(x)
ax3.set_xticklabels(maze_densities)
ax3.set_ylim([0, 95])
ax3.yaxis.set_major_locator(plt.MultipleLocator(20))

# Grid
ax3.grid(True, axis='y', linestyle='--', alpha=0.4, linewidth=0.6, zorder=0)
ax3.set_axisbelow(True)

# ====================== LEGEND CHUNG ======================
# Lấy handles và labels từ subplot đầu tiên
handles, labels = ax1.get_legend_handles_labels()

# Tạo legend chung ở dưới cùng
fig.legend(handles, labels,
           loc='lower center',
           ncol=3,
           bbox_to_anchor=(0.5, -0.05),
           fontsize=11,
           frameon=True,
           framealpha=0.9,
           edgecolor='black',
           fancybox=False)


# ====================== LƯU ĐỒ THỊ ======================
plt.savefig('Image/performance_comparison_grouped_bar.png',
            dpi=600,  # Độ phân giải cao cho ấn phẩm
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none',
            transparent=False)


# ====================== HIỂN THỊ ======================
plt.show()

# ====================== PHÂN TÍCH THỐNG KÊ ======================
