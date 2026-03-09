import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Chuẩn hóa dữ liệu (0-1) cho radar chart
def normalize(data):
    max_val = np.max(data)
    min_val = np.min(data)
    # Đảo ngược ASG (giá trị thấp = tốt hơn)
    if max_val == min_val:
        return np.zeros_like(data)
    return (max_val - data) / (max_val - min_val)

# Dữ liệu cho mỗi phương pháp tại 40% density
metrics = ['SR', 'ASG', 'CR']
n_metrics = len(metrics)

# Góc cho mỗi trục
angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
angles += angles[:1]  # Đóng hình

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

# Vẽ từng phương pháp
methods_data = [
    ('NSF-ANFIS', [100, 18.9, 18.43], '#1f77b4'),
    ('Rule-Based', [0, 200, 0], '#ff7f0e'),
    ('ANFIS Direct', [7, 168.29, 57.28], '#2ca02c')
]

for method_name, values, color in methods_data:
    # Chuẩn hóa và đảo ngược ASG
    normalized = np.array(values)
    normalized[1] = 200 - normalized[1]  # Đảo ngược ASG
    normalized = normalized / np.max(normalized) * 100
    
    values_plot = normalized.tolist()
    values_plot += values_plot[:1]  # Đóng hình
    
    ax.plot(angles, values_plot, linewidth=2, label=method_name, color=color)
    ax.fill(angles, values_plot, alpha=0.25, color=color)

# Cấu hình radar
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylim(0, 100)
ax.set_yticks([25, 50, 75, 100])
ax.set_yticklabels(['25%', '50%', '75%', '100%'], fontsize=9)
ax.grid(True, alpha=0.3)

# Tiêu đề
ax.set_title('Performance Profile at 40% Maze Density\n(Normalized: Higher = Better)', 
             fontsize=12, fontweight='bold', pad=20)

# Legend
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)

plt.tight_layout()
plt.savefig('performance_radar.png', dpi=300, bbox_inches='tight')
plt.show()