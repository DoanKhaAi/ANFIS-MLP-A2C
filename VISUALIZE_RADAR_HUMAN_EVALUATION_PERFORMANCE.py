import matplotlib.pyplot as plt
import numpy as np

# Data
categories = ['A.1', 'A.2', 'A.3', 'B.1', 'B.2', 'B.3', 'C.1', 'C.2']
values_A = [4.6, 4.4, 4.8, np.nan, np.nan, np.nan, np.nan, np.nan]  # Only A.1-A.3
values_B = [np.nan, np.nan, np.nan, 4.7, 4.5, 4.2, np.nan, np.nan]  # Only B.1-B.3
values_C = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 4.5, 4.9]  # Only C.1-C.2

N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # Close the circle

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# Draw each group
def plot_group(values, color, label, linestyle='-'):
    # Handle NaN values
    plot_values = values + values[:1]  # Close the circle
    # Replace NaN with 0 for plotting
    plot_values = [0 if np.isnan(v) else v for v in plot_values]
    
    ax.plot(angles, plot_values, color=color, linewidth=2, linestyle=linestyle, label=label)
    ax.fill(angles, plot_values, color=color, alpha=0.1)
    
    # Add data labels for each point
    for i, (angle, value) in enumerate(zip(angles[:-1], values)):
        if not np.isnan(value):
            # Display value next to each data point
            ax.text(angle, value+0.3, f'{value:.1f}', 
                    ha='center', va='center', fontsize=11, color=color)

plot_group(values_A, 'blue', 'Group A: Clear & Understandable')
plot_group(values_B, 'green', 'Group B: Useful & Reliable')
plot_group(values_C, '#FF0066', 'Group C: Consistent')

# Configure the chart
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.set_ylim(0, 5.5)
ax.set_yticks([1, 2, 3, 4, 5])

ax.set_yticklabels(['1', '2', '3', '4', '5'], fontsize=10, fontweight='bold', va='top')
ax.grid(True)

# Move legend further to the right

plt.legend(loc='upper right', bbox_to_anchor=(1.6, 1.0), fontsize=11)
plt.tight_layout()
plt.savefig('Image/radar_human_evaluation_performance.png', dpi=350, bbox_inches='tight')
plt.show()