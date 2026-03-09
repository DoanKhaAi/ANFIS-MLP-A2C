import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.lines import Line2D

# Đường dẫn đến file
file_path = 'evaluation-results/Human_evaluation_detail.xlsx'

# Kiểm tra file có tồn tại không
if not os.path.exists(file_path):
    print(f"Không tìm thấy file tại đường dẫn: {file_path}")
    print("Vui lòng kiểm tra lại đường dẫn hoặc tên file.")
else:
    # Đọc dữ liệu từ file Excel
    df = pd.read_excel(file_path, sheet_name='Detail 100')
    
    # Màu sắc
    colors_without = '#FF6B6B'  # Màu đỏ nhạt
    colors_with = '#4ECDC4'     # Màu xanh ngọc
    highlight_color = '#FFD700'  # Màu vàng gold
    missed_error_color = '#FF0000'  # Màu đỏ cho lỗi không phát hiện
    
    # Xác định vị trí các Participant
    participant_changes = []
    current_participant = df['Participant'].iloc[0]
    
    for i, participant in enumerate(df['Participant']):
        if participant != current_participant:
            participant_changes.append(i)
            current_participant = participant
    
    # ============================================
    # PHẦN 1: 3 BIỂU ĐỒ CHUNG 1 HÌNH
    # ============================================
    
    # Tạo figure với 3 subplot nằm ngang
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    
    # ============================================
    # BIỂU ĐỒ 1: "100 cột" - Correct (2 đường gần nhau)
    # ============================================
    ax1 = axes[0]
    
    # Lấy dữ liệu
    without_correct = df['Without-Correct'].values
    with_correct = df['With-Correct'].values
    x = np.arange(len(without_correct))
    
    # Vị trí 2 đường - đặt gần nhau hơn
    y_with = 0.67  # Đường trên cho With
    y_without = 0.22  # Đường dưới cho Without
    
    # Vẽ 2 đường ngang chính (màu đen)
    ax1.axhline(y=y_with, color='black', linestyle='-', linewidth=1, alpha=0.7)
    ax1.axhline(y=y_without, color='black', linestyle='-', linewidth=1, alpha=0.7)
    
    # Vẽ các cột dọc (vertical lines) cho tất cả các trial
    for i in range(len(x)):
        ax1.axvline(x=i, ymin=0, ymax=1, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Vẽ đường vàng gạch xuống vuông góc tại các điểm có giá trị 1
    without_indices = np.where(without_correct == 1)[0]
    for i in without_indices:
        ax1.vlines(x=i, ymin=0.05, ymax=0.40, color=highlight_color, linewidth=0.5, alpha=0.8, zorder=4)
    
    with_indices = np.where(with_correct == 1)[0]
    for i in with_indices:
        ax1.vlines(x=i, ymin=0.50, ymax=0.85, color=highlight_color, linewidth=0.5, alpha=0.8, zorder=4)
    
    # Thêm đường phân cách giữa các Participant
    for change_point in participant_changes:
        ax1.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    
    # Tạo legend cho đường vàng ở biểu đồ 1
    legend_elements1 = [Line2D([0], [0], color=highlight_color, lw=1, label='Accuracy prediction')]
    ax1.legend(handles=legend_elements1, loc='upper right', fontsize=9, framealpha=0.9)
    
    # Tùy chỉnh biểu đồ 1
    ax1.set_xlim(-2, len(x))
    ax1.set_ylim(0, 0.9)
    ax1.set_yticks([y_without, y_with])
    ax1.set_yticklabels(['Without Explanation', 'With Explanation'], rotation=90, va='center', fontsize=9)
    ax1.set_xlabel('Trial Number')
    ax1.set_title('Prediction Accuracy', fontweight='bold', fontsize=12)
    ax1.grid(False)
    ax1.set_facecolor('#f8f9fa')
    
    # ============================================
    # BIỂU ĐỒ 2: Line Chart cho Response Time
    # ============================================
    ax2 = axes[1]
    
    # Lấy dữ liệu
    without_time = df['Without-ResponseTime'].values
    with_time = df['With-ResponseTime'].values
    
    # Vẽ biểu đồ đường
    ax2.plot(x, without_time, marker='o', linestyle='-', linewidth=2, 
             markersize=4, color=colors_without, label='Without Explanation', alpha=0.8)
    ax2.plot(x, with_time, marker='s', linestyle='-', linewidth=2, 
             markersize=4, color=colors_with, label='With Explanation', alpha=0.8)
    
    # Tùy chỉnh biểu đồ 2
    ax2.set_xlabel('Trial Number')
    ax2.set_ylabel('Time (s)', fontsize=9)
    ax2.set_title('Avg Response Time (s)', fontweight='bold', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Thêm đường phân cách giữa các Participant
    for change_point in participant_changes:
        ax2.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # ============================================
    # BIỂU ĐỒ 3: "100 cột" - Error (2 đường gần nhau)
    # ============================================
    ax3 = axes[2]
    
    # Tạo dữ liệu
    without_error_state = df['Without-ErrorState'].values
    without_error_detected = df['Without-ErrorDetected'].values
    with_error_state = df['With-ErrorState'].values
    with_error_detected = df['With-ErrorDetected'].values
    
    # Vị trí 2 đường - đặt gần nhau hơn (giống biểu đồ 1)
    y_with_error = 0.67  # Đường trên cho With
    y_without_error = 0.22  # Đường dưới cho Without
    
    # Vẽ 2 đường ngang chính (màu đen)
    ax3.axhline(y=y_with_error, color='black', linestyle='-', linewidth=1, alpha=0.7)
    ax3.axhline(y=y_without_error, color='black', linestyle='-', linewidth=1, alpha=0.7)
    
    # Vẽ các cột dọc (vertical lines) cho tất cả các trial
    for i in range(len(x)):
        ax3.axvline(x=i, ymin=0, ymax=1, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Highlight các điểm mà cả 2 cột đều là 1 (phát hiện được lỗi) - vẽ đường vàng
    without_both_one = (without_error_state == 1) & (without_error_detected == 1)
    for i in np.where(without_both_one)[0]:
        ax3.vlines(x=i, ymin=0.05, ymax=0.4, color=highlight_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    with_both_one = (with_error_state == 1) & (with_error_detected == 1)
    for i in np.where(with_both_one)[0]:
        ax3.vlines(x=i, ymin=0.5, ymax=0.85, color=highlight_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    # Highlight các điểm mà ErrorState = 1 nhưng ErrorDetected = 0 (không phát hiện được lỗi) - vẽ đường đỏ
    without_missed_error = (without_error_state == 1) & (without_error_detected == 0)
    for i in np.where(without_missed_error)[0]:
        ax3.vlines(x=i, ymin=0.05, ymax=0.4, color=missed_error_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    with_missed_error = (with_error_state == 1) & (with_error_detected == 0)
    for i in np.where(with_missed_error)[0]:
        ax3.vlines(x=i, ymin=0.5, ymax=0.85, color=missed_error_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    # Thêm đường phân cách giữa các Participant
    for change_point in participant_changes:
        ax3.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    
    # Tạo legend cho đường vàng và đỏ ở biểu đồ 3
    legend_elements3 = [
        Line2D([0], [0], color=highlight_color, lw=1, label='Error detected'),
        Line2D([0], [0], color=missed_error_color, lw=1, label='Error missed')
    ]
    ax3.legend(handles=legend_elements3, loc='upper right', fontsize=9, framealpha=0.9)
    
    # Tùy chỉnh biểu đồ 3
    ax3.set_xlim(-2, len(x))
    ax3.set_ylim(0, 0.9)
    ax3.set_yticks([y_without_error, y_with_error])
    ax3.set_yticklabels(['Without Explanation', 'With Explanation'], rotation=90, va='center', fontsize=9)
    ax3.set_xlabel('Trial Number')
    ax3.set_title('Error Detection', fontweight='bold', fontsize=12)
    ax3.grid(False)
    ax3.set_facecolor('#f8f9fa')
    
    # Điều chỉnh layout cho 3 biểu đồ chung
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.1)
    
    # Lưu và hiển thị 3 biểu đồ chung
    combined_filename = 'Image/human_evaluation_combined.png'
    os.makedirs('Image', exist_ok=True)
    plt.savefig(combined_filename)
    print(f"Đã lưu 3 biểu đồ chung tại: {combined_filename}")
    plt.show()
    
    # ============================================
    # PHẦN 2: TỪNG BIỂU ĐỒ RIÊNG
    # ============================================
    
    # Biểu đồ 1 riêng - Prediction Accuracy
    fig1, ax1_single = plt.subplots(1, 1, figsize=(5, 6))
    
    ax1_single.axhline(y=y_with, color='black', linestyle='-', linewidth=1, alpha=0.7)
    ax1_single.axhline(y=y_without, color='black', linestyle='-', linewidth=1, alpha=0.7)
    
    for i in range(len(x)):
        ax1_single.axvline(x=i, ymin=0, ymax=1, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    for i in without_indices:
        ax1_single.vlines(x=i, ymin=0.05, ymax=0.40, color=highlight_color, linewidth=0.5, alpha=0.8, zorder=4)
    
    for i in with_indices:
        ax1_single.vlines(x=i, ymin=0.5, ymax=0.85, color=highlight_color, linewidth=0.5, alpha=0.8, zorder=4)
    
    for change_point in participant_changes:
        ax1_single.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    
    # Tạo legend cho đường vàng ở biểu đồ 1 riêng
    legend_elements1_single = [Line2D([0], [0], color=highlight_color, lw=1, label='Correct prediction')]
    ax1_single.legend(handles=legend_elements1_single, loc='upper right', fontsize=10, framealpha=0.9)
    
    ax1_single.set_xlim(-2, len(x))
    ax1_single.set_ylim(0, 0.9)
    ax1_single.set_yticks([y_without, y_with])
    ax1_single.set_yticklabels(['Without Explanation', 'With Explanation'], rotation=90, va='center', fontsize=10)
    ax1_single.set_xlabel('Trial Number', fontsize=11)
    #ax1_single.set_title('Prediction Accuracy', fontweight='bold', fontsize=14)
    ax1_single.grid(False)
    ax1_single.set_facecolor('#f8f9fa')
    
    plt.tight_layout()
    filename1 = 'Image/human_evaluation_accuracy_single.png'
    plt.savefig(filename1)
    print(f"Đã lưu biểu đồ Accuracy riêng tại: {filename1}")
    plt.show()
    
    # Biểu đồ 2 riêng - Response Time
    fig2, ax2_single = plt.subplots(1, 1, figsize=(12, 6))
    
    ax2_single.plot(x, without_time, marker='o', linestyle='-', linewidth=2, 
                    markersize=4, color=colors_without, label='Without Explanation', alpha=0.8)
    ax2_single.plot(x, with_time, marker='s', linestyle='-', linewidth=2, 
                    markersize=4, color=colors_with, label='With Explanation', alpha=0.8)
    
    ax2_single.set_xlabel('Trial Number', fontsize=11)
    ax2_single.set_ylabel('Time (seconds)', fontsize=11)
    #ax2_single.set_title('Response Time', fontweight='bold', fontsize=14)
    ax2_single.legend(loc='upper right', fontsize=10)
    ax2_single.grid(True, alpha=0.3, linestyle='--')
    
    for change_point in participant_changes:
        ax2_single.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    plt.tight_layout()
    filename2 = 'Image/human_evaluation_responsetime_single.png'
    plt.savefig(filename2)
    print(f"Đã lưu biểu đồ Response Time riêng tại: {filename2}")
    plt.show()
    
    # Biểu đồ 3 riêng - Error Detection
    fig3, ax3_single = plt.subplots(1, 1, figsize=(5, 6))
    
    ax3_single.axhline(y=y_with_error, color='black', linestyle='-', linewidth=1, alpha=0.7)
    ax3_single.axhline(y=y_without_error, color='black', linestyle='-', linewidth=1, alpha=0.7)
    
    for i in range(len(x)):
        ax3_single.axvline(x=i, ymin=0, ymax=1, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # Vẽ đường vàng cho các trường hợp phát hiện được lỗi
    for i in np.where(without_both_one)[0]:
        ax3_single.vlines(x=i, ymin=0.05, ymax=0.4, color=highlight_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    for i in np.where(with_both_one)[0]:
        ax3_single.vlines(x=i, ymin=0.5, ymax=0.85, color=highlight_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    # Vẽ đường đỏ cho các trường hợp không phát hiện được lỗi
    for i in np.where(without_missed_error)[0]:
        ax3_single.vlines(x=i, ymin=0.05, ymax=0.4, color=missed_error_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    for i in np.where(with_missed_error)[0]:
        ax3_single.vlines(x=i, ymin=0.5, ymax=0.85, color=missed_error_color, linewidth=0.5, alpha=0.9, zorder=5)
    
    for change_point in participant_changes:
        ax3_single.axvline(x=change_point - 0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1)
    
    # Tạo legend cho đường vàng và đỏ ở biểu đồ 3 riêng
    legend_elements3_single = [
        Line2D([0], [0], color=highlight_color, lw=1, label='Error detected'),
        Line2D([0], [0], color=missed_error_color, lw=1, label='Error missed')
    ]
    ax3_single.legend(handles=legend_elements3_single, loc='upper right', fontsize=10, framealpha=0.9)
    
    ax3_single.set_xlim(-2, len(x))
    ax3_single.set_ylim(0, 0.9)
    ax3_single.set_yticks([y_without_error, y_with_error])
    ax3_single.set_yticklabels(['Without Explanation', 'With Explanation'], rotation=90, va='center', fontsize=10)
    ax3_single.set_xlabel('Trial Number', fontsize=11)
    #ax3_single.set_title('Error Detection', fontweight='bold', fontsize=14)
    ax3_single.grid(False)
    ax3_single.set_facecolor('#f8f9fa')
    
    plt.tight_layout()
    filename3 = 'Image/human_evaluation_error_single.png'
    plt.savefig(filename3)
    print(f"Đã lưu biểu đồ Error Detection riêng tại: {filename3}")
    plt.show()
    
    print("\nHoàn thành! Đã tạo tổng cộng 4 file hình ảnh:")
    print(f"1. {combined_filename} - 3 biểu đồ chung")
    print(f"2. {filename1} - Biểu đồ Accuracy riêng")
    print(f"3. {filename2} - Biểu đồ Response Time riêng")
    print(f"4. {filename3} - Biểu đồ Error Detection riêng")