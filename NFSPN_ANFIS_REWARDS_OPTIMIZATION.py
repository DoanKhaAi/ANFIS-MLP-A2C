# nsfpn_anfis_maze_full.py
# Full implementation: Maze environment + Neuro-Symbolic Fuzzy Policy Network (NSFPN)
# with ANFIS module integrated. Updated so immediate decomposed rewards and soft-rule
# bonuses bias action selection directly (added scaled bonus -> logits).
# Includes both: (1) natural-language explanations (Vietnamese) and (2) technical ANFIS-style explanations per step.
# Requirements: torch, pandas, openpyxl (optional), matplotlib, numpy
# Usage: python nsfpn_anfis_maze_full.py <maze_file> [episodes]

import os
import sys
import time
import random
import math
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arrow

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# -------------------------------
# --------- Environment ---------
# -------------------------------

def is_path_available(start, end, blocked, grid_size):
    visited = set()
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current == end:
            return True
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = current[0]+dx, current[1]+dy
            if 0 <= nx < grid_size and 0 <= ny < grid_size:
                if (nx, ny) not in blocked and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
    return False


def generate_maze(grid_size, filename, density=0.25):
    while True:
        maze = []
        for i in range(grid_size):
            row = []
            for j in range(grid_size):
                if (i, j) == (0, 0) or (i, j) == (grid_size - 1, grid_size - 1):
                    row.append('.')
                else:
                    row.append('#' if random.random() < density else '.')
            maze.append(row)

        # Mở đường chéo và ngang giữa
        for i in range(grid_size):
            maze[i][i] = '.'
        mid = grid_size // 2
        for j in range(grid_size):
            maze[mid][j] = '.'

        blocked = [(i, j) for i in range(grid_size) for j in range(grid_size) if maze[i][j] == '#']
        if is_path_available((0, 0), (grid_size - 1, grid_size - 1), blocked, grid_size):
            break

    with open(filename, 'w') as f:
        for row in maze:
            f.write(' '.join(row) + ' ')
    print(f"Maze {grid_size}x{grid_size} saved to {filename}")


class RewardPathFinder:
    """
    Môi trường mê cung: cập nhật để khi agent cố gắng đi vào ô blocked:
      - agent **không được phép di chuyển** vào ô blocked (tức ở lại ô cũ),
      - agent **vẫn nhận penalty** (decomposed 'blocked') khi cố gắng đi vào ô blocked.

    Thay đổi chính:
      - get_candidate(state, action): candidate next state (không check blocked)
      - get_actions(state): only actions that lead to non-blocked in-bounds cells
      - apply_action(state, action): returns (next_state, collided)
      - compute_decomposed_rewards(..., collided): uses collided flag to assign blocked penalty
    """
    def __init__(self, grid_size, maze_file):
        self.grid_size = grid_size
        self.start = (0, 0)
        self.end = (grid_size - 1, grid_size - 1)
        self.blocked_points = self.load_maze(maze_file)
        self.reward_components = ['turn', 'goal', 'blocked', 'safe']
        self.consecutive_safe_actions = 0

    def load_maze(self, maze_file):
        blocked_points = []
        with open(maze_file, 'r') as file:
            for i, line in enumerate(file):
                for j, char in enumerate(line.strip().split()):
                    if char == '#':
                        blocked_points.append((i, j))
        return blocked_points

    def reset(self):
        self.consecutive_safe_actions = 0
        return self.start

    def is_terminal(self, state):
        return state == self.end

    def get_candidate(self, state, action):
        """Trả về candidate next state mà không kiểm tra blocked/out-of-bounds."""
        if action == 0:  # up
            return (state[0] - 1, state[1])
        elif action == 1:  # down
            return (state[0] + 1, state[1])
        elif action == 2:  # left
            return (state[0], state[1] - 1)
        elif action == 3:  # right
            return (state[0], state[1] + 1)
        else:
            return state

    def get_actions(self, state):
        """Liệt kê các action khả thi (không vượt biên và không vào ô blocked)."""
        actions = []
        for action in range(4):
            cand = self.get_candidate(state, action)
            if 0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size:
                if cand not in self.blocked_points:
                    actions.append(action)
        return actions

    def apply_action(self, state, action):
        """Thực thi hành động: nếu candidate là blocked thì remain in place và trả về collided=True."""
        cand = self.get_candidate(state, action)
        # nếu ra ngoài bounds thì giữ nguyên (không di chuyển)
        if not (0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size):
            return state, False
        if cand in self.blocked_points:
            # Agent bị cản lại, không vào ô blocked nhưng vẫn bị coi là 'collision attempt'
            return state, True
        # normal move into free cell
        return cand, False

    def compute_decomposed_rewards(self, state, action, next_state, last_action, collided=False):
        """Compute decomposed rewards; nếu collided==True thì áp phạt blocked.
        Giữ logic cũ cho các phần còn lại."""
        rewards = {c: 0 for c in self.reward_components}
        rewards['step_penalty'] = -0.5
        if last_action is not None and (
            (action == 0 and last_action == 1) or (action == 1 and last_action == 0) or
            (action == 2 and last_action == 3) or (action == 3 and last_action == 2)):
            rewards['turn'] = -1
        if self.is_terminal(next_state):
            rewards['goal'] = 30
        # thay vì kiểm tra next_state in blocked_points, ta dựa vào flag collided
        if collided:
            rewards['blocked'] = -2
            self.consecutive_safe_actions = 0
        else:
            # kiểm tra nguy cơ blocked cho tương lai (như trước)
            for a in range(4):
                future_state = self.get_candidate(next_state, a)
                if (0 <= future_state[0] < self.grid_size and 0 <= future_state[1] < self.grid_size and
                    future_state in self.blocked_points):
                    rewards['blocked'] = -0.5
                    break
            """self.consecutive_safe_actions += 1
            if self.consecutive_safe_actions == 2:
                rewards['safe'] = 2
                self.consecutive_safe_actions = 0"""
        return rewards

# -------------------------------
# ---------- ANFIS --------------
# -------------------------------

class ANFIS(nn.Module):
    def __init__(self, n_features, n_rules=12, n_outputs=8, use_diag_sigma=True):
        super().__init__()
        self.n_features = n_features
        self.n_rules = n_rules
        self.n_outputs = n_outputs

        centers = torch.rand(n_rules, n_features)
        self.rule_centers = nn.Parameter(centers)

        if use_diag_sigma:
            self.log_sigmas = nn.Parameter(torch.full((n_rules, n_features), math.log(0.3)))
        else:
            self.log_sigma = nn.Parameter(torch.tensor(math.log(0.3)))

        self.A = nn.Parameter(torch.randn(n_rules, n_outputs, n_features) * 0.05)
        self.B = nn.Parameter(torch.zeros(n_rules, n_outputs))

    def forward(self, x):
        b = x.unsqueeze(1)
        centers = self.rule_centers.unsqueeze(0)
        if hasattr(self, 'log_sigmas'):
            sig = torch.exp(self.log_sigmas).unsqueeze(0)
        else:
            sig = torch.exp(self.log_sigma).unsqueeze(0)

        degrees = torch.exp(-0.5 * ((b - centers) / (sig + 1e-8))**2)
        w = torch.prod(degrees, dim=2)
        w_sum = w.sum(dim=1, keepdim=True) + 1e-8
        w_bar = w / w_sum

        x_exp = b.expand(-1, self.n_rules, -1).unsqueeze(2)
        A = self.A.unsqueeze(0)
        y_k = (A * x_exp).sum(-1) + self.B.unsqueeze(0)

        w_bar_exp = w_bar.unsqueeze(-1)
        y = (w_bar_exp * y_k).sum(1)

        diag = {'w': w, 'w_bar': w_bar, 'degrees': degrees}
        return y, diag

# -------------------------------
# ------- Policy Network -------
# -------------------------------

class NSFPNPolicyWithANFIS(nn.Module):
    def __init__(self, n_state_features, anfis_rules=12, anfis_outputs=8, hidden_sizes=(128,64), n_actions=4):
        super().__init__()
        self.anfis = ANFIS(n_state_features, n_rules=anfis_rules, n_outputs=anfis_outputs)
        self.mlp = nn.Sequential(
            nn.Linear(anfis_outputs, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU()
        )
        self.policy_head = nn.Linear(hidden_sizes[1], n_actions)
        self.value_head = nn.Linear(hidden_sizes[1], 1)

    def forward(self, x_state):
        y, diag = self.anfis(x_state)
        h = self.mlp(y)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value, diag

# -------------------------------
# --------- Agent --------------
# -------------------------------

device = torch.device('cpu')

# -------------------------------
# Natural-language explanation helper
# -------------------------------

def text_explanation_from_step(state, action, probs, mask, per_feature_max, decomposed, soft_bonus, collided, value=None, entropy=None, action_names=None):
    """
    Tạo câu giải thích tự nhiên (Vietnamese) dựa trên tín hiệu policy & ANFIS & decomposed reward.
    Trả về chuỗi ngắn (one-line). Bạn có thể mở rộng để có phiên bản chi tiết.
    """
    if action_names is None:
        action_names = ['UP','DOWN','LEFT','RIGHT']
    try:
        p = float(probs[action])
    except Exception:
        p = 0.0
    # confidence phrase
    if p >= 0.8:
        conf = f"rất chắc (p={p:.2f})"
    elif p >= 0.5:
        conf = f"khá chắc (p={p:.2f})"
    else:
        conf = f"không chắc (p={p:.2f})"
    # front description
    front = float(per_feature_max[0]) if len(per_feature_max) > 0 else 0.0
    if front > 0.8:
        front_desc = "phía trước rất gần chướng ngại"
    elif front > 0.5:
        front_desc = "phía trước hơi gần"
    else:
        front_desc = "phía trước khá trống"
    # mask reasons
    mask_reasons = []
    if len(mask) > 0 and mask[0]:
        mask_reasons.append("đi thẳng bị cấm vì an toàn (phía trước gần)")
    # decomposed summary
    comp_msgs = []
    if decomposed.get('goal',0) != 0:
        comp_msgs.append(f"đến đích (reward {decomposed['goal']:+})")
    if decomposed.get('turn',0) != 0:
        comp_msgs.append(f"quay đầu ({decomposed['turn']:+})")
    if decomposed.get('blocked',0) != 0:
        comp_msgs.append(f"va chạm ({decomposed['blocked']:+})")
    if decomposed.get('safe',0) != 0:
        comp_msgs.append(f"an toàn ({decomposed['safe']:+})")
    comp_part = "; ".join(comp_msgs) if comp_msgs else ""
    soft_part = f"Luật mềm:+{soft_bonus:.2f}" if soft_bonus and soft_bonus != 0 else ""
    # collided
    if collided:
        return f"Agent cố đi vào ô chặn; hành động bị ngăn, không di chuyển và nhận phạt {decomposed.get('blocked', -1)}."
    # assemble
    main = f"Chọn **{action_names[action]}** ({conf}). Vì {front_desc}."
    if mask_reasons:
        main += " " + " ".join(mask_reasons) + "."
    if comp_part:
        main += " Ghi chú phần thưởng: " + comp_part + "."
    if soft_part:
        main += " " + soft_part + "."
    return main

# -------------------------------
# ANFIS-style (technical) explanation helper
# -------------------------------

def anfis_explanation_from_step(anfis_wbar, anfis_degrees, per_feature_max, action, action_names=None, top_k=3):
    """
    Tạo lời giải thích theo kiểu ANFIS/technical dựa trên:
      - anfis_wbar: normalized rule strengths (list)
      - anfis_degrees: per-rule per-feature degrees (list of lists)
      - per_feature_max: max degree per feature
    Trả về chuỗi ngắn mô tả rule nào đóng góp, các feature được kích hoạt và lý do kỹ thuật.
    """
    if action_names is None:
        action_names = ['UP','DOWN','LEFT','RIGHT']
    try:
        wbar = np.array(anfis_wbar)
    except Exception:
        return "No ANFIS diag available."
    # top-k rules by wbar
    idxs = np.argsort(-wbar)[:top_k]
    top_info = []
    for i in idxs:
        top_info.append(f"rule#{int(i)}: w_bar={wbar[int(i)]:.3f}")
    # per-feature summary
    feat_names = ['front','left','right','back','dx','dy']
    feat_info = []
    for i, v in enumerate(per_feature_max):
        feat_info.append(f"{feat_names[i]}={v:.2f}")
    # which features are strongly active
    active_feats = [feat_names[i] for i,v in enumerate(per_feature_max) if v>0.6]
    active_part = ", ".join(active_feats) if active_feats else "none"
    # explain mask/action relation
    action_part = f"chọn {action_names[action]}"
    rule_part = "; ".join(top_info)
    return f"ANFIS: top rules -> {rule_part}. Active features -> {', '.join(feat_info)}. Strong features: {active_part}. Policy {action_part}."

# -------------------------------
# Agent with ANFIS + policy + explanation logging
# -------------------------------

class NeuroSymbolicANFISAgent:
    def __init__(self, env: RewardPathFinder,
                 lr=1e-3, gamma=0.99,
                 anfis_rules=12, anfis_outputs=8,
                 very_near_threshold=0.7,
                 entropy_coef=0.01, value_coef=0.5):
        self.env = env
        self.n_state_features = 6
        self.n_actions = 4
        self.model = NSFPNPolicyWithANFIS(self.n_state_features, anfis_rules, anfis_outputs, n_actions=self.n_actions).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.very_near_threshold = very_near_threshold
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        # --- Các hyperparam cho bias logits từ reward ---
        self.reward_bias_coef = 1.0   # trọng số ảnh hưởng của decomposed immediate reward (normalized)
        self.soft_bonus_coef = 1.0    # trọng số ảnh hưởng của soft rule bonus
        self.logit_scale = 2.0        # scale khi chuyển reward -> logits (tăng/giảm ảnh hưởng)

        self.final_episode_logs = []  # CHỈNH: Chỉ lưu log episode cuối

    def state_from_cell(self, cell):
        gx, gy = self.env.end
        x, y = cell
        grid = self.env.grid_size
        def dist_in_dir(cell, dx, dy):
            steps = 0
            cx, cy = cell
            while True:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < grid and 0 <= ny < grid):
                    break
                if (nx, ny) in self.env.blocked_points:
                    break
                steps += 1
                cx, cy = nx, ny
            return steps / (grid - 1)
        front = dist_in_dir(cell, -1, 0)
        back = dist_in_dir(cell, 1, 0)
        left = dist_in_dir(cell, 0, -1)
        right = dist_in_dir(cell, 0, 1)
        dx = (gx - x) / max(1, grid - 1)
        dy = (gy - y) / max(1, grid - 1)
        return np.array([front, left, right, back, dx, dy], dtype=np.float32)

    def compute_hard_mask_from_anfis_diag(self, diag):
        degrees = diag['degrees'][0].detach().cpu().numpy()
        per_feature_max = degrees.max(axis=0)
        mask = np.zeros(self.n_actions, dtype=bool)
        if per_feature_max[0] > self.very_near_threshold:
            mask[0] = True
        return mask, per_feature_max

    def compute_soft_rule_bonus(self, per_feature_max, action):
        bonus = 0.0
        left_deg = per_feature_max[1]
        right_deg = per_feature_max[2]
        if left_deg > 0.6 and action == 3:
            bonus += 0.5 * left_deg
        if right_deg > 0.6 and action == 2:
            bonus += 0.5 * right_deg
        return bonus

    def select_action(self, state_np, state_cell, last_action=None):
        """
        Chọn action: kết hợp logits từ policy và immediate decomposed reward + soft rule bonus.
        - state_np: feature vector (np.array)
        - state_cell: current cell coords (tuple (x,y)) để mô phỏng action
        - last_action: optional, để decomposed 'turn' đúng
        """
        st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        self.model.train()
        logits, value, diag = self.model(st)
        logits = logits.squeeze(0)
        value = value.item()

        # ANFIS-based mask & per_feature info (giữ nguyên)
        mask, per_feature_max = self.compute_hard_mask_from_anfis_diag(diag)
        per_feature_max = np.array(per_feature_max, dtype=np.float32)

        logits_np = logits.detach().cpu().numpy().astype(np.float32)

        # --- Mô phỏng mỗi action để tính immediate decomposed reward + soft bonus ---
        immediate_rewards = []
        soft_bonuses = []
        for a in range(self.n_actions):
            cand = self.env.get_candidate(state_cell, a)
            # out-of-bounds => stay in place (no collision)
            if not (0 <= cand[0] < self.env.grid_size and 0 <= cand[1] < self.env.grid_size):
                next_s = state_cell
                collided = False
            elif cand in self.env.blocked_points:
                # attempting to enter blocked: remain in same cell but collided=True
                next_s = state_cell
                collided = True
            else:
                next_s = cand
                collided = False

            decomposed = self.env.compute_decomposed_rewards(state_cell, a, next_s, last_action, collided=collided)
            base = sum(decomposed.values())
            soft = self.compute_soft_rule_bonus(per_feature_max, a)

            immediate_rewards.append(base)
            soft_bonuses.append(soft)

        immediate_rewards = np.array(immediate_rewards, dtype=np.float32)
        soft_bonuses = np.array(soft_bonuses, dtype=np.float32)

        # --- Chuẩn hoá immediate rewards để tránh scale issues ---
        if immediate_rewards.std() > 1e-8:
            norm_rewards = (immediate_rewards - immediate_rewards.mean()) / (immediate_rewards.std())
        else:
            norm_rewards = immediate_rewards - immediate_rewards.mean()

        # Tổng bonus mỗi action: weighted normalized immediate reward + weighted soft bonus
        final_bonus = self.reward_bias_coef * norm_rewards + self.soft_bonus_coef * soft_bonuses

        # Chuyển bonus -> logits bằng cách scale (logit_scale)
        logits_np = logits_np + final_bonus * self.logit_scale

        # Áp mask (những action bị mask trở về -inf)
        for a in range(self.n_actions):
            if mask[a]:
                logits_np[a] = -1e9

        # Lấy phân phối và sample như trước
        logits = torch.tensor(logits_np, dtype=torch.float32, device=device)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()
        logp = dist.log_prob(torch.tensor(action, device=device)).item()

        # Lấy ANFIS diag để log/giải thích (như trước)
        with torch.no_grad():
            y, diag2 = self.model.anfis(st)
            anfis_y = y.squeeze(0).detach().cpu().numpy().round(4).tolist()
            anfis_wbar = diag2['w_bar'].squeeze(0).detach().cpu().numpy().round(4).tolist()
            anfis_degrees = diag2['degrees'].squeeze(0).detach().cpu().numpy().round(4).tolist()

        return action, logp, value, probs.detach().cpu().numpy(), mask, per_feature_max.tolist(), anfis_y, anfis_wbar, anfis_degrees

    def train(self, episodes=800, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=None):
        os.makedirs(log_dir, exist_ok=True)
        self.final_episode_logs = []  # CHỈNH: Reset log

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            last_action = None
            ep_steps = 0
            ep_total_reward = 0.0

            states_buf = []
            actions_buf = []
            rewards_buf = []

            # CHỈNH: Chỉ tạo log cho episode cuối
            if ep == episodes:
                episode_logs = []

            while not self.env.is_terminal(state) and ep_steps < max_steps_per_episode:
                state_np = self.state_from_cell(state)
                # CHỈNH: select_action mới nhận cả state cell và last_action
                action, logp, value, probs, mask, per_feature_max, anfis_y, anfis_wbar, anfis_degrees = self.select_action(state_np, state, last_action)
                # Use apply_action to prevent entering blocked; apply_action returns (next_state, collided)
                next_state, collided = self.env.apply_action(state, action)

                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided=collided)
                base_reward = sum(decomposed.values())
                soft_bonus = self.compute_soft_rule_bonus(np.array(per_feature_max), action)
                total_reward = base_reward + soft_bonus

                states_buf.append(state_np)
                actions_buf.append(action)
                rewards_buf.append(total_reward)

                # CHỈNH: Chỉ tạo log cho episode cuối
                if ep == episodes:
                    explanation_anfis = anfis_explanation_from_step(anfis_wbar, anfis_degrees, per_feature_max, action)

                    step_log = {
                        'episode': ep,
                        'step': ep_steps,
                        'state': str(state),
                        'action': int(action),
                        'probs': probs.tolist(),
                        'mask': mask.tolist(),
                        'per_feature_max': [round(float(x),4) for x in per_feature_max],
                        'anfis_y': anfis_y,
                        'anfis_wbar': anfis_wbar,
                        'anfis_degrees': anfis_degrees,
                        'decomposed_turn': decomposed['turn'],
                        'decomposed_goal': decomposed['goal'],
                        'decomposed_blocked': decomposed['blocked'],
                        'decomposed_safe': decomposed['safe'],
                        'collided': bool(collided),
                        'soft_bonus': round(float(soft_bonus),4),
                        'total_reward_step': round(float(total_reward),4),
                        'next_state': str(next_state),
                        'explanation_anfis': explanation_anfis
                    }
                    episode_logs.append(step_log)

                ep_total_reward += total_reward
                state = next_state
                last_action = action
                ep_steps += 1

            # end episode update (A2C-style)
            returns = []
            R = 0.0
            for r in reversed(rewards_buf):
                R = r + self.gamma * R
                returns.insert(0, R)
            if len(returns) == 0:
                # nothing to update
                if ep == episodes:
                    print("\nFINAL EPISODE had zero steps.")
                else:
                    print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps}")
                continue

            # convert returns to tensor
            returns = torch.tensor(returns, dtype=torch.float32, device=device)

            # --- RECOMPUTE logits & values for all stored states to keep autograd graph ---
            logits_list = []
            values_pred_list = []
            for s in states_buf:
                st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                logits, value_pred, _ = self.model(st)
                logits_list.append(logits)               # shape [1, n_actions]
                values_pred_list.append(value_pred)      # shape [1]

            logits_batch = torch.cat(logits_list, dim=0)        # [T, n_actions]
            values_pred = torch.cat(values_pred_list, dim=0).squeeze(-1)  # [T]

            # compute log_probs for selected actions
            actions_tensor = torch.tensor(actions_buf, dtype=torch.long, device=device)  # [T]
            log_probs_all = F.log_softmax(logits_batch, dim=-1)  # [T, n_actions]
            selected_logps = log_probs_all[torch.arange(len(actions_buf), device=device), actions_tensor]  # [T]

            # advantages and losses
            # detach values_pred when computing advantages so policy update does not backprop through value head twice
            advantages = returns - values_pred.detach()

            policy_loss = - (selected_logps * advantages).mean()
            value_loss = F.mse_loss(values_pred, returns) * self.value_coef

            # entropy from logits_batch
            probs_batch = F.softmax(logits_batch, dim=-1)
            entropy = -(probs_batch * F.log_softmax(logits_batch, dim=-1)).sum(dim=-1).mean()
            entropy_loss = - self.entropy_coef * entropy

            total_loss = policy_loss + value_loss + entropy_loss
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # CHỈNH: Chỉ in thông tin cho episode cuối
            if ep == episodes:
                print(f"\nFINAL EPISODE {ep}/{episodes}:")
                print(f"  Total Reward: {ep_total_reward:.2f}")
                print(f"  Steps: {ep_steps}")
                print(f"  Policy Loss: {policy_loss.item():.4f}")
                print(f"  Value Loss: {value_loss.item():.4f}")
                print(f"  Reached Goal: {'YES' if self.env.is_terminal(state) else 'NO'}")
                
                self.final_episode_logs = episode_logs
            else:    
                print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps}")

       
        timestamp = int(time.time())
        final_log_file = os.path.join(log_dir, f"final_episode_log_grid{self.env.grid_size}_{timestamp}.csv")
        
        if self.final_episode_logs:
            df = pd.DataFrame(self.final_episode_logs)
            df.to_csv(final_log_file, index=False)
            print(f"\n[LOG] Final episode log saved to {final_log_file}")
            
            # In thông tin tóm tắt
            print(f"\nFINAL EPISODE SUMMARY:")
            print(f"  Total steps: {len(self.final_episode_logs)}")
            final_state = eval(self.final_episode_logs[-1]['next_state'])
            print(f"  Reached goal: {'YES' if final_state == self.env.end else 'NO'}")
            
            # In path ngắn gọn
            print(f"\nPATH (first 10 steps):")
            for i, log in enumerate(self.final_episode_logs[:10]):
                action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
                print(f"  Step {i}: {log['state']} -> {action_names[log['action']]}")
            
            if len(self.final_episode_logs) > 10:
                print(f"  ... and {len(self.final_episode_logs)-10} more steps")
        else:
            print("\n[WARNING] No logs recorded for final episode")

        if save_model_path:
            torch.save(self.model.state_dict(), save_model_path)
            print(f"[MODEL] Saved model to {save_model_path}")

    def visualize_policy_arrows(self):
        grid = self.env.grid_size
        arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}
        policy_grid = np.empty((grid, grid), dtype=object)
        for i in range(grid):
            for j in range(grid):
                if (i, j) in self.env.blocked_points:
                    policy_grid[i, j] = '█'
                elif (i, j) == self.env.end:
                    policy_grid[i, j] = 'G'
                elif (i, j) == self.env.start:
                    policy_grid[i, j] = 'S'
                else:
                    st = self.state_from_cell((i, j))
                    with torch.no_grad():
                        logits, _v, _ = self.model(torch.tensor(st, dtype=torch.float32).unsqueeze(0))
                        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                        best = int(np.argmax(probs))
                    policy_grid[i, j] = arrow_map[best]
        print('Policy grid (greedy):')
        for row in policy_grid:
            print(' '.join(row))

def visualize_path(env, agent, max_steps=1000):
        """
        Visualize the actual path taken by the agent after training.
        Hiển thị đường đi thực tế của agent sau khi train.
        """
        print("\n" + "="*50)
        print("VISUALIZING AGENT'S PATH")
        print("="*50)
        
        # Run one episode with the trained agent
        state = env.reset()
        last_action = None
        path = [state]  # Store the path
        steps = 0
        
        while not env.is_terminal(state) and steps < max_steps:
            state_np = agent.state_from_cell(state)
            with torch.no_grad():
                st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _v, _ = agent.model(st)
                probs = F.softmax(logits, dim=-1)
                action = torch.argmax(probs).item()  # Greedy action
            
            next_state, collided = env.apply_action(state, action)
            path.append(next_state)
            
            if env.is_terminal(next_state):
                print(f"✓ Reached goal at step {steps+1}")
                break
                
            state = next_state
            last_action = action
            steps += 1
        
        if not env.is_terminal(state):
            print(f"✗ Did not reach goal within {max_steps} steps")
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 10))
        grid_size = env.grid_size
        
        # Draw grid
        for i in range(grid_size):
            for j in range(grid_size):
                if (i, j) in env.blocked_points:
                    # Blocked cell - red
                    ax.add_patch(Rectangle((j, i), 1, 1, color='red', alpha=0.7))
                else:
                    # Free cell - white
                    ax.add_patch(Rectangle((j, i), 1, 1, color='white', edgecolor='black'))
                
                # Add coordinates
                ax.text(j + 0.5, i + 0.5, f'({i},{j})', 
                    ha='center', va='center', fontsize=8, color='gray')
        
        # Highlight start (green) and end (blue)
        start = env.start
        end = env.end
        ax.add_patch(Rectangle((start[1], start[0]), 1, 1, color='lime', alpha=0.7))
        ax.text(start[1] + 0.5, start[0] + 0.5, 'START', 
                ha='center', va='center', fontweight='bold', fontsize=12)
        
        ax.add_patch(Rectangle((end[1], end[0]), 1, 1, color='cyan', alpha=0.7))
        ax.text(end[1] + 0.5, end[0] + 0.5, 'GOAL', 
                ha='center', va='center', fontweight='bold', fontsize=12)
        
        # Draw the path
        for idx in range(len(path) - 1):
            current = path[idx]
            next_cell = path[idx + 1]
            
            # Calculate center points
            current_center = (current[1] + 0.5, current[0] + 0.5)
            next_center = (next_cell[1] + 0.5, next_cell[0] + 0.5)
            
            # Draw line
            ax.plot([current_center[0], next_center[0]], 
                    [current_center[1], next_center[1]], 
                    color='blue', linewidth=3, alpha=0.6, zorder=2)
            
            # Draw arrow in the middle
            mid_x = (current_center[0] + next_center[0]) / 2
            mid_y = (current_center[1] + next_center[1]) / 2
            
            # Calculate arrow direction
            dx = next_center[0] - current_center[0]
            dy = next_center[1] - current_center[1]
            
            ax.arrow(mid_x - dx*0.1, mid_y - dy*0.1, 
                    dx*0.2, dy*0.2,
                    head_width=0.15, head_length=0.15, 
                    fc='darkblue', ec='darkblue', alpha=0.8, zorder=3)
        
        # Mark path points
        for idx, cell in enumerate(path):
            ax.plot(cell[1] + 0.5, cell[0] + 0.5, 'o', 
                    markersize=10, color='blue', alpha=0.8, zorder=3)
            ax.text(cell[1] + 0.5, cell[0] + 0.5, str(idx), 
                    ha='center', va='center', color='white', 
                    fontweight='bold', fontsize=9, zorder=4)
        
        # Set plot properties
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # To match matrix coordinates (0,0 at top-left)
        ax.set_title(f'Agent Path Visualization\nTotal steps: {len(path)-1}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        
        # Add legend
        legend_elements = [
            Rectangle((0, 0), 1, 1, color='lime', alpha=0.7, label='Start'),
            Rectangle((0, 0), 1, 1, color='cyan', alpha=0.7, label='Goal'),
            Rectangle((0, 0), 1, 1, color='red', alpha=0.7, label='Blocked'),
            Rectangle((0, 0), 1, 1, color='white', edgecolor='black', label='Free'),
            plt.Line2D([0], [0], color='blue', linewidth=3, alpha=0.6, label='Path')
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
        
        plt.tight_layout()
        
        # Save and show
        timestamp = int(time.time())
        save_path = f'path_visualization_grid{grid_size}_{timestamp}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Path visualization saved to: {save_path}")
        plt.show()
        
        # Also print path in text format
        print("\nPath taken by agent:")
        print("-" * 30)
        for idx, cell in enumerate(path):
            status = " (START)" if idx == 0 else ""
            status = " (GOAL)" if cell == env.end else status
            print(f"Step {idx:3d}: {cell}{status}")
        
        return path

# -------------------------------
# --------- Main --------------- 
# -------------------------------
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python nsfpn_anfis_maze_full.py <maze_file> [episodes]")
        sys.exit(1)

    maze_file = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    grid_size = 10

    if not os.path.exists(maze_file):
        print(f"Maze file {maze_file} not found. Generating one automatically.")
        generate_maze(grid_size, maze_file)

    env = RewardPathFinder(grid_size, maze_file)
    if not is_path_available(env.start, env.end, env.blocked_points, grid_size):
        print("Maze unsolvable.")
        sys.exit(1)

    agent = NeuroSymbolicANFISAgent(env,
                                    lr=1e-3,
                                    gamma=0.99,
                                    anfis_rules=12,
                                    anfis_outputs=8,
                                    very_near_threshold=0.7,
                                    entropy_coef=0.01)

    start_time = time.time()
    agent.train(episodes=episodes, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=f'nsfpn_anfis_model_grid{grid_size}.pt')
    #agent.visualize_policy_arrows()
    #path = visualize_path(env, agent)
    end_time = time.time()
    print(f"Done. Training time: {end_time - start_time:.2f}s. Check excel-results/ for logs.")
