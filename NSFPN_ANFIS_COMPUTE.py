# nsfpn_anfis_maze_full.py
# Full implementation: Maze environment + Neuro-Symbolic Fuzzy Policy Network (NSFPN)
# with ANFIS module integrated, UPDATED so that stepping into blocked cell is *penalized* but the agent *cannot enter* the blocked cell.
# Includes both: (1) natural-language explanations (Vietnamese) and (2) technical ANFIS-style explanations per step.
# Detailed Vietnamese comments included.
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
        # CHỈNH: Thêm 'step_penalty' vào reward_components
        self.reward_components = ['step_penalty', 'turn', 'goal', 'blocked', 'near_blocked']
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
        
        # CHỈNH: step penalty = -0.5 cho mỗi bước
        rewards['step_penalty'] = -0.5
        
        # CHỈNH: quay đầu -> penalty -0.5
        if last_action is not None and (
            (action == 0 and last_action == 1) or (action == 1 and last_action == 0) or
            (action == 2 and last_action == 3) or (action == 3 and last_action == 2)):
            rewards['turn'] = -0.5
        
        # CHỈNH: reward to goal +100
        if self.is_terminal(next_state):
            rewards['goal'] = 100
        
        # CHỈNH: đâm block -5
        if collided:
            rewards['blocked'] = -5
        else:
            # CHỈNH: gần block -0.5
            # kiểm tra nguy cơ blocked cho tương lai (như trước)
            """for a in range(4):
                future_state = self.get_candidate(next_state, a)
                if (0 <= future_state[0] < self.grid_size and 0 <= future_state[1] < self.grid_size and
                    future_state in self.blocked_points):
                    rewards['near_blocked'] = -0.5
                    break"""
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

def text_explanation_from_step(state, action, probs, mask, per_feature_max, decomposed, collided, value=None, entropy=None, action_names=None):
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
    # CHỈNH: Thêm các phần thưởng mới
    if decomposed.get('step_penalty',0) != 0:
        comp_msgs.append(f"phạt bước ({decomposed['step_penalty']:+})")
    if decomposed.get('turn',0) != 0:
        comp_msgs.append(f"quay đầu ({decomposed['turn']:+})")
    if decomposed.get('goal',0) != 0:
        comp_msgs.append(f"đến đích ({decomposed['goal']:+})")
    if decomposed.get('blocked',0) != 0:
        comp_msgs.append(f"đâm block ({decomposed['blocked']:+})")
    if decomposed.get('near_blocked',0) != 0:
        comp_msgs.append(f"gần block ({decomposed['near_blocked']:+})")
    
    comp_part = "; ".join(comp_msgs) if comp_msgs else ""
    
    # collided
    if collided:
        return f"Agent cố đi vào ô chặn; hành động bị ngăn, không di chuyển và nhận phạt {decomposed.get('blocked', -5)}."
    # assemble
    main = f"Chọn **{action_names[action]}** ({conf}). Vì {front_desc}."
    if mask_reasons:
        main += " " + " ".join(mask_reasons) + "."
    if comp_part:
        main += " Ghi chú phần thưởng: " + comp_part + "."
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
                 entropy_coef=0.01, value_coef=0.5):
        self.env = env
        self.n_state_features = 6
        self.n_actions = 4
        self.model = NSFPNPolicyWithANFIS(self.n_state_features, anfis_rules, anfis_outputs, n_actions=self.n_actions).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        self.last_episode_logs = []  # CHỈNH: Chỉ log episode cuối
        self.episode_rewards = []  # CHỈNH: Lưu reward từng episode
        self.episode_steps = []    # CHỈNH: Lưu số step từng episode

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
        return mask, per_feature_max

    def select_action(self, state_np):
        st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        self.model.train()
        logits, value, diag = self.model(st)
        logits = logits.squeeze(0)
        value = value.item()
        mask, per_feature_max = self.compute_hard_mask_from_anfis_diag(diag)
        logits_np = logits.detach().cpu().numpy()
        for a in range(self.n_actions):
            if mask[a]:
                logits_np[a] = -1e9
        logits = torch.tensor(logits_np, dtype=torch.float32, device=device)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()
        logp = dist.log_prob(torch.tensor(action, device=device)).item()
        with torch.no_grad():
            y, diag2 = self.model.anfis(st)
            anfis_y = y.squeeze(0).detach().cpu().numpy().round(4).tolist()
            anfis_wbar = diag2['w_bar'].squeeze(0).detach().cpu().numpy().round(4).tolist()
            anfis_degrees = diag2['degrees'].squeeze(0).detach().cpu().numpy().round(4).tolist()
        return action, logp, value, probs.detach().cpu().numpy(), mask, per_feature_max.tolist(), anfis_y, anfis_wbar, anfis_degrees

    def train(self, episodes=800, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=None):
        os.makedirs(log_dir, exist_ok=True)
        self.last_episode_logs = []  # CHỈNH: Reset log episode cuối
        self.episode_rewards = []    # CHỈNH: Reset rewards history
        self.episode_steps = []      # CHỈNH: Reset steps history

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            last_action = None
            ep_steps = 0
            ep_total_reward = 0.0

            states_buf = []
            actions_buf = []
            logps_buf = []
            rewards_buf = []
            values_buf = []

            # CHỈNH: Chỉ lưu log nếu là episode cuối
            if ep == episodes:
                episode_logs = []

            while not self.env.is_terminal(state) and ep_steps < max_steps_per_episode:
                state_np = self.state_from_cell(state)
                action, logp, value, probs, mask, per_feature_max, anfis_y, anfis_wbar, anfis_degrees = self.select_action(state_np)
                # Use apply_action to prevent entering blocked; apply_action returns (next_state, collided)
                next_state, collided = self.env.apply_action(state, action)

                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided=collided)
                total_reward = sum(decomposed.values())

                states_buf.append(state_np)
                actions_buf.append(action)
                logps_buf.append(logp)
                rewards_buf.append(total_reward)
                values_buf.append(value)

                # CHỈNH: Chỉ tạo log nếu là episode cuối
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
                        'decomposed_step_penalty': decomposed['step_penalty'],
                        'decomposed_turn': decomposed['turn'],
                        'decomposed_goal': decomposed['goal'],
                        'decomposed_blocked': decomposed['blocked'],
                        'decomposed_near_blocked': decomposed['near_blocked'],
                        'collided': bool(collided),
                        'total_reward_step': round(float(total_reward),4),
                        'next_state': str(next_state),
                        'explanation_anfis': explanation_anfis
                    }
                    episode_logs.append(step_log)

                ep_total_reward += total_reward
                state = next_state
                last_action = action
                ep_steps += 1

            # CHỈNH: Lưu reward và step của episode hiện tại
            self.episode_rewards.append(ep_total_reward)
            self.episode_steps.append(ep_steps)

            # end episode update (A2C-style)
            returns = []
            R = 0.0
            for r in reversed(rewards_buf):
                R = r + self.gamma * R
                returns.insert(0, R)
            if len(returns) == 0:
                continue
            returns = torch.tensor(returns, dtype=torch.float32, device=device)
            values = torch.tensor(values_buf, dtype=torch.float32, device=device)
            logps = torch.tensor(logps_buf, dtype=torch.float32, device=device)
            advantages = returns - values

            policy_loss = -(logps * advantages.detach()).mean()
            value_loss = advantages.pow(2).mean() * self.value_coef

            entropies = []
            for s in states_buf:
                st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _v, _ = self.model(st)
                probs2 = F.softmax(logits, dim=-1)
                ent = -(probs2 * torch.log(probs2 + 1e-8)).sum(dim=-1)
                entropies.append(ent)
            entropy = torch.stack(entropies).mean()
            entropy_loss = - self.entropy_coef * entropy

            total_loss = policy_loss + value_loss + entropy_loss
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # CHỈNH: Chỉ in thông tin episode cuối
            if ep == episodes:
                print(f"\nFINAL EPISODE {ep}/{episodes}:")
                print(f"  Total Reward: {ep_total_reward:.2f}")
                print(f"  Steps: {ep_steps}")
                print(f"  Policy Loss: {policy_loss.item():.4f}")
                print(f"  Value Loss: {value_loss.item():.4f}")
                print(f"  Reached Goal: {'YES' if self.env.is_terminal(state) else 'NO'}")
                
                # Lưu log episode cuối
                self.last_episode_logs = episode_logs
            else:              
                print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps}")

        # CHỈNH: Chỉ lưu 1 file duy nhất cho episode cuối
        timestamp = int(time.time())
        last_episode_file = os.path.join(log_dir, f"final_episode_log_grid{self.env.grid_size}_{timestamp}.csv")
        
        if self.last_episode_logs:
            df = pd.DataFrame(self.last_episode_logs)
            df.to_csv(last_episode_file, index=False)
            print(f"\n[LOG] Final episode log saved to {last_episode_file}")
            
            # Tính toán thống kê
            total_steps = len(self.last_episode_logs)
            total_reward = sum(log['total_reward_step'] for log in self.last_episode_logs)
            reached_goal = self.env.is_terminal(eval(self.last_episode_logs[-1]['next_state']))
            
            print(f"\nFINAL EPISODE STATISTICS:")
            print(f"  Total Steps: {total_steps}")
            print(f"  Total Reward: {total_reward:.2f}")
            print(f"  Reached Goal: {'YES' if reached_goal else 'NO'}")
            
            # In ra path ngắn gọn
            print(f"\nPATH TAKEN:")
            for i, log in enumerate(self.last_episode_logs[:10]):  # Hiển thị 10 bước đầu
                print(f"  Step {i}: {log['state']} -> {log['action']} ({['UP','DOWN','LEFT','RIGHT'][log['action']]})")
            if len(self.last_episode_logs) > 10:
                print(f"  ... and {len(self.last_episode_logs)-10} more steps")
        else:
            print("\n[WARNING] No logs recorded for final episode")

        # CHỈNH: Visualize reward và step qua từng episode
        self.visualize_training_history(log_dir, timestamp)

        if save_model_path:
            torch.save(self.model.state_dict(), save_model_path)
            print(f"[MODEL] Saved model to {save_model_path}")

    def visualize_training_history(self, log_dir, timestamp):
        """CHỈNH: Visualize reward và step qua từng episode"""
        plt.figure(figsize=(12, 5))
        
        # Plot 1: Reward per episode
        plt.subplot(1, 2, 1)
        plt.plot(self.episode_rewards, 'b-', linewidth=1.5)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Reward per Episode')
        plt.grid(True, alpha=0.3)
        
        # Tính moving average để thấy xu hướng
        window_size = max(1, len(self.episode_rewards) // 20)
        if window_size > 1 and len(self.episode_rewards) >= window_size:
            moving_avg = np.convolve(self.episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(self.episode_rewards)), moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window_size})')
            plt.legend()
        
        # Plot 2: Steps per episode
        plt.subplot(1, 2, 2)
        plt.plot(self.episode_steps, 'g-', linewidth=1.5)
        plt.xlabel('Episode')
        plt.ylabel('Steps')
        plt.title('Steps per Episode')
        plt.grid(True, alpha=0.3)
        
        # Tính moving average cho steps
        if window_size > 1 and len(self.episode_steps) >= window_size:
            moving_avg_steps = np.convolve(self.episode_steps, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(self.episode_steps)), moving_avg_steps, 'r-', linewidth=2, label=f'Moving Avg (window={window_size})')
            plt.legend()
        
        plt.tight_layout()
        plot_filename = os.path.join(log_dir, f'training_history_grid{self.env.grid_size}_{timestamp}.png')
        plt.savefig(plot_filename, dpi=150)
        plt.show()
        print(f"[PLOT] Training history saved to {plot_filename}")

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
                                    entropy_coef=0.2)

    start_time = time.time()
    agent.train(episodes=episodes, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=f'nsfpn_anfis_model_grid{grid_size}.pt')
    end_time = time.time()
    print(f"\nTraining completed in {end_time - start_time:.2f}s")