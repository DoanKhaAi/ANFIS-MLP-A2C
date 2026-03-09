import os
import sys
import time
import random
import math
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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




def generate_maze(grid_size, filename, density=0.5):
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
        actions = []
        for action in range(4):
            cand = self.get_candidate(state, action)
            if 0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size:
                actions.append(action)
        return actions

    def apply_action(self, state, action):
        cand = self.get_candidate(state, action)
        # nếu ra ngoài biên: không di chuyển nhưng đánh dấu "collided" để bị trừ điểm như vào ô block
        if not (0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size):
            return state, True
        # nếu va chạm ô blocked: di chuyển vào ô đó và collided = True (giữ như trước)
        if cand in self.blocked_points:
            return cand, True
        # di chuyển bình thường
        return cand, False


    def compute_decomposed_rewards(self, state, action, next_state, last_action, collided=False):

        rewards = {c: 0 for c in self.reward_components}
        rewards['step_penalty'] = -0.5
        if last_action is not None and (
            (action == 0 and last_action == 1) or (action == 1 and last_action == 0) or
            (action == 2 and last_action == 3) or (action == 3 and last_action == 2)):
            rewards['turn'] = -1
        if self.is_terminal(next_state):
            rewards['goal'] = 50
     
        if collided:
            rewards['blocked'] = -10
            self.consecutive_safe_actions = 0
        else:
            pass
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

        degrees = torch.exp(-0.5 * ((b - centers) / (sig + 1e-8))**2)  # (batch, rules, features)
        w = torch.prod(degrees, dim=2)  # (batch, rules)
        w_sum = w.sum(dim=1, keepdim=True) + 1e-8
        w_bar = w / w_sum  # (batch, rules)

        x_exp = b.expand(-1, self.n_rules, -1).unsqueeze(2)  # (batch, rules, 1, features)
        A = self.A.unsqueeze(0)  # (1, rules, outputs, features)
        y_k = (A * x_exp).sum(-1) + self.B.unsqueeze(0)  # (batch, rules, outputs)

        w_bar_exp = w_bar.unsqueeze(-1)  # (batch, rules, 1)
        y = (w_bar_exp * y_k).sum(1)  # (batch, outputs)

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
        self.reward_bias_coef = 0.0
        self.soft_bonus_coef = 0.0   
        self.logit_scale = 2.0        

        self.best_episode_logs = None
        self.best_episode_reward = -1e9
        self.best_episode_num = None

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
        up = dist_in_dir(cell, -1, 0)
        down = dist_in_dir(cell, 1, 0)
        left = dist_in_dir(cell, 0, -1)
        right = dist_in_dir(cell, 0, 1)
        dx = (gx - x) / max(1, grid - 1)
        dy = (gy - y) / max(1, grid - 1)
        return np.array([up, down, left, right, dx, dy], dtype=np.float32)

    def compute_hard_mask_from_anfis_diag(self, diag):
        degrees = diag['degrees'][0].detach().cpu().numpy()
        per_feature_max = degrees.max(axis=0)
        mask = np.zeros(self.n_actions, dtype=bool)  
        return mask, per_feature_max

    def compute_soft_rule_bonus(self, per_feature_max, action):
        return 0.0
 
    def select_action(self, state_np, state_cell, last_action=None):
        explanation_text = ""
        try:
            st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
            self.model.train()
            logits, value, diag = self.model(st)
            logits = logits.squeeze(0)
            value = value.item()
            mask, per_feature_max = self.compute_hard_mask_from_anfis_diag(diag)
            per_feature_max = np.array(per_feature_max, dtype=np.float32)

            logits_np = logits.detach().cpu().numpy().astype(np.float32)

            immediate_rewards = []
            soft_bonuses = []
            for a in range(self.n_actions):
                next_s, collided = self.env.apply_action(state_cell, a)

                decomposed = self.env.compute_decomposed_rewards(state_cell, a, next_s, last_action, collided=collided)
                base = sum(decomposed.values())
                soft = self.compute_soft_rule_bonus(per_feature_max, a)
                immediate_rewards.append(base)
                soft_bonuses.append(soft)

            immediate_rewards = np.array(immediate_rewards, dtype=np.float32)
            soft_bonuses = np.array(soft_bonuses, dtype=np.float32)

            if immediate_rewards.std() > 1e-8:
                norm_rewards = (immediate_rewards - immediate_rewards.mean()) / (immediate_rewards.std())
            else:
                norm_rewards = immediate_rewards - immediate_rewards.mean()

            final_bonus = self.reward_bias_coef * norm_rewards + self.soft_bonus_coef * soft_bonuses

            logits_np = logits_np + final_bonus * self.logit_scale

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
                # round ANFIS outputs/degrees to 2 decimals for logging
                anfis_y = np.round(y.squeeze(0).detach().cpu().numpy(), 2).tolist()
                anfis_wbar = np.round(diag2['w_bar'].squeeze(0).detach().cpu().numpy(), 2).tolist()
                anfis_degrees = np.round(diag2['degrees'].squeeze(0).detach().cpu().numpy(), 2).tolist()

            try:
                logits_orig, _, _ = self.model(st)
                probs_orig = F.softmax(logits_orig, dim=-1)
                base_prob = probs_orig[0, action].item()

                # w_bar and y_k
                w_bar_np = anfis_wbar
                A = self.model.anfis.A.detach()   # [rules, outputs, features]
                B = self.model.anfis.B.detach()   # [rules, outputs]
                st_feat = st.detach().squeeze(0)   # [features]
                y_k = (A * st_feat.unsqueeze(0).unsqueeze(0)).sum(-1) + B  # [rules, outputs]

                rule_effects = []  # (rule_idx, effect_on_chosen_action, w_bar)

                for rule_idx in range(len(w_bar_np)):
                    if w_bar_np[rule_idx] < 0.001:
                    #if w_bar_np[rule_idx] == 0:
                        continue

                    w_bar_masked = torch.zeros_like(diag2['w_bar'])
                    w_bar_masked[0, rule_idx] = w_bar_np[rule_idx]

                    y_single = (w_bar_masked.unsqueeze(-1) * y_k).sum(1)  # [1, outputs]

                    h_single = self.model.mlp(y_single)
                    logits_single = self.model.policy_head(h_single)
                    probs_single = F.softmax(logits_single, dim=-1)
                    prob_with_rule = probs_single[0, action].item()

                    baseline_prob = 0.25
                    effect = prob_with_rule - baseline_prob

                    rule_effects.append((rule_idx, effect, w_bar_np[rule_idx]))

                rule_effects.sort(key=lambda x: abs(x[1]), reverse=True)

                # --- TẠO DANH SÁCH TẤT CẢ CENTERS KÈM MỨC ĐỘ ẢNH HƯỞNG ---
                all_centers_with_effects = []
                for rule_idx, effect, w in rule_effects:
                    center_values = np.round(self.model.anfis.rule_centers[rule_idx].detach().cpu().numpy(), 3).tolist()
                    all_centers_with_effects.append({
                        'rule_idx': rule_idx,
                        'effect': round(effect, 4),
                        'weight': round(w, 4),
                        'centers': center_values
                    })
                
                # --- TÍNH CENTER TRUNG BÌNH CÓ TRỌNG SỐ (WEIGHTED AVERAGE) ---
                # Trọng số là |effect| * weight (mức độ ảnh hưởng tổng hợp)
                """weighted_centers_sum = np.zeros(self.n_state_features)
                total_influence_weight = 0
                
                for rule_idx, effect, w in rule_effects:
                    influence_weight = abs(effect) * w  # Mức độ ảnh hưởng tổng hợp
                    if influence_weight > 1e-6:
                        center_vals = self.model.anfis.rule_centers[rule_idx].detach().cpu().numpy()
                        weighted_centers_sum += center_vals * influence_weight
                        total_influence_weight += influence_weight
                
                if total_influence_weight > 0:
                    weighted_avg_center = (weighted_centers_sum / total_influence_weight).tolist()
                else:
                    weighted_avg_center = [0.0] * self.n_state_features
                
                weighted_avg_center_rounded = [round(x, 3) for x in weighted_avg_center]"""
                # --- TÍNH CENTER TRUNG BÌNH CÓ TRỌNG SỐ (WEIGHTED AVERAGE) ---
                # Trọng số là |effect| / tổng |effect| (chỉ dùng effect, không dùng w_bar)
                weighted_centers_sum = np.zeros(self.n_state_features)
                total_effect_sum = 0

                # Bước 1: Tính tổng |effect| của tất cả rules
                for rule_idx, effect, w in rule_effects:
                    total_effect_sum += abs(effect)

                # Bước 2: Nếu tổng effect > 0, tính weighted average với trọng số |effect|/total_effect_sum
                if total_effect_sum > 1e-6:
                    for rule_idx, effect, w in rule_effects:
                        influence_weight = abs(effect) / total_effect_sum  # Trọng số chuẩn hóa theo effect
                        if influence_weight > 1e-6:
                            center_vals = self.model.anfis.rule_centers[rule_idx].detach().cpu().numpy()
                            weighted_centers_sum += center_vals * influence_weight
                    
                    weighted_avg_center = weighted_centers_sum.tolist()  # Không cần chia vì đã chuẩn hóa
                else:
                    weighted_avg_center = [0.0] * self.n_state_features

                weighted_avg_center_rounded = [round(x, 3) for x in weighted_avg_center]

                if rule_effects:
                    top_rule_idx, top_effect, top_w = rule_effects[0]

                    if abs(top_effect) < 0.001:
                        most_influential_text = f"No single rule strongly influences the action (max effect: {top_effect:.3f})"
                    else:
                        centers_rule = np.round(self.model.anfis.rule_centers[top_rule_idx].detach().cpu().numpy(), 2).tolist()
                        degs = np.round(diag2['degrees'].squeeze(0)[top_rule_idx].detach().cpu().numpy(), 2).tolist()

                        action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']

                        # Build specialized state description for this rule
                        spec_parts = []
                        feature_names = ['up_dist', 'down_dist', 'left_dist', 'right_dist', 'dx_goal', 'dy_goal']

                        # (A) Describe the chosen-action-related center status
                        chosen_center = centers_rule[action] if action < len(centers_rule) else float('nan')
                        chosen_feature_val = float(state_np[action]) if action < len(state_np) else float('nan')
                        if not np.isnan(chosen_center):
                            if chosen_center > 0.2:
                                spec_parts.append(f"{action_names[action]} is HIGH ({chosen_feature_val:.2f})")
                            elif chosen_center > 0.1:
                                spec_parts.append(f"{action_names[action]} is MEDIUM ({chosen_feature_val:.2f})")
                            else:
                                spec_parts.append(f"{action_names[action]} is LOW ({chosen_feature_val:.2f})")

                        # (B) For other directions: report blocked directions
                        blocked_dirs = []
                        for i in range(4):
                            if i == action:
                                continue
                            center_i = centers_rule[i] if i < len(centers_rule) else float('nan')
                            feat_i = float(state_np[i]) if i < len(state_np) else float('nan')
                            if (not np.isnan(center_i)) and center_i < 4.0 and feat_i == 0.0:
                                blocked_dirs.append(f"{action_names[i]} is BLOCKED")
                        if blocked_dirs:
                            spec_parts.extend(blocked_dirs)

                        # Compose most_influential_text
                        most_influential_text = (
                            f"Rule {top_rule_idx} has the strongest influence (effect: {top_effect:.3f}, weight: {top_w:.2f}). "
                            f"This rule prefers {action_names[action]} "
                            f"and specializes in states where: "
                        )

                        if spec_parts:
                            most_influential_text += ", ".join(spec_parts) + ". "
                        else:
                            most_influential_text += "no strong specialization detected. "

                        dx = centers_rule[4] if 4 < len(centers_rule) else 0.0
                        dy = centers_rule[5] if 5 < len(centers_rule) else 0.0

                        moving_toward = False
                        if dx > 0 and action_names[action] == "DOWN":
                            moving_toward = True
                        if dx < 0 and action_names[action] == "UP":
                            moving_toward = True
                        if dy > 0 and action_names[action] == "RIGHT":
                            moving_toward = True
                        if dy < 0 and action_names[action] == "LEFT":
                            moving_toward = True
                        if moving_toward:
                            most_influential_text += f"The chosen action, {action_names[action]}, moves toward the goal."
                        else:
                            most_influential_text += f"The chosen action, {action_names[action]} is NOT moving directly toward the primary goal axis."

                        if len(rule_effects) > 1:
                            second_rule_idx, second_effect, second_w = rule_effects[1]
                            if abs(second_effect) > 0.05:
                                most_influential_text += f" Rule {second_rule_idx} also contributes (effect: {second_effect:.3f})."

                else:
                    most_influential_text = "No rules significantly activated."

                # ---------------------------
                # Build comprehensive explanation text
                # ---------------------------
                action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
                feature_names = ['up_dist', 'down_dist', 'left_dist', 'right_dist', 'dx_goal', 'dy_goal']

                lines = []
                lines.append(f"State: {state_cell}")
                lines.append(f"Action chosen: {action_names[action]} (probability: {probs[action].item():.3f})")
                lines.append(f"Features: { {feature_names[i]: round(float(state_np[i]), 2) for i in range(len(feature_names))} }")
                lines.append(f"Centers: {np.round(self.model.anfis.rule_centers[top_rule_idx].detach().cpu().numpy(),2).tolist() if rule_effects else 'N/A'}")
                lines.append("\n=== RULE INFLUENCE ANALYSIS ===")
                lines.append(most_influential_text)

                if rule_effects:
                    lines.append("\nTop influencing rules:")
                    for i, (rule_idx, effect, w) in enumerate(rule_effects[:3]):
                        lines.append(f"  Rule {rule_idx}: effect={effect:.3f}, weight={w:.3f}")

                explanation_text = "\n".join(lines)

            except Exception as e:
                # Fallback explanation
                explanation_text = f"[Simplified Explanation] State: {state_cell}, Action: {['UP','DOWN','LEFT','RIGHT'][action]}. "
                explanation_text += f"Rule activation analysis failed: {str(e)}"
                
                # Fallback values nếu có lỗi
                all_centers_with_effects = []
                weighted_avg_center_rounded = [0.0] * self.n_state_features

            # final return (thêm 2 giá trị mới)
            return (
                action,
                logp,
                value,
                probs.detach().cpu().numpy(),
                mask,
                per_feature_max.tolist(),
                anfis_y,
                anfis_wbar,
                anfis_degrees,
                explanation_text,
                all_centers_with_effects,      # Danh sách centers của tất cả rules kèm effect
                weighted_avg_center_rounded     # Center trung bình có trọng số
            )

        except Exception as outer_e:
            # If unexpected error, return safe defaults
            try:
                action = 0
                logp = 0.0
                value = 0.0
                probs_np = np.array([1.0 if i == 0 else 0.0 for i in range(self.n_actions)], dtype=np.float32)
                mask = np.zeros(self.n_actions, dtype=bool)
                per_feature_max_list = [0.0] * self.n_state_features
                anfis_y = [0.0] * (self.model.anfis.n_outputs if hasattr(self.model.anfis, 'n_outputs') else 8)
                anfis_wbar = [0.0] * (self.model.anfis.n_rules if hasattr(self.model.anfis, 'n_rules') else 12)
                anfis_degrees = [[0.0]*self.n_state_features for _ in range(len(anfis_wbar))]
                explanation_text = f"[ERROR] select_action failure: {str(outer_e)}"
                all_centers_with_effects = []
                weighted_avg_center_rounded = [0.0] * self.n_state_features
                return (
                    action,
                    logp,
                    value,
                    probs_np,
                    mask,
                    per_feature_max_list,
                    anfis_y,
                    anfis_wbar,
                    anfis_degrees,
                    explanation_text,
                    all_centers_with_effects,
                    weighted_avg_center_rounded
                )
            except Exception:
                return (
                    0, 0.0, 0.0,
                    np.array([1.0,0.0,0.0,0.0], dtype=np.float32),
                    np.zeros(self.n_actions, dtype=bool),
                    [0.0]*self.n_state_features,
                    [0.0]*8,
                    [0.0]*12,
                    [[0.0]*self.n_state_features for _ in range(12)],
                    "[CRITICAL ERROR] select_action fatal",
                    [],
                    [0.0]*self.n_state_features
                )

    def train(self, episodes=800, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=None,
          visualize_each_episode=False, visualize_every=1):

        os.makedirs(log_dir, exist_ok=True)
        
        self.best_episode_logs = None
        self.best_episode_reward = -1e9
        self.best_episode_num = None

        # Collect rewards per episode for visualization
        ep_rewards = []

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            last_action = None
            ep_steps = 0
            ep_total_reward = 0.0

            states_buf = []
            actions_buf = []
            rewards_buf = []

            # CREATE log container for this episode (we will keep it if this becomes best)
            episode_logs = []

            while not self.env.is_terminal(state) and ep_steps < max_steps_per_episode:
                state_np = self.state_from_cell(state)
                # select_action mới nhận cả state cell và last_action
                action, logp, value, probs, mask, per_feature_max, anfis_y, anfis_wbar, anfis_degrees, explanation_text, all_centers_with_effects, weighted_avg_center = self.select_action(state_np, state, last_action)
                # Use apply_action to move (agent can enter blocked cells)
                next_state, collided = self.env.apply_action(state, action)

                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided=collided)
                base_reward = sum(decomposed.values())
                soft_bonus = self.compute_soft_rule_bonus(np.array(per_feature_max), action)
                total_reward = base_reward + soft_bonus

                # Store only states/actions/rewards (DO NOT store logp/value as float)
                states_buf.append(state_np)
                actions_buf.append(action)
                rewards_buf.append(total_reward)

                step_log = {
                    'episode': ep,
                    'step': ep_steps,
                    'state': str(state),
                    'action': int(action),
                    'total_reward_step': round(float(total_reward),4),
                    'next_state': str(next_state),
                    'explanation_anfis': explanation_text,
                    # Thêm 2 cột mới
                    'all_rules_centers_with_effects': str(all_centers_with_effects),  # Lưu dạng string để dễ đọc trong CSV
                    'weighted_avg_center': str(weighted_avg_center)                   # Center trung bình có trọng số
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
                if ep == episodes:
                    print("\n[FINAL EPISODE] No steps taken in final episode.")
                if ep_total_reward >= self.best_episode_reward:
                    self.best_episode_reward = ep_total_reward
                    self.best_episode_logs = episode_logs.copy()
                    self.best_episode_num = ep
                ep_rewards.append(ep_total_reward)
                continue

            returns = torch.tensor(returns, dtype=torch.float32, device=device)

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

            # Update best episode if this one is better
            if ep_total_reward > self.best_episode_reward:
                self.best_episode_reward = ep_total_reward
                self.best_episode_logs = episode_logs.copy()
                self.best_episode_num = ep

            if ep == episodes:
                print(f"\nFINAL EPISODE {ep}/{episodes}:")
                print(f"  Total Reward: {ep_total_reward:.2f}")
                print(f"  Steps: {ep_steps}")
                print(f"  Policy Loss: {policy_loss.item():.4f}")
                print(f"  Value Loss: {value_loss.item():.4f}")
                print(f"  Reached Goal: {'YES' if self.env.is_terminal(state) else 'NO'}")
            else:
                print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps}")

            # append reward for visualization
            ep_rewards.append(ep_total_reward)

            if visualize_each_episode and len(episode_logs) > 0 and (visualize_every <= 1 or (ep % visualize_every) == 0):
                try:
                    # Build path list from logs and visualize (reuse existing helper)
                    path = [eval(episode_logs[0]['state'])]
                    for log in episode_logs:
                        nxt = eval(log['next_state'])
                        path.append(nxt)
                    # Call visualize_logged_path which saves an image for this episode
                    visualize_logged_path(self.env, self, path)
                except Exception as e:
                    print(f"[WARN] Could not visualize episode {ep}: {e}")

        timestamp = int(time.time())
        if len(ep_rewards) > 0:
            rewards_df = pd.DataFrame({
                'episode': list(range(1, len(ep_rewards) + 1)),
                'reward': ep_rewards
            })
            rewards_csv = os.path.join(log_dir, f'episode_rewards_grid{self.env.grid_size}_{timestamp}.csv')
            rewards_df.to_csv(rewards_csv, index=False)
            print(f"\n[LOG] Episode rewards saved to {rewards_csv}")

            # Plot reward curve + moving average
            try:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(range(1, len(ep_rewards) + 1), ep_rewards, label='Episode reward', alpha=0.6)
                # moving average window
                window = 50 if len(ep_rewards) >= 50 else 1
                if window > 1:
                    mv = np.convolve(ep_rewards, np.ones(window)/window, mode='valid')
                    ax.plot(range(window, len(ep_rewards) + 1), mv, label=f'Moving avg (w={window})', linewidth=2)
                ax.set_xlabel('Episode')
                ax.set_ylabel('Total reward')
                ax.set_title(f'Reward per Episode (grid {self.env.grid_size})')
                ax.legend()
                plt.grid(alpha=0.3)
                reward_plot_file = os.path.join(log_dir, f'reward_curve_grid{self.env.grid_size}_{timestamp}.png')
                plt.tight_layout()
                plt.savefig(reward_plot_file, dpi=150, bbox_inches='tight')
                plt.show()
                print(f"Reward curve saved to: {reward_plot_file}")
            except Exception as e:
                print(f"[WARN] Could not plot rewards: {e}")

        if self.best_episode_logs:
            best_log_file = os.path.join(log_dir, f"best_episode_log_grid{self.env.grid_size}_ep{self.best_episode_num}_{timestamp}.csv")
            df = pd.DataFrame(self.best_episode_logs)
            df.to_csv(best_log_file, index=False)
            print(f"\n[LOG] Best episode ({self.best_episode_num}) log saved to {best_log_file}")

            # Print summary for best episode
            print(f"\nBEST EPISODE SUMMARY (episode {self.best_episode_num}):")
            print(f"  Total reward: {self.best_episode_reward:.2f}")
            print(f"  Total steps: {len(self.best_episode_logs)}")
            final_state = eval(self.best_episode_logs[-1]['next_state'])
            print(f"  Reached goal: {'YES' if final_state == self.env.end else 'NO'}")

            # Print path short
            print(f"\nPATH (first 10 steps) of best episode:")
            for i, log in enumerate(self.best_episode_logs[:10]):
                action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
                print(f"  Step {i}: {log['state']} -> {action_names[log['action']]}")
            if len(self.best_episode_logs) > 10:
                print(f"  and {len(self.best_episode_logs)-10} more steps")

            #Build path list and visualize 
            try:
                # states from logs (as tuples)
                path = [eval(self.best_episode_logs[0]['state'])]
                for log in self.best_episode_logs:
                    nxt = eval(log['next_state'])
                    path.append(nxt)
                # visualize using helper (below)
                visualize_logged_path(self.env, self, path)
            except Exception as e:
                print(f"[WARN] Could not visualize logged path: {e}")
        else:
            print("\n[WARNING] No logs recorded for any episode")

        if save_model_path:
            torch.save(self.model.state_dict(), save_model_path)
            print(f"[MODEL] Saved model to {save_model_path}")


def visualize_logged_path(env, agent, path, show=True, show_cell_coords=False, show_step_labels=False, show_grid=True):

    import time
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    print("\n" + "="*50)
    print("VISUALIZING LOGGED EPISODE PATH")
    print("="*50)

    fig, ax = plt.subplots(figsize=(10, 10))
    grid_size = env.grid_size

    # Draw grid cells (patches) with low zorder so grid lines can be drawn on top
    for i in range(grid_size):
        for j in range(grid_size):
            if (i, j) in env.blocked_points:
                ax.add_patch(Rectangle((j, i), 1, 1, color='black', alpha=0.7, zorder=0))
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, color='white', edgecolor='black', zorder=0))
            if show_cell_coords:
                ax.text(j + 0.5, i + 0.5, f'({i},{j})', ha='center', va='center', fontsize=8, color='gray', zorder=1)

    # Draw explicit grid lines (so cell edges are clearly visible)
    if show_grid:
        for i in range(grid_size + 1):
            # horizontal lines
            ax.plot([0, grid_size], [i, i], linewidth=0.8, color='black', zorder=1)
            # vertical lines
            ax.plot([i, i], [0, grid_size], linewidth=0.8, color='black', zorder=1)

    # Highlight start and end (above grid lines)
    start = env.start
    end = env.end
    ax.add_patch(Rectangle((start[1], start[0]), 1, 1, color='lime', alpha=0.8, zorder=4))
    #ax.text(start[1] + 0.5, start[0] + 0.5, ha='center', va='center', fontweight='bold', fontsize=12, zorder=5)
    ax.add_patch(Rectangle((end[1], end[0]), 1, 1, color='cyan', alpha=0.8, zorder=4))
    #ax.text(end[1] + 0.5, end[0] + 0.5, 'GOAL', ha='center', va='center', fontweight='bold', fontsize=12, zorder=5)

    # Draw the path lines/arrows/points (on top)
    for idx in range(len(path) - 1):
        current = path[idx]
        next_cell = path[idx + 1]
        current_center = (current[1] + 0.5, current[0] + 0.5)
        next_center = (next_cell[1] + 0.5, next_cell[0] + 0.5)

        ax.plot([current_center[0], next_center[0]],
                [current_center[1], next_center[1]],
                color='blue', linewidth=3, alpha=0.6, zorder=6)

        mid_x = (current_center[0] + next_center[0]) / 2
        mid_y = (current_center[1] + next_center[1]) / 2
        dx = next_center[0] - current_center[0]
        dy = next_center[1] - current_center[1]

        ax.arrow(mid_x - dx*0.1, mid_y - dy*0.1,
                 dx*0.2, dy*0.2,
                 head_width=0.15, head_length=0.15,
                 fc='darkblue', ec='darkblue', alpha=0.9, zorder=7)

    for idx, cell in enumerate(path):
        ax.plot(cell[1] + 0.5, cell[0] + 0.5, 'o', markersize=10, color='blue', alpha=0.9, zorder=8)
        if show_step_labels:
            ax.text(cell[1] + 0.5, cell[0] + 0.5, str(idx), ha='center', va='center', color='white', fontweight='bold', fontsize=9, zorder=9)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(f'Logged Episode Path Visualization\nTotal steps: {len(path)-1}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)

    legend_elements = [
        Rectangle((0, 0), 1, 1, color='lime', alpha=0.7, label='Start'),
        Rectangle((0, 0), 1, 1, color='cyan', alpha=0.7, label='Goal'),
        Rectangle((0, 0), 1, 1, color='black', alpha=0.7, label='Blocked'),
        Rectangle((0, 0), 1, 1, color='white', edgecolor='black', label='Free'),
        plt.Line2D([0], [0], color='blue', linewidth=3, alpha=0.6, label='Path')
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))

    plt.tight_layout()
    timestamp = int(time.time())
    save_path = f'logged_path_visualization_grid{grid_size}_{timestamp}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Logged path visualization saved to: {save_path}") 
    if show:
        plt.show()

    # Print textual path
    print("\nPath taken (logged):")
    print("-" * 30)
    for idx, cell in enumerate(path):
        status = " (START)" if idx == 0 else ""
        status = " (GOAL)" if cell == env.end else status
        print(f"Step {idx:3d}: {cell}{status}")

    return path


# -------------------------------
# ---------  Main ---------------
# -------------------------------
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python nsfpn_anfis_maze_full.py <maze_file> [episodes] [--visualize] [--visualize_every=N]")
        sys.exit(1)

    maze_file = sys.argv[1]
    # parse episodes only if the second arg is numeric (not a flag)
    episodes = 1500
    if len(sys.argv) > 2 and not sys.argv[2].startswith('-'):
        try:
            episodes = int(sys.argv[2])
        except Exception:
            episodes = 1000

    # optional visualization flags
    visualize_flag = ('--visualize' in sys.argv) or ('-v' in sys.argv)
    visualize_every = 1
    for arg in sys.argv[3:]:
        if arg.startswith('--visualize_every='):
            try:
                visualize_every = int(arg.split('=')[1])
            except Exception:
                visualize_every = 1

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
                                    entropy_coef=1.0)

    start_time = time.time()
    agent.train(episodes=episodes, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=f'nsfpn_anfis_model_grid{grid_size}.pt',
                visualize_each_episode=visualize_flag, visualize_every=visualize_every)
    end_time = time.time()
    print(f"Done. Training time: {end_time - start_time:.2f}s. Check excel-results/ for logs.")
