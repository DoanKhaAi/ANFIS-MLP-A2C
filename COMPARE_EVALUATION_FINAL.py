
import os 
import sys
import time
import random
import math
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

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

def generate_maze(grid_size, filename, density=0.30):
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
        #self.end = (0, 9)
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
        if not (0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size):
            return state, True
        if cand in self.blocked_points:
            return cand, True
            #return state, True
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
# --------- BASELINE 1: Rule-based Fuzzy ---------
# -------------------------------

class RuleBasedFuzzyAgent:
    """Baseline 1: Enhanced rule-based fuzzy controller with more rules"""
    
    def __init__(self, env):
        self.env = env
        self.name = "Rule-Based Fuzzy"
        self.visited = set()
        self.last_positions = deque(maxlen=5)  
        self.stuck_counter = 0
        self.exploration_bias = 0.2
    
    def select_action(self, state_cell):
        x, y = state_cell
        gx, gy = self.env.end
        grid = self.env.grid_size
        
   
        self.visited.add(state_cell)
        
   
        self.last_positions.append(state_cell)
        
 
        if len(self.last_positions) >= 3:
            if self.last_positions.count(state_cell) >= 2:
                self.stuck_counter += 1
            else:
                self.stuck_counter = max(0, self.stuck_counter - 1)
        
        directions = {
            0: {'name': 'UP', 'dx': -1, 'dy': 0},
            1: {'name': 'DOWN', 'dx': 1, 'dy': 0},
            2: {'name': 'LEFT', 'dx': 0, 'dy': -1},
            3: {'name': 'RIGHT', 'dx': 0, 'dy': 1}
        }
        
        scores = {a: 0.0 for a in directions.keys()}
        
        dx_goal = gx - x
        dy_goal = gy - y
        
        for action, dir_info in directions.items():
            next_x, next_y = x + dir_info['dx'], y + dir_info['dy']
            if 0 <= next_x < grid and 0 <= next_y < grid:
                new_dist = abs(gx - next_x) + abs(gy - next_y)
                old_dist = abs(gx - x) + abs(gy - y)
                if new_dist < old_dist:
                    scores[action] += 3.0  
                elif new_dist == old_dist:
                    scores[action] += 0.5  
                else:
                    scores[action] -= 1.0  
        
        # RULE 2: 
        for action in directions.keys():
            cand, collided = self.env.apply_action(state_cell, action)
            if collided:
                scores[action] -= 10.0 
            elif cand in self.visited:
                scores[action] -= 1.0  
        
        # RULE 3: 
        if len(self.last_positions) >= 2:
            prev_pos = self.last_positions[-2]
            if prev_pos != state_cell:
            
                dx_prev = x - prev_pos[0]
                dy_prev = y - prev_pos[1]
                
                for action, dir_info in directions.items():
                    if dir_info['dx'] == dx_prev and dir_info['dy'] == dy_prev:
                        scores[action] += 2.0 
        
        # RULE 4: 
        for action in directions.keys():
            cand, collided = self.env.apply_action(state_cell, action)
            if not collided:
             
                valid_moves_from_cand = 0
                for a2 in directions.keys():
                    cand2, collided2 = self.env.apply_action(cand, a2)
                    if not collided2:
                        valid_moves_from_cand += 1
                
                if valid_moves_from_cand == 1:  # Dead end
                    scores[action] -= 3.0
                elif valid_moves_from_cand >= 3:  
                    scores[action] += 1.0
        
        # RULE 5: 
        if self.stuck_counter >= 3:
            for action in directions.keys():
                cand, collided = self.env.apply_action(state_cell, action)
                if not collided and cand not in self.visited:
                    scores[action] += 5.0  
                    self.stuck_counter = 0  # Reset counter
        
        # RULE 6: 
        for action in directions.keys():
            cand, collided = self.env.apply_action(state_cell, action)
            if not collided:
             
                cx, cy = cand
                if cx == 0 or cx == grid-1 or cy == 0 or cy == grid-1:
                    scores[action] += 0.5 # Ưu tiên nhẹ cho biên
        
        # RULE 7: 
        if len(self.last_positions) >= 2:
            prev_pos = self.last_positions[-2]
            for action, dir_info in directions.items():
                next_pos = (x + dir_info['dx'], y + dir_info['dy'])
                if next_pos == prev_pos:
                    scores[action] -= 2.0  
        
        # RULE 8: 
        if abs(dx_goal) > abs(dy_goal):  
            scores[0] += 1.0  # UP
            scores[1] += 1.0  # DOWN
        else:  #
            scores[2] += 1.0  # LEFT
            scores[3] += 1.0  # RIGHT
        
        # RULE 9: 
        for action, dir_info in directions.items():
            cand, collided = self.env.apply_action(state_cell, action)
            if not collided:
                
                open_space = 0
                cx, cy = cand
                while True:
                    next_cx, next_cy = cx + dir_info['dx'], cy + dir_info['dy']
                    if (0 <= next_cx < grid and 0 <= next_cy < grid and 
                        (next_cx, next_cy) not in self.env.blocked_points):
                        open_space += 1
                        cx, cy = next_cx, next_cy
                    else:
                        break
                scores[action] += min(open_space * 0.3, 2.0) 
        
        # RULE 10: 
        if dx_goal > 0:  
            scores[1] += 2.0  
        elif dx_goal < 0:  
            scores[0] += 2.0  
            
        if dy_goal > 0:  
            scores[3] += 2.0  
        elif dy_goal < 0: 
            scores[2] += 2.0 
        

        for action in scores.keys():
            scores[action] += random.uniform(-0.1, 0.1)
        
       
        best_action = max(scores.items(), key=lambda x: x[1])[0]
        
        return best_action
    
    def reset(self):
        """Reset agent state for new episode"""
        self.visited.clear()
        self.last_positions.clear()
        self.stuck_counter = 0

# -------------------------------
# --------- BASELINE 2: ANFIS->Action ---------
# -------------------------------

class ANFISDirectAgent:
    """Baseline 2: ANFIS directly outputs action probabilities"""
    
    def __init__(self, env, n_rules=12):
        self.env = env
        self.name = "ANFIS-Direct"
        self.n_state_features = 6
        self.n_rules = n_rules
        self.n_actions = 4
        
        # Simple ANFIS that directly maps to action probabilities
        self.model = ANFISDirect(self.n_state_features, self.n_rules, self.n_actions)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
    
    def state_from_cell(self, cell):
        """Convert cell to feature vector (same as main method)"""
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
    
    def select_action(self, state_cell):
        state_np = self.state_from_cell(state_cell)
        state_tensor = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            probs, _ = self.model(state_tensor)
            probs = probs.squeeze(0).numpy()
            
        # Epsilon-greedy exploration
        if np.random.random() < 0.2:  
            return np.random.choice(self.n_actions)
        else:
            return int(np.argmax(probs))
    
    def train(self, episodes=200, max_steps=100):
        """Train ANFIS-Direct agent and return per-episode rewards and best path"""
        print(f"\nTraining {self.name} agent...")
        ep_rewards = []
        best_episode_reward = -1e9
        best_episode_path = None
        best_episode_num = None
        
        for episode in range(1, episodes + 1):
            state = self.env.reset()
            episode_reward = 0.0
            last_action = None
            episode_path = [state]
            
            for step in range(max_steps):
                action = self.select_action(state)
                next_state, collided = self.env.apply_action(state, action)
                
                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided)
                reward = sum(decomposed.values())
                episode_reward += reward
                episode_path.append(next_state)
                
                # Very simple update: treat probs as Q-values and do one-step TD-like update
                state_tensor = torch.tensor(self.state_from_cell(state), dtype=torch.float32).unsqueeze(0)
                next_tensor = torch.tensor(self.state_from_cell(next_state), dtype=torch.float32).unsqueeze(0)
                
                with torch.no_grad():
                    next_probs, _ = self.model(next_tensor)
                    next_value = torch.max(next_probs)
                    target = reward + 0.99 * next_value
                
                current_probs, _ = self.model(state_tensor)
                current_value = current_probs[0, action]
                
                loss = F.mse_loss(current_value, target)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                state = next_state
                last_action = action
                
                if self.env.is_terminal(state):
                    break
            
            ep_rewards.append(episode_reward)
            
            # Track best episode
            if episode_reward > best_episode_reward:
                best_episode_reward = episode_reward
                best_episode_path = episode_path.copy()
                best_episode_num = episode
            
            #if episode % 50 == 0 or episode == episodes:
            print(f"  Episode {episode}/{episodes} Reward: {episode_reward:.2f}")
        
        return ep_rewards, best_episode_path

class ANFISDirect(nn.Module):
    """Simple ANFIS that directly outputs action probabilities"""
    
    def __init__(self, n_features, n_rules, n_actions):
        super().__init__()
        self.n_features = n_features
        self.n_rules = n_rules
        self.n_actions = n_actions
        
        # Rule premises (Gaussian MFs)
        self.centers = nn.Parameter(torch.randn(n_rules, n_features) * 0.5)
        self.sigmas = nn.Parameter(torch.ones(n_rules, n_features) * 0.5)
        
        # Rule consequents (linear functions for each action)
        self.A = nn.Parameter(torch.randn(n_rules, n_actions, n_features) * 0.1)
        self.B = nn.Parameter(torch.zeros(n_rules, n_actions))
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Compute rule firing strengths
        x_exp = x.unsqueeze(1)  # [batch, 1, features]
        centers_exp = self.centers.unsqueeze(0)  # [1, rules, features]
        sigmas_exp = self.sigmas.unsqueeze(0)  # [1, rules, features]
        
        # Gaussian membership
        degrees = torch.exp(-0.5 * ((x_exp - centers_exp) / (sigmas_exp + 1e-8))**2)
        w = torch.prod(degrees, dim=2)  # [batch, rules]
        w_sum = w.sum(dim=1, keepdim=True) + 1e-8
        w_bar = w / w_sum  # [batch, rules]
        
        # Compute rule outputs
        x_exp2 = x_exp.expand(-1, self.n_rules, -1).unsqueeze(2)  # [batch, rules, 1, features]
        A_exp = self.A.unsqueeze(0)  # [1, rules, actions, features]
        B_exp = self.B.unsqueeze(0)  # [1, rules, actions]
        
        y_k = (A_exp * x_exp2).sum(-1) + B_exp  # [batch, rules, actions]
        
        # Weighted average
        w_bar_exp = w_bar.unsqueeze(-1)  # [batch, rules, 1]
        y = (w_bar_exp * y_k).sum(1)  # [batch, actions]
        
        # Softmax to get probabilities
        probs = F.softmax(y, dim=-1)
        
        return probs, {'w': w, 'w_bar': w_bar, 'degrees': degrees}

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

        self.reward_bias_coef = 0.7
        self.soft_bonus_coef = 0.0
        self.logit_scale = 2.0

        self.best_episode_logs = None
        self.best_episode_reward = -1e9
        self.best_episode_num = None
        self.best_episode_path = None  
        self.name = "NSFPN-ANFIS (Our Method)"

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
                anfis_y = np.round(y.squeeze(0).detach().cpu().numpy(), 2).tolist()
                anfis_wbar = np.round(diag2['w_bar'].squeeze(0).detach().cpu().numpy(), 2).tolist()
                anfis_degrees = np.round(diag2['degrees'].squeeze(0).detach().cpu().numpy(), 2).tolist()

            try:
                logits_orig, _, _ = self.model(st)
                probs_orig = F.softmax(logits_orig, dim=-1)
                base_prob = probs_orig[0, action].item()

                w_bar_np = anfis_wbar
                A = self.model.anfis.A.detach()
                B = self.model.anfis.B.detach()
                st_feat = st.detach().squeeze(0)
                y_k = (A * st_feat.unsqueeze(0).unsqueeze(0)).sum(-1) + B

                rule_effects = []

                for rule_idx in range(len(w_bar_np)):
                    if w_bar_np[rule_idx] < 0.001:
                        continue

                    w_bar_masked = torch.zeros_like(diag2['w_bar'])
                    w_bar_masked[0, rule_idx] = w_bar_np[rule_idx]

                    y_single = (w_bar_masked.unsqueeze(-1) * y_k).sum(1)
                    h_single = self.model.mlp(y_single)
                    logits_single = self.model.policy_head(h_single)
                    probs_single = F.softmax(logits_single, dim=-1)
                    prob_with_rule = probs_single[0, action].item()

                    baseline_prob = 0.25
                    effect = prob_with_rule - baseline_prob

                    rule_effects.append((rule_idx, effect, w_bar_np[rule_idx]))

                rule_effects.sort(key=lambda x: abs(x[1]), reverse=True)

                if rule_effects:
                    top_rule_idx, top_effect, top_w = rule_effects[0]

                    if abs(top_effect) < 0.001:
                        most_influential_text = f"No single rule strongly influences the action (max effect: {top_effect:.3f})"
                    else:
                        centers_rule = np.round(self.model.anfis.rule_centers[top_rule_idx].detach().cpu().numpy(), 2).tolist()
                        degs = np.round(diag2['degrees'].squeeze(0)[top_rule_idx].detach().cpu().numpy(), 2).tolist()

                        action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']

                        spec_parts = []
                        feature_names = ['up_dist', 'down_dist', 'left_dist', 'right_dist', 'dx_goal', 'dy_goal']

                        chosen_center = centers_rule[action] if action < len(centers_rule) else float('nan')
                        chosen_feature_val = float(state_np[action]) if action < len(state_np) else float('nan')
                        if not np.isnan(chosen_center):
                            if chosen_center > 0.2:
                                spec_parts.append(f"{action_names[action]} is HIGH ({chosen_feature_val:.2f})")
                            elif chosen_center > 0.1:
                                spec_parts.append(f"{action_names[action]} is MEDIUM ({chosen_feature_val:.2f})")
                            else:
                                spec_parts.append(f"{action_names[action]} is LOW ({chosen_feature_val:.2f})")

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
                explanation_text = f"[Simplified Explanation] State: {state_cell}, Action: {['UP','DOWN','LEFT','RIGHT'][action]}. "
                explanation_text += f"Rule activation analysis failed: {str(e)}"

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
                explanation_text
            )

        except Exception as outer_e:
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
                    explanation_text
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
                    "[CRITICAL ERROR] select_action fatal"
                )

    def train(self, episodes=800, max_steps_per_episode=1000, log_dir='excel-results', save_model_path=None,
              visualize_each_episode=False, visualize_every=1):
        os.makedirs(log_dir, exist_ok=True)
        
        self.best_episode_logs = None
        self.best_episode_reward = -1e9
        self.best_episode_num = None
        self.best_episode_path = None

        ep_rewards = []
        ep_paths = []  

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            last_action = None
            ep_steps = 0
            ep_total_reward = 0.0

            states_buf = []
            actions_buf = []
            rewards_buf = []

            episode_logs = []
            episode_path = [state]  

            while not self.env.is_terminal(state) and ep_steps < max_steps_per_episode:
                state_np = self.state_from_cell(state)
                action, logp, value, probs, mask, per_feature_max, anfis_y, anfis_wbar, anfis_degrees, explanation_text = self.select_action(state_np, state, last_action)
                next_state, collided = self.env.apply_action(state, action)

                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided=collided)
                base_reward = sum(decomposed.values())
                soft_bonus = self.compute_soft_rule_bonus(np.array(per_feature_max), action)
                total_reward = base_reward + soft_bonus

                states_buf.append(state_np)
                actions_buf.append(action)
                rewards_buf.append(total_reward)
                episode_path.append(next_state)

                step_log = {
                    'episode': ep,
                    'step': ep_steps,
                    'state': str(state),
                    'action': int(action),
                    'total_reward_step': round(float(total_reward),4),
                    'next_state': str(next_state),
                    'explanation_anfis': explanation_text
                }
                episode_logs.append(step_log)

                ep_total_reward += total_reward
                state = next_state
                last_action = action
                ep_steps += 1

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
                    self.best_episode_path = episode_path.copy()
                ep_rewards.append(ep_total_reward)
                ep_paths.append(episode_path)
                continue

            returns = torch.tensor(returns, dtype=torch.float32, device=device)

            logits_list = []
            values_pred_list = []
            for s in states_buf:
                st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                logits, value_pred, _ = self.model(st)
                logits_list.append(logits)
                values_pred_list.append(value_pred)

            logits_batch = torch.cat(logits_list, dim=0)
            values_pred = torch.cat(values_pred_list, dim=0).squeeze(-1)

            actions_tensor = torch.tensor(actions_buf, dtype=torch.long, device=device)
            log_probs_all = F.log_softmax(logits_batch, dim=-1)
            selected_logps = log_probs_all[torch.arange(len(actions_buf), device=device), actions_tensor]

            advantages = returns - values_pred.detach()

            policy_loss = - (selected_logps * advantages).mean()
            value_loss = F.mse_loss(values_pred, returns) * self.value_coef

            probs_batch = F.softmax(logits_batch, dim=-1)
            entropy = -(probs_batch * F.log_softmax(logits_batch, dim=-1)).sum(dim=-1).mean()
            entropy_loss = - self.entropy_coef * entropy

            total_loss = policy_loss + value_loss + entropy_loss
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            if ep_total_reward > self.best_episode_reward:
                self.best_episode_reward = ep_total_reward
                self.best_episode_logs = episode_logs.copy()
                self.best_episode_num = ep
                self.best_episode_path = episode_path.copy()

            if ep == episodes:
                print(f"\nFINAL EPISODE {ep}/{episodes}:")
                print(f"  Total Reward: {ep_total_reward:.2f}")
                print(f"  Steps: {ep_steps}")
                print(f"  Policy Loss: {policy_loss.item():.4f}")
                print(f"  Value Loss: {value_loss.item():.4f}")
                print(f"  Reached Goal: {'YES' if self.env.is_terminal(state) else 'NO'}")
            else:
                #if ep % 50 == 0:
                print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps}")

            ep_rewards.append(ep_total_reward)
            ep_paths.append(episode_path)

        timestamp = int(time.time())
        if len(ep_rewards) > 0:
            rewards_df = pd.DataFrame({
                'episode': list(range(1, len(ep_rewards) + 1)),
                'reward': ep_rewards
            })
            rewards_csv = os.path.join(log_dir, f'episode_rewards_grid{self.env.grid_size}_{timestamp}.csv')
            rewards_df.to_csv(rewards_csv, index=False)
            print(f"\n[LOG] Episode rewards saved to {rewards_csv}")

        if self.best_episode_logs:
            best_log_file = os.path.join(log_dir, f"best_episode_log_grid{self.env.grid_size}_ep{self.best_episode_num}_{timestamp}.csv")
            df = pd.DataFrame(self.best_episode_logs)
            df.to_csv(best_log_file, index=False)
            print(f"\n[LOG] Best episode ({self.best_episode_num}) log saved to {best_log_file}")

        if save_model_path:
            torch.save(self.model.state_dict(), save_model_path)
            print(f"[MODEL] Saved model to {save_model_path}")

        return ep_rewards, ep_paths

# -------------------------------
# --------- EVALUATION ----------
# -------------------------------

class EvaluationSystem:
    """System to evaluate and compare all three methods"""
    
    def __init__(self, env, eval_episodes=100, max_steps_per_episode=200):
        self.env = env
        self.eval_episodes = eval_episodes
        self.max_steps_per_episode = max_steps_per_episode
        
    def evaluate_agent(self, agent, agent_name):
        """Evaluate a single agent and return metrics"""
        print(f"\nEvaluating {agent_name}...")
        
        success_rates = []
        steps_to_goal = []
        collision_rates = []
        episode_rewards = []
        paths = []
        
        for ep in range(self.eval_episodes):
            state = self.env.reset()
            last_action = None
            episode_reward = 0
            steps = 0
            collisions = 0
            path = [state]
            success = False
            
            while not self.env.is_terminal(state) and steps < self.max_steps_per_episode:
                # Select action based on agent type
                if isinstance(agent, NeuroSymbolicANFISAgent):
                    state_np = agent.state_from_cell(state)
                    action, _, _, _, _, _, _, _, _, _ = agent.select_action(state_np, state, last_action)
                elif isinstance(agent, RuleBasedFuzzyAgent):
                    action = agent.select_action(state)
                elif isinstance(agent, ANFISDirectAgent):
                    action = agent.select_action(state)
                else:
                    action = 0  # Default
                
                next_state, collided = self.env.apply_action(state, action)
                
                # Count collisions
                if collided:
                    collisions += 1
                
                # Compute reward
                decomposed = self.env.compute_decomposed_rewards(
                    state, action, next_state, last_action, collided
                )
                reward = sum(decomposed.values())
                
                episode_reward += reward
                steps += 1
                path.append(next_state)
                state = next_state
                last_action = action
                
                if self.env.is_terminal(state):
                    success = True
                    break
            
            # Record metrics for this episode
            success_rates.append(1 if success else 0)
            if success:
                steps_to_goal.append(steps)
            collision_rates.append(collisions / steps if steps > 0 else 0)
            episode_rewards.append(episode_reward)
            paths.append(path)
            
            if (ep + 1) % 20 == 0:
                print(f"  Episode {ep+1}/{self.eval_episodes}")
        
        # Compute aggregated metrics
        sr = np.mean(success_rates) * 100  # Success Rate in percentage
        asg = np.mean(steps_to_goal) if steps_to_goal else self.max_steps_per_episode
        cr = np.mean(collision_rates) * 100  # Collision Rate in percentage
        avg_reward = np.mean(episode_rewards)
        
        metrics = {
            'agent_name': agent_name,
            'success_rate': sr,
            'avg_steps_to_goal': asg,
            'collision_rate': cr,
            'avg_episode_reward': avg_reward,
            'paths': paths,
            'success_rates_list': success_rates,
            'steps_list': steps_to_goal,
            'collisions_list': collision_rates,
            'rewards_list': episode_rewards
        }
        
        print(f"  Results: SR={sr:.1f}%, ASG={asg:.1f}, CR={cr:.1f}%, Reward={avg_reward:.2f}")
        
        return metrics
    
    def simulate_rule_based_episodes(self, fuzzy_agent, episodes=1500, max_steps=1000):
        """Run many episodes for rule-based agent to get per-episode rewards and paths"""
        ep_rewards = []
        ep_paths = []
        best_episode_reward = -1e9
        best_episode_path = None
        
        for ep in range(episodes):
            state = self.env.reset()
            fuzzy_agent.reset()  # Reset agent state
            last_action = None
            episode_reward = 0.0
            steps = 0
            path = [state]
            
            while not self.env.is_terminal(state) and steps < max_steps:
                action = fuzzy_agent.select_action(state)
                next_state, collided = self.env.apply_action(state, action)
                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action, collided)
                reward = sum(decomposed.values())
                episode_reward += reward
                path.append(next_state)
                state = next_state
                last_action = action
                steps += 1
                if self.env.is_terminal(state):
                    break
            
            ep_rewards.append(episode_reward)
            ep_paths.append(path)
            
            # Track best episode
            if episode_reward > best_episode_reward:
                best_episode_reward = episode_reward
                best_episode_path = path.copy()
                
            if (ep + 1) % 500 == 0:
                print(f"  Rule-based simulated episodes: {ep+1}/{episodes}")
        
        return ep_rewards, ep_paths, best_episode_path

    def visualize_best_paths_training(self, all_best_paths, log_dir, timestamp):
        """Visualize best paths from training for all 3 methods"""
        n_methods = len(all_best_paths)
        if n_methods == 0:
            return
        
        # Tạo subplot
        fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 6))
        if n_methods == 1:
            axes = [axes]
        
        colors = ['red', 'green', 'blue']
        
        for idx, (method_name, path) in enumerate(all_best_paths):
            ax = axes[idx]
            grid = self.env.grid_size
            
            # Set up grid
            ax.set_xlim(-0.5, grid-0.5)
            ax.set_ylim(-0.5, grid-0.5)
            ax.set_xticks(np.arange(-0.5, grid-0.5, 1))
            ax.set_yticks(np.arange(-0.5, grid-0.5, 1))
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.grid(True, color='gray', linewidth=0.5, alpha=0.3)
            
            ax.set_xticklabels([])  
            ax.set_yticklabels([])
            
            # Draw blocked cells
            for (bx, by) in self.env.blocked_points:
                rect = Rectangle((by-0.5, bx-0.5), 1, 1, facecolor='k', alpha=0.8)
                ax.add_patch(rect)
            
            # Draw start and end
            sx, sy = self.env.start
            ex, ey = self.env.end
            ax.add_patch(Circle((sy, sx), 0.25, color='lime', zorder=5))
            ax.add_patch(Circle((ey, ex), 0.25, color='gold', zorder=5))
            
            # Set title
            ax.set_title(f"{method_name}")
            
            # Draw path if exists
            if path and len(path) > 1:
                ys = [p[1] for p in path]
                xs = [p[0] for p in path]
                ax.plot(ys, xs, marker='o', markersize=3, linewidth=2, 
                        color=colors[idx % len(colors)], zorder=6)
            else:
                ax.text(0.5, 0.5, "No path", transform=ax.transAxes, 
                        ha='center', va='center')
        
        plt.suptitle('Best Training Paths Comparison', fontsize=14, y=0.95)
        plt.tight_layout()
        out = os.path.join(log_dir, f'best_training_paths_comparison_{timestamp}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"Best training paths visualization saved to: {out}")
        plt.close()

    def visualize_convergence(self, rewards_dict, log_dir, timestamp, window=50):
        """Plot convergence (moving average of per-episode reward) for all methods on single figure"""
        plt.figure(figsize=(10,6))
        for name, rewards in rewards_dict.items():
            rewards = np.array(rewards, dtype=np.float32)
            if len(rewards) == 0:
                continue
            # moving average
            if len(rewards) >= window:
                cumsum = np.cumsum(np.insert(rewards, 0, 0))
                ma = (cumsum[window:] - cumsum[:-window]) / float(window)
                episodes = np.arange(window, len(rewards)+1)
                plt.plot(episodes, ma, label=name, linewidth=2)
            else:
                episodes = np.arange(1, len(rewards)+1)
                plt.plot(episodes, rewards, label=name, linewidth=2)
        plt.xlabel('Episode')
        plt.ylabel('Moving-average Reward')
        plt.title('Convergence of Episode Reward (All Methods)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        out = os.path.join(log_dir, f'convergence_all_methods_{timestamp}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved to: {out}")
        plt.close()
    
    def compare_all_methods(self, our_agent, our_agent_ep_rewards=None, our_agent_best_path=None, 
                           train_episodes=1500, save_results=True, log_dir='evaluation-results'):
        """Compare all three methods and generate visualizations"""
        os.makedirs(log_dir, exist_ok=True)
        
        # Create baseline agents
        fuzzy_agent = RuleBasedFuzzyAgent(self.env)
        anfis_agent = ANFISDirectAgent(self.env)
        
        # Train ANFIS-Direct agent for train_episodes and get per-episode rewards and best path
        print("\nTraining ANFIS-Direct baseline...")
        anfis_ep_rewards, anfis_best_path = anfis_agent.train(episodes=train_episodes, max_steps=100)
        
        # If our_agent_ep_rewards not provided, train our agent here
        if our_agent_ep_rewards is None:
            print("\nTraining our NSF-ANFIS agent (inside compare_all_methods)...")
            our_ep_rewards, our_paths = our_agent.train(episodes=train_episodes, max_steps_per_episode=1000, 
                                                        log_dir='excel-results', save_model_path=None)
            our_best_path = our_agent.best_episode_path
        else:
            our_ep_rewards = our_agent_ep_rewards
            our_best_path = our_agent_best_path
        
        # Simulate rule-based agent for train_episodes to obtain its per-episode rewards and best path
        print("\nSimulating Rule-Based agent for reward curve...")
        fuzzy_ep_rewards, fuzzy_paths, fuzzy_best_path = self.simulate_rule_based_episodes(
            fuzzy_agent, episodes=train_episodes, max_steps=1000
        )
        
        # Evaluate all agents (for metrics)
        agents = [
            (our_agent, our_agent.name),
            (fuzzy_agent, fuzzy_agent.name),
            (anfis_agent, anfis_agent.name)
        ]
        
        all_metrics = []
        for agent, name in agents:
            metrics = self.evaluate_agent(agent, name)
            all_metrics.append(metrics)
        
        # Save convergence plot (moving-average) combining the three reward streams
        rewards_dict = {
            our_agent.name: our_ep_rewards,
            fuzzy_agent.name: fuzzy_ep_rewards,
            anfis_agent.name: anfis_ep_rewards
        }
        
        timestamp = int(time.time())
        
        # Visualize convergence
        self.visualize_convergence(rewards_dict, log_dir, timestamp, window=50)
        
        # Visualize best paths from TRAINING (not evaluation)
        all_best_paths = [
            (our_agent.name, our_best_path),
            (fuzzy_agent.name, fuzzy_best_path),
            (anfis_agent.name, anfis_best_path)
        ]
        self.visualize_best_paths_training(all_best_paths, log_dir, timestamp)
        
        # Generate comparison report & plots as before
        self.generate_comparison_report(all_metrics, log_dir)
        self.visualize_comparison(all_metrics, log_dir)
        
        return all_metrics
    
    def generate_comparison_report(self, all_metrics, log_dir):
        """Generate text report comparing all methods"""
        timestamp = int(time.time())
        report_path = os.path.join(log_dir, f'comparison_report_{timestamp}.txt')
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("COMPARISON REPORT - MAZE NAVIGATION METHODS\n")
            f.write("="*60 + "\n\n")
            
            for metrics in all_metrics:
                f.write(f"Method: {metrics['agent_name']}\n")
                f.write(f"  Success Rate: {metrics['success_rate']:.2f}%\n")
                f.write(f"  Average Steps to Goal: {metrics['avg_steps_to_goal']:.2f}\n")
                f.write(f"  Collision Rate: {metrics['collision_rate']:.2f}%\n")
                f.write(f"  Average Episode Reward: {metrics['avg_episode_reward']:.2f}\n")
                f.write("-"*40 + "\n")
            
            # Determine best method
            best_method = max(all_metrics, key=lambda x: x['success_rate'])
            f.write(f"\nBEST METHOD: {best_method['agent_name']}\n")
            f.write(f"Success Rate: {best_method['success_rate']:.2f}%\n")
        
        print(f"Comparison report saved to: {report_path}")
        
        # Also save metrics as CSV
        metrics_df = pd.DataFrame([
            {
                'Method': m['agent_name'],
                'Success_Rate_%': m['success_rate'],
                'Avg_Steps_to_Goal': m['avg_steps_to_goal'],
                'Collision_Rate_%': m['collision_rate'],
                'Avg_Episode_Reward': m['avg_episode_reward']
            }
            for m in all_metrics
        ])
        csv_path = os.path.join(log_dir, f'comparison_metrics_{timestamp}.csv')
        metrics_df.to_csv(csv_path, index=False)
        print(f"Metrics CSV saved to: {csv_path}")

        # ===== THÊM PHẦN NÀY: LOG CHI TIẾT TỪNG EPISODE =====
        # Save detailed per-episode metrics as a separate Excel file with multiple sheets
        excel_path = os.path.join(log_dir, f'comparison_detailed_episodes_{timestamp}.xlsx')
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            for metrics in all_metrics:
                method_name = metrics['agent_name']
                
                # Tạo DataFrame cho từng phương pháp với chi tiết từng episode
                episode_data = []
                episodes_count = len(metrics['success_rates_list'])
                
                for ep in range(episodes_count):
                    episode_data.append({
                        'Episode': ep + 1,
                        'Success': int(metrics['success_rates_list'][ep]),
                        'Steps_to_Goal': metrics['steps_list'][ep] if ep < len(metrics['steps_list']) else None,
                        'Collision_Rate': round(metrics['collisions_list'][ep] * 100, 2) if ep < len(metrics['collisions_list']) else None,
                        'Episode_Reward': round(metrics['rewards_list'][ep], 2) if ep < len(metrics['rewards_list']) else None
                    })
                
                df_episodes = pd.DataFrame(episode_data)
                
                # Ghi vào sheet riêng cho từng phương pháp
                # Giới hạn tên sheet không quá 31 ký tự (giới hạn của Excel)
                sheet_name = method_name[:31]
                df_episodes.to_excel(writer, sheet_name=sheet_name, index=False)
                
            # Thêm sheet tổng hợp thống kê
            summary_stats = []
            for metrics in all_metrics:
                method_name = metrics['agent_name']
                success_list = metrics['success_rates_list']
                steps_list = metrics['steps_list']
                collision_list = metrics['collisions_list']
                reward_list = metrics['rewards_list']
                
                summary_stats.append({
                    'Method': method_name,
                    'Avg_Success_Rate': round(np.mean(success_list) * 100, 2),
                    'Std_Success_Rate': round(np.std(success_list) * 100, 2),
                    'Avg_Steps_When_Success': round(np.mean(steps_list) if steps_list else 0, 2),
                    'Std_Steps_When_Success': round(np.std(steps_list) if steps_list else 0, 2),
                    'Avg_Collision_Rate': round(np.mean(collision_list) * 100, 2),
                    'Std_Collision_Rate': round(np.std(collision_list) * 100, 2),
                    'Avg_Reward': round(np.mean(reward_list), 2),
                    'Std_Reward': round(np.std(reward_list), 2),
                    'Min_Reward': round(np.min(reward_list), 2),
                    'Max_Reward': round(np.max(reward_list), 2)
                })
            
            df_summary = pd.DataFrame(summary_stats)
            df_summary.to_excel(writer, sheet_name='Summary_Statistics', index=False)
            
            # Thêm sheet so sánh trực quan (pivot table-like)
            comparison_pivot = []
            for i in range(episodes_count):
                row = {'Episode': i + 1}
                for metrics in all_metrics:
                    method_name = metrics['agent_name']
                    if i < len(metrics['success_rates_list']):
                        row[f"{method_name}_Success"] = int(metrics['success_rates_list'][i])
                        if i < len(metrics['steps_list']) and metrics['steps_list'][i] is not None:
                            row[f"{method_name}_Steps"] = metrics['steps_list'][i]
                        if i < len(metrics['collisions_list']):
                            row[f"{method_name}_CollisionRate"] = round(metrics['collisions_list'][i] * 100, 2)
                comparison_pivot.append(row)
            
            df_comparison = pd.DataFrame(comparison_pivot)
            df_comparison.to_excel(writer, sheet_name='Side_by_Side_Comparison', index=False)
        
        print(f"Detailed per-episode Excel file saved to: {excel_path}")
        print(f"  - Each method has its own sheet with episode-by-episode details")
        print(f"  - Summary statistics sheet included")
        print(f"  - Side-by-side comparison sheet for easy visualization")
        # ===== KẾT THÚC PHẦN THÊM ====
    
    def visualize_comparison(self, all_metrics, log_dir):
        """Create comparison visualizations"""
        timestamp = int(time.time())
        
        # 1. Bar chart comparison
        plt.figure(figsize=(12, 8))
        
        metrics_names = ['Success Rate (%)', 'Avg Steps to Goal', 'Collision Rate (%)', 'Avg Episode Reward']
        agent_names = [m['agent_name'] for m in all_metrics]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Success Rate
        axes[0, 0].bar(agent_names, [m['success_rate'] for m in all_metrics], color=['blue', 'green', 'orange'])
        axes[0, 0].set_title('Success Rate (%)')
        axes[0, 0].set_ylabel('Percentage')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Avg Steps to Goal
        axes[0, 1].bar(agent_names, [m['avg_steps_to_goal'] for m in all_metrics], color=['blue', 'green', 'orange'])
        axes[0, 1].set_title('Average Steps to Goal')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Collision Rate
        axes[1, 0].bar(agent_names, [m['collision_rate'] for m in all_metrics], color=['blue', 'green', 'orange'])
        axes[1, 0].set_title('Collision Rate (%)')
        axes[1, 0].set_ylabel('Percentage')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Avg Episode Reward
        axes[1, 1].bar(agent_names, [m['avg_episode_reward'] for m in all_metrics], color=['blue', 'green', 'orange'])
        axes[1, 1].set_title('Average Episode Reward')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Method Comparison Metrics', fontsize=16, y=1.02)
        plt.tight_layout()
        bar_chart_path = os.path.join(log_dir, f'comparison_bar_chart_{timestamp}.png')
        plt.savefig(bar_chart_path, dpi=150, bbox_inches='tight')
        print(f"Bar chart saved to: {bar_chart_path}")
        plt.close()
        
        # 2. Success rate over episodes (if available)
        plt.figure(figsize=(10, 6))
        for metrics in all_metrics:
            if 'success_rates_list' in metrics and len(metrics['success_rates_list']) > 0:
                episodes = range(1, len(metrics['success_rates_list']) + 1)
                plt.plot(episodes, metrics['success_rates_list'], label=metrics['agent_name'], linewidth=2)
        
        plt.xlabel('Episode')
        plt.ylabel('Success (1) / Failure (0)')
        plt.title('Success Rate Over Episodes')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        success_plot_path = os.path.join(log_dir, f'success_rate_over_episodes_{timestamp}.png')
        plt.savefig(success_plot_path, dpi=150, bbox_inches='tight')
        print(f"Success rate plot saved to: {success_plot_path}")
        plt.close()
        
        # 3. Steps distribution
        plt.figure(figsize=(10, 6))
        steps_data = []
        labels = []
        for metrics in all_metrics:
            if 'steps_list' in metrics and len(metrics['steps_list']) > 0:
                steps_data.append(metrics['steps_list'])
                labels.append(metrics['agent_name'])
        
        if steps_data:
            plt.boxplot(steps_data, labels=labels)
            plt.ylabel('Steps to Goal')
            plt.title('Distribution of Steps to Goal')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            steps_plot_path = os.path.join(log_dir, f'steps_distribution_{timestamp}.png')
            plt.savefig(steps_plot_path, dpi=150, bbox_inches='tight')
            print(f"Steps distribution plot saved to: {steps_plot_path}")
            plt.close()

    def create_radar_chart(self, all_metrics, log_dir, timestamp):
        """Create radar chart for comparison"""
        # Normalize metrics for radar chart
        metrics_to_plot = ['success_rate', 'avg_episode_reward']
        # Inverse metrics (lower is better)
        inverse_metrics = ['avg_steps_to_goal', 'collision_rate']
        
        agent_names = [m['agent_name'] for m in all_metrics]
        
        # Prepare data
        categories = ['Success Rate', 'Episode Reward', 'Steps to Goal', 'Collision Rate']
        N = len(categories)
        
        # Normalize data to 0-1 scale
        normalized_data = []
        for metrics in all_metrics:
            # For success rate and reward (higher is better)
            sr_norm = metrics['success_rate'] / 100.0
            reward_norm = (metrics['avg_episode_reward'] + 50) / 100.0  # Assuming reward range -50 to 50
            
            # For steps and collision (lower is better, so invert)
            steps_norm = 1.0 - min(metrics['avg_steps_to_goal'] / 200.0, 1.0)
            collision_norm = 1.0 - (metrics['collision_rate'] / 100.0)
            
            normalized_data.append([sr_norm, reward_norm, steps_norm, collision_norm])
        
        # Create radar chart
        angles = [n / float(N) * 2 * math.pi for n in range(N)]
        angles += angles[:1]  # Close the circle
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        colors = ['blue', 'green', 'orange']
        for idx, (data, name, color) in enumerate(zip(normalized_data, agent_names, colors)):
            values = data + data[:1]
            ax.plot(angles, values, linewidth=2, label=name, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Radar Chart Comparison (Normalized)', size=16, y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.tight_layout()
        
        radar_path = os.path.join(log_dir, f'radar_chart_comparison_{timestamp}.png')
        plt.savefig(radar_path, dpi=150, bbox_inches='tight')
        print(f"Radar chart saved to: {radar_path}")
        plt.close()
    
    def create_side_by_side_comparison(self, all_metrics, log_dir, timestamp):
        """Create side-by-side comparison of paths"""
        # Create one example path for each method
        fig, axes = plt.subplots(1, len(all_metrics), figsize=(5*len(all_metrics), 5))
        if len(all_metrics) == 1:
            axes = [axes]
        
        for idx, metrics in enumerate(all_metrics):
            ax = axes[idx]
            grid = self.env.grid_size
            
            # Set up grid
            ax.set_xlim(-0.5, grid-0.5)
            ax.set_ylim(-0.5, grid-0.5)
            ax.set_xticks(range(grid))
            ax.set_yticks(range(grid))
            ax.invert_yaxis()
            ax.grid(True, color='gray', linewidth=0.5, alpha=0.3)
            ax.set_title(f"{metrics['agent_name']}\nSR: {metrics['success_rate']:.1f}%")
            
            # Draw blocked cells
            for (bx, by) in self.env.blocked_points:
                rect = Rectangle((by-0.5, bx-0.5), 1, 1, facecolor='black', alpha=0.8)
                ax.add_patch(rect)
            
            # Draw start and end
            sx, sy = self.env.start
            ex, ey = self.env.end
            ax.add_patch(Circle((sy, sx), 0.25, color='lime', zorder=5))
            ax.add_patch(Circle((ey, ex), 0.25, color='gold', zorder=5))
            
            # Draw a sample path (first successful if available)
            if metrics['paths']:
                for path in metrics['paths'][:1]:  # Just show first path
                    if len(path) > 1:
                        ys = [p[1] for p in path]
                        xs = [p[0] for p in path]
                        ax.plot(ys, xs, marker='o', markersize=3, linewidth=2, color='red', zorder=6)
        
        plt.suptitle('Path Comparison', fontsize=16, y=0.95)
        plt.tight_layout()
        comparison_path = os.path.join(log_dir, f'side_by_side_comparison_{timestamp}.png')
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        print(f"Side-by-side comparison saved to: {comparison_path}")
        plt.close()

# -------------------------------
# ---------  Main ---------------
# -------------------------------

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python nsfpn_anfis_maze_full.py <maze_file> [--evaluate] [--visualize]")
        sys.exit(1)
    
    maze_file = sys.argv[1]
    episodes = 1500
    if len(sys.argv) > 2 and not sys.argv[2].startswith('-'):
        try:
            episodes = int(sys.argv[2])
        except Exception:
            episodes = 1500
    
    # Parse flags
    evaluate_flag = ('--evaluate' in sys.argv) or ('-e' in sys.argv)
    visualize_flag = ('--visualize' in sys.argv) or ('-v' in sys.argv)
    
    grid_size = 10
    
    if not os.path.exists(maze_file):
        print(f"Maze file {maze_file} not found. Generating one automatically.")
        generate_maze(grid_size, maze_file)
    
    env = RewardPathFinder(grid_size, maze_file)
    if not is_path_available(env.start, env.end, env.blocked_points, grid_size):
        print("Maze unsolvable.")
        sys.exit(1)
    
    # Create our agent
    agent = NeuroSymbolicANFISAgent(env,
                                    lr=1e-3,
                                    gamma=0.99,
                                    anfis_rules=12,
                                    anfis_outputs=8,
                                    very_near_threshold=0.7,
                                    entropy_coef=1.0)
    
    if evaluate_flag:
        print("\n" + "="*60)
        print("STARTING COMPREHENSIVE EVALUATION")
        print("="*60)
        
        # First train our agent (capture episode rewards and best path)
        print("\n1. Training our NSF-ANFIS agent...")
        start_time = time.time()
        our_ep_rewards, our_paths = agent.train(episodes=episodes, max_steps_per_episode=1000, 
                   log_dir='excel-results', save_model_path=f'nsfpn_anfis_model_grid{grid_size}.pt',
                   visualize_each_episode=visualize_flag, visualize_every=10)
        end_time = time.time()
        print(f"Training completed in {end_time - start_time:.2f}s")
        
        # Get best path from training
        our_best_path = agent.best_episode_path
        
        # Then run comprehensive evaluation + comparison
        print("\n2. Running comparative evaluation with baselines...")
        evaluator = EvaluationSystem(env, eval_episodes=100, max_steps_per_episode=200)
        
        all_metrics = evaluator.compare_all_methods(
            agent, 
            our_agent_ep_rewards=our_ep_rewards, 
            our_agent_best_path=our_best_path,
            train_episodes=episodes, 
            save_results=True, 
            log_dir='evaluation-results'
        )
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETE")
        print("="*60)
        print("Results saved to 'evaluation-results/' directory")
        print("Check the following files:")
        print("  - convergence_all_methods_*.png (convergence plots)")
        print("  - best_training_paths_comparison_*.png (best training paths)")
        print("  - comparison_report_*.txt")
        print("  - comparison_metrics_*.csv")
        print("  - comparison_bar_chart_*.png")
        print("  - radar_chart_comparison_*.png")
        print("  - success_rate_over_episodes_*.png")
        print("  - steps_distribution_*.png")
        print("  - side_by_side_comparison_*.png")
        print("="*60)
    else:
        # Just train without evaluation (original behavior)
        start_time = time.time()
        ep_rewards, ep_paths = agent.train(episodes=episodes, max_steps_per_episode=1000, 
                   log_dir='excel-results', save_model_path=f'nsfpn_anfis_model_grid{grid_size}.pt',
                   visualize_each_episode=visualize_flag, visualize_every=10)
        end_time = time.time()
        print(f"Done. Training time: {end_time - start_time:.2f}s. Check excel-results/ for logs.")