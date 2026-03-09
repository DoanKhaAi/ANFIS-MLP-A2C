# file: nsfpn_drQ_maze.py
# Yêu cầu: Python 3.8+, pip install torch pandas openpyxl matplotlib
# Mục đích: chuyển RewardPathFinder sang dùng Neuro-Symbolic Fuzzy Policy Network (NSFPN)
# (Agent học policy+value; fuzzy layer learnable; symbolc hard/soft rules; logging chi tiết)

import os
import sys
import time
import random
import math
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# -------------------------------
# ------------ ENV --------------
# -------------------------------
# Môi trường được giữ gần như nguyên bản từ code bạn gửi.
# Chỉ giữ các hàm cần thiết: load_maze, take_action, compute_decomposed_rewards, is_terminal, etc.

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

        # Mở đường chéo
        for i in range(grid_size):
            maze[i][i] = '.'

        # Mở đường ngang ở giữa
        mid = grid_size // 2
        for j in range(grid_size):
            maze[mid][j] = '.'

        blocked = [(i, j) for i in range(grid_size) for j in range(grid_size) if maze[i][j] == '#']
        if is_path_available((0, 0), (grid_size - 1, grid_size - 1), blocked, grid_size):
            break

    with open(filename, 'w') as f:
        for row in maze:
            f.write(' '.join(row) + '\n')
    print(f"Maze {grid_size}x{grid_size} saved to {filename}")

class RewardPathFinder:
    """
    Giữ nguyên logic reward decomposition và môi trường.
    Sử dụng bởi NSFPN agent (agent gọi compute_decomposed_rewards để lấy base reward components).
    """
    def __init__(self, grid_size, maze_file):
        self.grid_size = grid_size
        self.start = (0, 0)
        self.end = (grid_size - 1, grid_size - 1)
        self.blocked_points = self.load_maze(maze_file)

        # reward components labels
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

    def get_actions(self, state):
        actions = []
        for action in range(4):
            next_state = self.take_action(state, action)
            if 0 <= next_state[0] < self.grid_size and 0 <= next_state[1] < self.grid_size:
                actions.append(action)
        return actions

    def take_action(self, state, action):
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

    def compute_decomposed_rewards(self, state, action, next_state, last_action):
        """
        Trả về dict các phần thưởng tức thời theo các thành phần:
         - turn: phạt quay đầu
         - goal: reward đến đích
         - blocked: phạt khi tiếp xúc điểm chặn
         - safe: thưởng khi đi an toàn liên tiếp
        (Giữ nguyên logic như code ban đầu)
        """
        rewards = {c: 0 for c in self.reward_components}
        if last_action is not None and (
            (action == 0 and last_action == 1) or (action == 1 and last_action == 0) or
            (action == 2 and last_action == 3) or (action == 3 and last_action == 2)):
            rewards['turn'] = -1
        if self.is_terminal(next_state):
            rewards['goal'] = 30
        if next_state in self.blocked_points:
            rewards['blocked'] = -1
            self.consecutive_safe_actions = 0
        else:
            # kiểm tra chung quanh cho nguy cơ blocked trong tương lai
            for a in range(4):
                future_state = self.take_action(next_state, a)
                if (0 <= future_state[0] < self.grid_size and 0 <= future_state[1] < self.grid_size and
                    future_state in self.blocked_points):
                    rewards['blocked'] = -0.5
                    break
            self.consecutive_safe_actions += 1
            if self.consecutive_safe_actions == 2:
                rewards['safe'] = 2
                self.consecutive_safe_actions = 0
        return rewards

# -------------------------------
# -------- NSFPN AGENT ----------
# -------------------------------
# Mô tả: fuzzy layer (learnable Gaussian MF), MLP policy+value, symbolic rules (hard mask + soft shaping).
# Agent sẽ lưu log chi tiết mỗi bước và xuất Excel/CSV ở cuối mỗi tập huấn luyện (episode cuối).

device = torch.device("cpu")  # set "cuda" nếu bạn có GPU và cài torch với cuda

class FuzzyLayer(nn.Module):
    """
    Fuzzy layer: mỗi feature có n_mfs Gaussian membership functions (MF) với center & log_sigma learnable.
    Input: tensor shape (batch, n_features), giá trị normalized trong [0,1].
    Output: flatten membership degrees shape (batch, n_features * n_mfs)
    """
    def __init__(self, n_features, n_mfs=3):
        super().__init__()
        self.n_features = n_features
        self.n_mfs = n_mfs
        # Khởi tạo centers trải đều từ 0..1 cho mỗi feature
        centers = torch.linspace(0.0, 1.0, steps=n_mfs).unsqueeze(0).repeat(n_features, 1)
        self.centers = nn.Parameter(centers)  # shape (n_features, n_mfs)
        # Khởi tạo sigma log nhỏ (=> sigma ~ 0.37)
        self.log_sigmas = nn.Parameter(torch.full((n_features, n_mfs), math.log(0.3)))

    def forward(self, x):
        # x: (batch, n_features)
        b = x.unsqueeze(-1)  # (batch, n_features, 1)
        c = self.centers.unsqueeze(0)  # (1, n_features, n_mfs)
        s = torch.exp(self.log_sigmas).unsqueeze(0)  # (1, n_features, n_mfs)
        m = torch.exp(-0.5 * ((b - c) / (s + 1e-8)) ** 2)  # gaussian membership
        return m.view(x.size(0), -1)  # flatten (batch, n_features*n_mfs)

class NSFPNPolicy(nn.Module):
    """
    Mạng policy + value sử dụng đầu vào là membership degrees (từ FuzzyLayer) có thể kèm features thô.
    Trả về logits (policy) và value scalar.
    """
    def __init__(self, n_state_features, n_mfs_per_feature=3, hidden_sizes=(128,64), n_actions=4):
        super().__init__()
        self.fuzzy = FuzzyLayer(n_state_features, n_mfs_per_feature)
        fuzzy_out = n_state_features * n_mfs_per_feature
        self.mlp = nn.Sequential(
            nn.Linear(fuzzy_out, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU()
        )
        self.policy_head = nn.Linear(hidden_sizes[1], n_actions)
        self.value_head = nn.Linear(hidden_sizes[1], 1)

    def forward(self, x_state):
        """
        x_state: torch tensor shape (batch, n_state_features) normalized to [0,1]
        returns: logits (batch, n_actions), value (batch,)
        """
        fuzzy_feats = self.fuzzy(x_state)
        h = self.mlp(fuzzy_feats)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

class NeuroSymbolicAgent:
    """
    Wrapper agent: giao tiếp với RewardPathFinder env (môi trường), huấn luyện actor-critic,
    áp dụng luật symbolic (hard + soft), lưu log chi tiết.
    """
    def __init__(self, env: RewardPathFinder,
                 lr=1e-3, gamma=0.99, n_mfs=3,
                 very_near_threshold=0.7,
                 entropy_coef=0.01, value_coef=0.5):
        self.env = env
        # state features: front, left, right, back, goal_dx, goal_dy -> 6 features
        self.n_state_features = 6
        self.n_actions = 4
        self.model = NSFPNPolicy(self.n_state_features, n_mfs_per_feature=n_mfs, n_actions=self.n_actions).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.very_near_threshold = very_near_threshold  # threshold fuzzy để kích hoạt hard rule
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        # Logging structures
        self.step_logs = []  # list of dict for per-step logging
        self.episode_summaries = []  # per-episode summary

    # -----------------------
    # State extractor (deterministic)
    # -----------------------
    def state_from_cell(self, cell):
        """
        Trích xuất 6 feature cho trạng thái: khoảng cách trống theo 4 hướng (normalized), vector hướng tới goal (dx,dy normalized)
        Lưu ý: khoảng cách đo bằng số ô liên tiếp không bị blocked tới edge hoặc obstacle.
        """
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
            return steps / (grid - 1)  # normalize

        front = dist_in_dir(cell, -1, 0)  # up
        back = dist_in_dir(cell, 1, 0)    # down
        left = dist_in_dir(cell, 0, -1)
        right = dist_in_dir(cell, 0, 1)
        dx = (gx - x) / max(1, grid - 1)
        dy = (gy - y) / max(1, grid - 1)
        return np.array([front, left, right, back, dx, dy], dtype=np.float32)

    # -----------------------
    # Symbolic checks: hard mask & soft shaping
    # -----------------------
    def get_membership_degrees(self, state_np):
        """
        Sử dụng fuzzy layer nội bộ để tính membership degrees cho mỗi feature.
        Trả về numpy array shape (n_features, n_mfs).
        """
        self.model.eval()
        with torch.no_grad():
            st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1, n_features)
            m = self.model.fuzzy(st).cpu().numpy().reshape(self.n_state_features, -1)  # (n_features, n_mfs)
        return m  # numpy array

    def compute_hard_mask(self, membership_degrees):
        """
        Nếu bất kỳ MF front có degree > threshold => đánh dấu hard rule: cấm move up (action 0).
        Bạn có thể mở rộng luật khác ở đây.
        Trả về mask boolean length n_actions: True = masked/forbidden
        """
        mask = np.zeros(self.n_actions, dtype=bool)
        front_mfs = membership_degrees[0]  # front feature group (n_mfs,)
        if front_mfs.max() > self.very_near_threshold:
            mask[0] = True  # cấm đi 'up' (move forward hướng up)
        return mask

    def compute_soft_rule_bonus(self, membership_degrees, action):
        """
        Một ví dụ soft rule: nếu left is near (degree lớn) và action == right thì khuyến khích (bonus).
        Trả về số thực (positive => bonus, negative => penalty).
        """
        bonus = 0.0
        # index 1 = left, 2 = right
        left_degree = membership_degrees[1].max()
        right_degree = membership_degrees[2].max()
        # nếu left near (degree cao) và agent quay phải => thưởng
        if left_degree > 0.6 and action == 3:
            bonus += 0.5 * left_degree
        # nếu right near và action == left => thưởng
        if right_degree > 0.6 and action == 2:
            bonus += 0.5 * right_degree
        return bonus

    # -----------------------
    # Policy selection
    # -----------------------
    def select_action(self, state_np):
        """
        Tính logits/value từ mạng, áp mask từ hard rules, tính softmax (probs) và sample action.
        Trả về: action (int), log_prob, value (float), probs (numpy)
        """
        st = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        self.model.train()  # cho dropout/BN nếu có (ở đây không)
        logits, value = self.model(st)
        logits = logits.squeeze(0)  # (n_actions,)
        value = value.item()
        # fuzzy degrees & hard mask
        m_degrees = self.get_membership_degrees(state_np)  # (n_features, n_mfs)
        mask = self.compute_hard_mask(m_degrees)
        logits_np = logits.detach().cpu().numpy()
        # apply mask by setting very negative logits
        for a in range(self.n_actions):
            if mask[a]:
                logits_np[a] = -1e9
        # convert back to torch for stable softmax
        logits = torch.tensor(logits_np, dtype=torch.float32, device=device)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample().item()
        logp = dist.log_prob(torch.tensor(action, device=device)).item()
        return action, logp, value, probs.detach().cpu().numpy(), mask, m_degrees

    # -----------------------
    # Training loop (simple A2C-style episodic update)
    # -----------------------
    def train(self, episodes=1000, max_steps_per_episode=500, log_dir='excel-results', log_last_episode=True, save_model_path=None):
        os.makedirs(log_dir, exist_ok=True)
        self.step_logs = []
        self.episode_summaries = []

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            done = False
            last_action = None
            ep_steps = 0
            ep_total_reward = 0.0

            # buffers for episode
            states_buf = []
            actions_buf = []
            logps_buf = []
            rewards_buf = []
            values_buf = []
            masks_buf = []
            mems_buf = []  # membership degrees per step
            decomposed_buf = []  # decomposed reward dicts per step

            while not self.env.is_terminal(state) and ep_steps < max_steps_per_episode:
                state_np = self.state_from_cell(state)
                action, logp, value, probs, mask, m_degrees = self.select_action(state_np)
                next_state = self.env.take_action(state, action)

                # base decomposed rewards
                decomposed = self.env.compute_decomposed_rewards(state, action, next_state, last_action)
                base_reward = sum(decomposed.values())

                # soft rule shaping (ví dụ)
                soft_bonus = self.compute_soft_rule_bonus(m_degrees, action)

                # total reward for step
                total_reward = base_reward + soft_bonus

                # Save step info
                states_buf.append(state_np)
                actions_buf.append(action)
                logps_buf.append(logp)
                rewards_buf.append(total_reward)
                values_buf.append(value)
                masks_buf.append(mask)
                mems_buf.append(m_degrees.copy())
                decomposed_buf.append(decomposed.copy())

                # Logging per-step (sau khi có next_state so dễ đọc)
                step_log = {
                    'episode': ep,
                    'step': ep_steps,
                    'state': str(state),
                    'action': int(action),
                    'probs': probs.tolist(),
                    'mask': mask.tolist(),
                    'membership_flat': m_degrees.flatten().round(3).tolist(),
                    'decomposed_turn': decomposed['turn'],
                    'decomposed_goal': decomposed['goal'],
                    'decomposed_blocked': decomposed['blocked'],
                    'decomposed_safe': decomposed['safe'],
                    'soft_bonus': round(float(soft_bonus), 3),
                    'total_reward_step': round(float(total_reward), 3),
                    'next_state': str(next_state)
                }
                self.step_logs.append(step_log)

                ep_total_reward += total_reward
                state = next_state
                last_action = action
                ep_steps += 1

            # End of episode: compute returns & advantages, update policy (A2C style)
            returns = []
            R = 0.0
            for r in reversed(rewards_buf):
                R = r + self.gamma * R
                returns.insert(0, R)
            returns = torch.tensor(returns, dtype=torch.float32, device=device)
            values = torch.tensor(values_buf, dtype=torch.float32, device=device)
            logps = torch.tensor(logps_buf, dtype=torch.float32, device=device)

            advantages = returns - values

            # Loss: policy loss (actor) + value loss + entropy (approx from stored logps)
            policy_loss = -(logps * advantages.detach()).mean()
            value_loss = advantages.pow(2).mean() * self.value_coef
            # entropy bonus approximate: encourage exploration via probs from last step (simple)
            # We'll compute entropy per state by calling model once per saved state (costly but fine for small grids)
            entropies = []
            for s in states_buf:
                st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _ = self.model(st)
                probs = F.softmax(logits, dim=-1)
                ent = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
                entropies.append(ent)
            entropy = torch.stack(entropies).mean()
            entropy_loss = - self.entropy_coef * entropy

            total_loss = policy_loss + value_loss + entropy_loss

            # Backprop
            self.optimizer.zero_grad()
            total_loss.backward()
            # gradient clipping to stabilize
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Save episode summary
            summary = {
                'episode': ep,
                'total_reward': round(ep_total_reward, 3),
                'steps': ep_steps,
                'policy_loss': float(policy_loss.item()),
                'value_loss': float(value_loss.item()),
                'entropy': float(entropy.item())
            }
            self.episode_summaries.append(summary)

            print(f"Episode {ep}/{episodes} | Reward {ep_total_reward:.2f} | Steps {ep_steps} | PolicyLoss {policy_loss.item():.4f} | ValueLoss {value_loss.item():.4f}")

        # Sau khi hết episodes: lưu log ra files
        timestamp = int(time.time())
        step_log_file = os.path.join(log_dir, f"step_logs_grid{self.env.grid_size}_{timestamp}.csv")
        ep_log_file = os.path.join(log_dir, f"episode_summary_grid{self.env.grid_size}_{timestamp}.xlsx")

        # Save step logs as CSV
        df_steps = pd.DataFrame(self.step_logs)
        df_steps.to_csv(step_log_file, index=False)
        print(f"[LOG] Step-level logs saved to {step_log_file}")

        # Save episode summary + optionally per-step sheets in Excel
        with pd.ExcelWriter(ep_log_file, engine='openpyxl') as writer:
            pd.DataFrame(self.episode_summaries).to_excel(writer, sheet_name='episodes', index=False)
            # Also write aggregated Q-style for analysis (we don't have Q-table but can write average reward per cell)
            pd.DataFrame(self.step_logs).to_excel(writer, sheet_name='step_logs', index=False)
        print(f"[LOG] Episode summary and step logs saved to {ep_log_file}")

        # Optional: save model checkpoint
        if save_model_path:
            torch.save(self.model.state_dict(), save_model_path)
            print(f"[MODEL] Saved model to {save_model_path}")

    # -----------------------
    # helper visualize functions (reuse from your original file idea)
    # -----------------------
    def visualize_policy_arrows(self, save_path=None):
        """
        Giới thiệu: in ra policy arrow grid dựa trên greedy selection from current policy.
        """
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
                        logits, _ = self.model(torch.tensor(st, dtype=torch.float32).unsqueeze(0))
                        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                        best = int(np.argmax(probs))
                    policy_grid[i, j] = arrow_map[best]
        print("\nPolicy grid (greedy):")
        for row in policy_grid:
            print(' '.join(row))

# -------------------------------
# ---------- MAIN ---------------
# -------------------------------
if __name__ == "__main__":
    # Ví dụ chạy: python nsfpn_drQ_maze.py maze10.txt
    if len(sys.argv) < 2:
        print("Usage: python nsfpn_drQ_maze.py <maze_file> [episodes]")
        sys.exit(1)

    maze_file = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    grid_size = 10  # adjust theo file maze
    # Nếu file maze không tồn tại, bạn có thể tạo bằng generate_maze(grid_size, maze_file)
    if not os.path.exists(maze_file):
        print(f"Maze file {maze_file} not found. Generating random maze and saving to file.")
        generate_maze(grid_size, maze_file)

    env = RewardPathFinder(grid_size, maze_file)

    if not is_path_available(env.start, env.end, env.blocked_points, grid_size):
        print("Maze unsolvable: no path from start to end.")
        sys.exit(1)

    agent = NeuroSymbolicAgent(env,
                               lr=1e-3,
                               gamma=0.99,
                               n_mfs=3,
                               very_near_threshold=0.7,
                               entropy_coef=0.01)

    # Train (agent sẽ save logs to excel-results/)
    agent.train(episodes=episodes, max_steps_per_episode=1000, log_dir='excel-results', log_last_episode=True, save_model_path=f"nsfpn_model_grid{grid_size}.pt")

    # Sau training in policy và plot
    agent.visualize_policy_arrows()
    print("Done. Check excel-results/ for logs (step-level csv and episode xlsx).")
