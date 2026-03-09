#!/usr/bin/env python3
"""
Test trained ANFIS maze solver on new mazes.
Usage: python test_trained_model.py --model nsfpn_anfis_model_grid10.pt --maze new_maze.txt
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
import torch.nn.functional as F

# Import các class cần thiết từ code gốc
# (Cần import tất cả các class cần thiết)
from collections import deque
import random
import math

# ==============================
# Copy các class cần thiết từ code gốc
# ==============================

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

    def apply_action(self, state, action):
        cand = self.get_candidate(state, action)
        if not (0 <= cand[0] < self.grid_size and 0 <= cand[1] < self.grid_size):
            return state, False
        if cand in self.blocked_points:
            return cand, True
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
        return rewards


class ANFIS(torch.nn.Module):
    def __init__(self, n_features, n_rules=12, n_outputs=8, use_diag_sigma=True):
        super().__init__()
        self.n_features = n_features
        self.n_rules = n_rules
        self.n_outputs = n_outputs

        centers = torch.rand(n_rules, n_features)
        self.rule_centers = torch.nn.Parameter(centers)

        if use_diag_sigma:
            self.log_sigmas = torch.nn.Parameter(torch.full((n_rules, n_features), math.log(0.3)))
        else:
            self.log_sigma = torch.nn.Parameter(torch.tensor(math.log(0.3)))

        self.A = torch.nn.Parameter(torch.randn(n_rules, n_outputs, n_features) * 0.05)
        self.B = torch.nn.Parameter(torch.zeros(n_rules, n_outputs))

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


class NSFPNPolicyWithANFIS(torch.nn.Module):
    def __init__(self, n_state_features, anfis_rules=12, anfis_outputs=8, hidden_sizes=(128,64), n_actions=4):
        super().__init__()
        self.anfis = ANFIS(n_state_features, n_rules=anfis_rules, n_outputs=anfis_outputs)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(anfis_outputs, hidden_sizes[0]),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            torch.nn.ReLU()
        )
        self.policy_head = torch.nn.Linear(hidden_sizes[1], n_actions)
        self.value_head = torch.nn.Linear(hidden_sizes[1], 1)

    def forward(self, x_state):
        y, diag = self.anfis(x_state)
        h = self.mlp(y)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value, diag


class NeuroSymbolicANFISAgent:
    def __init__(self, env, lr=1e-3, gamma=0.99, anfis_rules=12, anfis_outputs=8,
                 very_near_threshold=0.7, entropy_coef=0.01, value_coef=0.5):
        self.env = env
        self.n_state_features = 6
        self.n_actions = 4
        self.model = NSFPNPolicyWithANFIS(self.n_state_features, anfis_rules, anfis_outputs, n_actions=self.n_actions)
        self.reward_bias_coef = 1.0
        self.soft_bonus_coef = 0.0
        self.logit_scale = 2.0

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
        return np.array([up, left, right, down, dx, dy], dtype=np.float32)


# ==============================
# Visualization functions
# ==============================

def visualize_path(env, path, title="Test Path Visualization", save_path=None):
    """
    Visualize the path taken by the agent
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    grid_size = env.grid_size

    # Draw grid
    for i in range(grid_size):
        for j in range(grid_size):
            if (i, j) in env.blocked_points:
                ax.add_patch(Rectangle((j, i), 1, 1, color='red', alpha=0.7))
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, color='white', edgecolor='black'))
            ax.text(j + 0.5, i + 0.5, f'({i},{j})', ha='center', va='center', fontsize=8, color='gray')

    # Highlight start and end
    start = env.start
    end = env.end
    ax.add_patch(Rectangle((start[1], start[0]), 1, 1, color='lime', alpha=0.7))
    ax.text(start[1] + 0.5, start[0] + 0.5, 'START', ha='center', va='center', fontweight='bold', fontsize=12)
    ax.add_patch(Rectangle((end[1], end[0]), 1, 1, color='cyan', alpha=0.7))
    ax.text(end[1] + 0.5, end[0] + 0.5, 'GOAL', ha='center', va='center', fontweight='bold', fontsize=12)

    # Draw path
    for idx in range(len(path) - 1):
        current = path[idx]
        next_cell = path[idx + 1]
        current_center = (current[1] + 0.5, current[0] + 0.5)
        next_center = (next_cell[1] + 0.5, next_cell[0] + 0.5)

        ax.plot([current_center[0], next_center[0]],
                [current_center[1], next_center[1]],
                color='blue', linewidth=3, alpha=0.6, zorder=2)

        mid_x = (current_center[0] + next_center[0]) / 2
        mid_y = (current_center[1] + next_center[1]) / 2
        dx = next_center[0] - current_center[0]
        dy = next_center[1] - current_center[1]

        ax.arrow(mid_x - dx*0.1, mid_y - dy*0.1,
                 dx*0.2, dy*0.2,
                 head_width=0.15, head_length=0.15,
                 fc='darkblue', ec='darkblue', alpha=0.8, zorder=3)

    # Draw nodes
    for idx, cell in enumerate(path):
        ax.plot(cell[1] + 0.5, cell[0] + 0.5, 'o', markersize=10, color='blue', alpha=0.8, zorder=3)
        ax.text(cell[1] + 0.5, cell[0] + 0.5, str(idx), ha='center', va='center', 
                color='white', fontweight='bold', fontsize=9, zorder=4)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)

    # Legend
    legend_elements = [
        Rectangle((0, 0), 1, 1, color='lime', alpha=0.7, label='Start'),
        Rectangle((0, 0), 1, 1, color='cyan', alpha=0.7, label='Goal'),
        Rectangle((0, 0), 1, 1, color='red', alpha=0.7, label='Blocked'),
        Rectangle((0, 0), 1, 1, color='white', edgecolor='black', label='Free'),
        plt.Line2D([0], [0], color='blue', linewidth=3, alpha=0.6, label='Path')
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()
    
    return fig


def print_step_details(step_log):
    """
    Print detailed information for each step
    """
    action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    print(f"  Step {step_log['step']:3d}:")
    print(f"    State: {step_log['state']} -> Action: {action_names[step_log['action']]}")
    print(f"    Next: {step_log['next_state']} | Reward: {step_log['reward']:.2f}")
    if step_log['collided']:
        print(f"    ⚠️  COLLIDED with obstacle!")
    if step_log['is_goal']:
        print(f"    🎯 REACHED GOAL!")


# ==============================
# Main test function
# ==============================

def test_trained_model(model_path, maze_file, grid_size=10, max_steps=1000, visualize=True):
    """
    Test a trained model on a new maze
    """
    print(f"\n{'='*60}")
    print(f"TESTING TRAINED MODEL")
    print(f"{'='*60}")
    print(f"Model: {os.path.basename(model_path)}")
    print(f"Maze: {os.path.basename(maze_file)}")
    print(f"Grid size: {grid_size}x{grid_size}")
    print(f"{'='*60}")
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model file not found: {model_path}")
        return None
    
    if not os.path.exists(maze_file):
        print(f"❌ ERROR: Maze file not found: {maze_file}")
        return None
    
    # Create environment
    print("Creating environment...")
    env = RewardPathFinder(grid_size, maze_file)
    
    # Check if maze is solvable
    print("Checking maze solvability...")
    if not is_path_available(env.start, env.end, env.blocked_points, grid_size):
        print("❌ ERROR: Maze is unsolvable!")
        return None
    print("✓ Maze is solvable")
    
    # Create agent with same architecture
    print("Creating agent...")
    agent = NeuroSymbolicANFISAgent(env)
    
    # Load trained weights
    print(f"Loading model weights...")
    try:
        agent.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        agent.model.eval()  # Set to evaluation mode
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        return None
    
    # Run test episode
    print(f"\n{'='*60}")
    print("RUNNING TEST EPISODE")
    print(f"{'='*60}")
    
    state = env.reset()
    last_action = None
    steps = 0
    total_reward = 0.0
    
    # Store path and logs
    path = [state]
    step_logs = []
    
    print(f"Start: {state} | Goal: {env.end}")
    print(f"{'='*60}")
    
    while not env.is_terminal(state) and steps < max_steps:
        # Get state features
        state_np = agent.state_from_cell(state)
        
        # Get action from model (greedy)
        with torch.no_grad():
            st = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
            logits, value, diag = agent.model(st)
            probs = F.softmax(logits, dim=-1)
            action = torch.argmax(probs).item()
        
        # Apply action
        next_state, collided = env.apply_action(state, action)
        
        # Compute reward
        decomposed = env.compute_decomposed_rewards(state, action, next_state, last_action, collided=collided)
        base_reward = sum(decomposed.values())
        
        # Store step info
        step_log = {
            'step': steps,
            'state': str(state),
            'action': int(action),
            'action_name': ['UP', 'DOWN', 'LEFT', 'RIGHT'][action],
            'next_state': str(next_state),
            'collided': bool(collided),
            'reward': float(base_reward),
            'total_reward': total_reward + base_reward,
            'is_goal': env.is_terminal(next_state)
        }
        step_logs.append(step_log)
        
        # Print step info
        print(f"Step {steps:3d}: {state} -> {['UP','DOWN','LEFT','RIGHT'][action]:5s} -> {next_state}", end="")
        if collided:
            print(" (COLLISION!)", end="")
        if env.is_terminal(next_state):
            print(" (GOAL!)", end="")
        print(f" | Reward: {base_reward:6.2f} | Total: {total_reward + base_reward:6.2f}")
        
        # Update
        total_reward += base_reward
        state = next_state
        last_action = action
        steps += 1
        path.append(state)
        
        if env.is_terminal(state):
            print(f"\n🎯 GOAL REACHED at step {steps}!")
            break
    
    print(f"{'='*60}")
    
    # Test results summary
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    reached_goal = env.is_terminal(state)
    
    if reached_goal:
        print(f"✅ SUCCESS: Agent reached the goal!")
    else:
        print(f"❌ FAILED: Agent did not reach the goal")
    
    print(f"\nPerformance Metrics:")
    print(f"  Total steps: {steps}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Final position: {state}")
    print(f"  Goal position: {env.end}")
    print(f"  Collisions: {sum(1 for log in step_logs if log['collided'])}")
    
    if reached_goal:
        print(f"  Steps to goal: {steps}")
        print(f"  Path length: {len(path)-1}")
    
    # Save results to CSV
    timestamp = int(time.time())
    maze_name = os.path.basename(maze_file).replace('.txt', '').replace('.', '_')
    results_file = f"test_results_{maze_name}_{timestamp}.csv"
    
    df = pd.DataFrame(step_logs)
    df.to_csv(results_file, index=False)
    print(f"\n📊 Detailed results saved to: {results_file}")
    
    # Visualize path
    if visualize and len(path) > 1:
        print(f"\n🎨 Generating visualization...")
        title = f"Test on {maze_name}\nSteps: {steps} | Reward: {total_reward:.1f} | {'SUCCESS' if reached_goal else 'FAILED'}"
        img_file = f"test_visualization_{maze_name}_{timestamp}.png"
        
        fig = visualize_path(env, path, title=title, save_path=img_file)
        
        # Also create a simple ASCII visualization
        print(f"\n🗺️  ASCII Maze with Path:")
        print_ascii_maze(env, path)
    
    return step_logs, path


def print_ascii_maze(env, path):
    """
    Print ASCII representation of maze with path
    """
    grid_size = env.grid_size
    blocked = set(env.blocked_points)
    path_set = set(path)
    
    print("\n" + "─" * (grid_size * 2 + 3))
    for i in range(grid_size):
        print("│ ", end="")
        for j in range(grid_size):
            pos = (i, j)
            if pos == env.start:
                print("S ", end="")
            elif pos == env.end:
                print("G ", end="")
            elif pos in blocked:
                print("█ ", end="")
            elif pos in path_set:
                # Find index in path
                idx = path.index(pos) if pos in path else -1
                if idx == 0:
                    print("S ", end="")
                elif idx == len(path)-1:
                    print("G ", end="")
                else:
                    print("• ", end="")
            else:
                print(". ", end="")
        print("│")
    print("─" * (grid_size * 2 + 3))


# ==============================
# Batch testing function
# ==============================

def batch_test_models(model_path, maze_dir, grid_size=10, max_steps=1000):
    """
    Test model on multiple mazes
    """
    if not os.path.exists(maze_dir):
        print(f"❌ Maze directory not found: {maze_dir}")
        return
    
    maze_files = [f for f in os.listdir(maze_dir) if f.endswith('.txt')]
    if not maze_files:
        print(f"❌ No maze files found in {maze_dir}")
        return
    
    print(f"\n{'='*60}")
    print(f"BATCH TESTING")
    print(f"{'='*60}")
    print(f"Model: {os.path.basename(model_path)}")
    print(f"Maze directory: {maze_dir}")
    print(f"Found {len(maze_files)} maze files")
    print(f"{'='*60}")
    
    results = []
    
    for maze_file in maze_files:
        maze_path = os.path.join(maze_dir, maze_file)
        print(f"\nTesting on: {maze_file}")
        print("-" * 40)
        
        try:
            logs, path = test_trained_model(
                model_path, maze_path, 
                grid_size=grid_size, 
                max_steps=max_steps,
                visualize=False  # Don't visualize each one
            )
            
            if logs:
                success = logs[-1]['is_goal'] if logs else False
                steps = len(logs)
                total_reward = logs[-1]['total_reward'] if logs else 0
                collisions = sum(1 for log in logs if log['collided'])
                
                results.append({
                    'maze': maze_file,
                    'success': success,
                    'steps': steps,
                    'total_reward': total_reward,
                    'collisions': collisions,
                    'path_length': len(path)-1 if path else 0
                })
                
                print(f"Result: {'SUCCESS' if success else 'FAILED'} | "
                      f"Steps: {steps} | Reward: {total_reward:.1f}")
        except Exception as e:
            print(f"❌ Error testing {maze_file}: {e}")
            results.append({
                'maze': maze_file,
                'success': False,
                'error': str(e)
            })
    
    # Print summary
    if results:
        print(f"\n{'='*60}")
        print("BATCH TEST SUMMARY")
        print(f"{'='*60}")
        
        success_count = sum(1 for r in results if r.get('success', False))
        total_tests = len(results)
        
        print(f"Total tests: {total_tests}")
        print(f"Successful: {success_count} ({success_count/total_tests*100:.1f}%)")
        print(f"Failed: {total_tests - success_count}")
        
        if success_count > 0:
            avg_steps = np.mean([r['steps'] for r in results if r.get('success', False)])
            avg_reward = np.mean([r['total_reward'] for r in results if r.get('success', False)])
            print(f"Average steps (successful): {avg_steps:.1f}")
            print(f"Average reward (successful): {avg_reward:.1f}")
        
        # Save batch results
        timestamp = int(time.time())
        batch_file = f"batch_test_results_{timestamp}.csv"
        pd.DataFrame(results).to_csv(batch_file, index=False)
        print(f"\n📊 Batch results saved to: {batch_file}")


# ==============================
# Main
# ==============================

def main():
    parser = argparse.ArgumentParser(description='Test trained ANFIS maze solver')
    parser.add_argument('--model', '-m', type=str, required=True,
                       help='Path to trained model (.pt file)')
    parser.add_argument('--maze', type=str, 
                       help='Path to maze file (.txt)')
    parser.add_argument('--maze_dir', type=str,
                       help='Directory containing multiple maze files for batch testing')
    parser.add_argument('--grid_size', type=int, default=10,
                       help='Grid size (default: 10)')
    parser.add_argument('--max_steps', type=int, default=1000,
                       help='Maximum steps per test (default: 1000)')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable visualization')
    
    args = parser.parse_args()
    
    # Set device
    global device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Check model exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        sys.exit(1)
    
    # Single maze test
    if args.maze:
        test_trained_model(
            args.model, args.maze,
            grid_size=args.grid_size,
            max_steps=args.max_steps,
            visualize=not args.no_visualize
        )
    
    # Batch test
    elif args.maze_dir:
        batch_test_models(
            args.model, args.maze_dir,
            grid_size=args.grid_size,
            max_steps=args.max_steps
        )
    
    else:
        print("❌ Please specify either --maze or --maze_dir")
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()