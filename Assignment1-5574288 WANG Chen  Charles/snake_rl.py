import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple


# 相对动作：直行、左转、右转
ACTIONS = (0, 1, 2)
ACTION_NAMES = {0: "F", 1: "L", 2: "R"}

# 绝对方向：上右下左
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))


@dataclass
class RewardConfig:
    eat_food: float = 10.0
    collision: float = -10.0
    step_cost: float = -0.1
    move_closer: float = 0.3
    move_away: float = -0.3
    timeout: float = -5.0


class SnakeEnv:
    def __init__(self, grid_size: int = 16, reward_cfg: RewardConfig | None = None):
        self.grid_size = grid_size
        self.reward_cfg = reward_cfg or RewardConfig()
        self.reset()

    def reset(self):
        center = self.grid_size // 2
        self.direction_idx = 1  # 初始向右
        self.snake: List[Tuple[int, int]] = [
            (center - 1, center),
            (center, center),
            (center + 1, center),
        ]
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.alive = True
        self._spawn_food()
        return self.get_state()

    def _spawn_food(self):
        occupied = set(self.snake)
        while True:
            pos = (random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1))
            if pos not in occupied:
                self.food = pos
                return

    def head(self) -> Tuple[int, int]:
        return self.snake[-1]

    def _turn(self, action: int):
        if action == 1:  # 左转
            self.direction_idx = (self.direction_idx - 1) % 4
        elif action == 2:  # 右转
            self.direction_idx = (self.direction_idx + 1) % 4

    def _next_head(self, direction_idx: int) -> Tuple[int, int]:
        dx, dy = DIRECTIONS[direction_idx]
        hx, hy = self.head()
        return hx + dx, hy + dy

    def _will_collide(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True
        body = set(self.snake)
        tail = self.snake[0]
        # 不吃食物时，尾巴会移动，因此下一步踩到当前尾巴是允许的
        is_eat = pos == self.food
        if not is_eat and pos == tail:
            return False
        return pos in body

    def _manhattan(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def step_relative(self, action: int):
        if not self.alive:
            return self.get_state(), 0.0, True, {"step_cost": 0.0}

        old_dist = self._manhattan(self.head(), self.food)
        self._turn(action)
        nxt = self._next_head(self.direction_idx)
        reward = self.reward_cfg.step_cost
        reward_terms = {
            "step_cost": self.reward_cfg.step_cost,
            "eat_food": 0.0,
            "collision": 0.0,
            "distance_shape": 0.0,
            "timeout": 0.0,
        }
        done = False

        if self._will_collide(nxt):
            self.alive = False
            reward_terms["collision"] = self.reward_cfg.collision
            total = reward + self.reward_cfg.collision
            return self.get_state(), total, True, reward_terms

        self.snake.append(nxt)
        if nxt == self.food:
            self.score += 1
            reward += self.reward_cfg.eat_food
            reward_terms["eat_food"] = self.reward_cfg.eat_food
            self.steps_since_food = 0
            self._spawn_food()
        else:
            self.snake.pop(0)
            self.steps_since_food += 1

        new_dist = self._manhattan(self.head(), self.food)
        if new_dist < old_dist:
            reward += self.reward_cfg.move_closer
            reward_terms["distance_shape"] = self.reward_cfg.move_closer
        else:
            reward += self.reward_cfg.move_away
            reward_terms["distance_shape"] = self.reward_cfg.move_away

        self.steps += 1
        # 超时惩罚：长时间未吃到食物，强制结束避免无效绕圈
        timeout_limit = 120 + 4 * len(self.snake)
        if self.steps_since_food > timeout_limit:
            self.alive = False
            reward += self.reward_cfg.timeout
            reward_terms["timeout"] = self.reward_cfg.timeout
            done = True

        return self.get_state(), reward, done, reward_terms

    def step_absolute(self, abs_dir_idx: int):
        # 绝对方向转相对动作，保证手动玩法可控
        diff = (abs_dir_idx - self.direction_idx) % 4
        if diff == 0:
            action = 0
        elif diff == 1:
            action = 2
        elif diff == 3:
            action = 1
        else:
            # 反向输入时忽略，保持直行
            action = 0
        return self.step_relative(action)

    def _danger(self, rel_action: int) -> int:
        if rel_action == 0:
            dir_idx = self.direction_idx
        elif rel_action == 1:
            dir_idx = (self.direction_idx - 1) % 4
        else:
            dir_idx = (self.direction_idx + 1) % 4
        return 1 if self._will_collide(self._next_head(dir_idx)) else 0

    def get_state(self):
        """
        状态空间定义（离散）：
        1) danger_front  : {0,1}
        2) danger_left   : {0,1}
        3) danger_right  : {0,1}
        4) food_dx_sign  : {-1,0,1}
        5) food_dy_sign  : {-1,0,1}
        6) head_dir      : {0,1,2,3}

        总状态数 = 2*2*2*3*3*4 = 288
        """
        hx, hy = self.head()
        fx, fy = self.food
        food_dx_sign = 0 if fx == hx else (1 if fx > hx else -1)
        food_dy_sign = 0 if fy == hy else (1 if fy > hy else -1)

        return (
            self._danger(0),
            self._danger(1),
            self._danger(2),
            food_dx_sign,
            food_dy_sign,
            self.direction_idx,
        )

    def snapshot(self):
        return {
            "grid_size": self.grid_size,
            "snake": [{"x": x, "y": y} for x, y in self.snake],
            "food": {"x": self.food[0], "y": self.food[1]},
            "score": self.score,
            "steps": self.steps,
            "alive": self.alive,
            "state": list(self.get_state()),
        }


class QAgent:
    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table: Dict[Tuple[int, ...], List[float]] = {}

    def q_values(self, state: Tuple[int, ...]) -> List[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0, 0.0, 0.0]
        return self.q_table[state]

    def choose_action(self, state: Tuple[int, ...], training: bool) -> int:
        if training and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        qv = self.q_values(state)
        best = max(range(len(qv)), key=lambda i: qv[i])
        return best

    def learn(self, state: Tuple[int, ...], action: int, reward: float, next_state: Tuple[int, ...], done: bool):
        current_q = self.q_values(state)[action]
        next_max = 0.0 if done else max(self.q_values(next_state))
        target = reward + self.gamma * next_max
        updated = current_q + self.alpha * (target - current_q)
        self.q_values(state)[action] = updated

    def decay_exploration(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def params(self):
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "q_states": len(self.q_table),
        }


class SnakeQLearningGame:
    def __init__(self):
        self.env = SnakeEnv()
        self.agent = QAgent()
        self.mode = "manual"  # manual | ai | train
        self.episodes = 0
        self.best_score = 0

    def set_mode(self, mode: str):
        if mode not in ("manual", "ai", "train"):
            raise ValueError("mode must be one of: manual, ai, train")
        self.mode = mode

    def set_params(self, alpha: float, gamma: float, epsilon: float, epsilon_decay: float, min_epsilon: float):
        self.agent.alpha = float(alpha)
        self.agent.gamma = float(gamma)
        self.agent.epsilon = float(epsilon)
        self.agent.epsilon_decay = float(epsilon_decay)
        self.agent.min_epsilon = float(min_epsilon)

    def reset(self):
        self.env.reset()
        return self.get_status()

    def step(self, manual_dir: int | None = None):
        state = self.env.get_state()
        training = self.mode == "train"

        if self.mode == "manual":
            if manual_dir is None:
                next_state, reward, done, reward_terms = self.env.step_relative(0)
                action_name = "F"
            else:
                next_state, reward, done, reward_terms = self.env.step_absolute(manual_dir)
                action_name = f"ABS-{manual_dir}"
        else:
            action = self.agent.choose_action(state, training=training)
            next_state, reward, done, reward_terms = self.env.step_relative(action)
            action_name = ACTION_NAMES[action]
            if training:
                self.agent.learn(state, action, reward, next_state, done)

        auto_reset = False
        if done:
            self.episodes += 1
            self.best_score = max(self.best_score, self.env.score)
            if training:
                self.agent.decay_exploration()
            if self.mode in ("ai", "train"):
                self.env.reset()
                auto_reset = True

        payload = self.get_status()
        payload.update(
            {
                "reward": reward,
                "done": done,
                "auto_reset": auto_reset,
                "action": action_name,
                "reward_terms": reward_terms,
            }
        )
        return payload

    def train_batch(self, episodes: int, max_steps_per_episode: int = 500):
        episodes = max(1, int(episodes))
        max_steps_per_episode = max(50, int(max_steps_per_episode))

        total_reward = 0.0
        total_score = 0
        for _ in range(episodes):
            self.mode = "train"
            self.env.reset()
            ep_reward = 0.0
            for _step in range(max_steps_per_episode):
                state = self.env.get_state()
                action = self.agent.choose_action(state, training=True)
                next_state, reward, done, _reward_terms = self.env.step_relative(action)
                self.agent.learn(state, action, reward, next_state, done)
                ep_reward += reward
                if done:
                    break
            self.agent.decay_exploration()
            self.episodes += 1
            self.best_score = max(self.best_score, self.env.score)
            total_reward += ep_reward
            total_score += self.env.score

        self.env.reset()
        return {
            "trained_episodes": episodes,
            "avg_reward": total_reward / episodes,
            "avg_score": total_score / episodes,
            "epsilon": self.agent.epsilon,
            "q_states": len(self.agent.q_table),
        }

    def evaluate_policy(self, episodes: int = 30, max_steps_per_episode: int = 500):
        episodes = max(1, int(episodes))
        max_steps_per_episode = max(50, int(max_steps_per_episode))

        old_mode = self.mode
        self.mode = "ai"

        total_score = 0
        total_steps = 0
        total_reward = 0.0
        max_score = 0
        max_steps = 0

        for _ in range(episodes):
            self.env.reset()
            ep_reward = 0.0
            for _step in range(max_steps_per_episode):
                state = self.env.get_state()
                action = self.agent.choose_action(state, training=False)
                _next_state, reward, done, _reward_terms = self.env.step_relative(action)
                ep_reward += reward
                if done:
                    break

            total_score += self.env.score
            total_steps += self.env.steps
            total_reward += ep_reward
            max_score = max(max_score, self.env.score)
            max_steps = max(max_steps, self.env.steps)

        self.mode = old_mode
        return {
            "episodes": episodes,
            "avg_score": total_score / episodes,
            "max_score": max_score,
            "avg_survival_steps": total_steps / episodes,
            "max_survival_steps": max_steps,
            "avg_reward": total_reward / episodes,
        }

    def train_with_periodic_evaluation(
        self,
        total_episodes: int = 3000,
        eval_every: int = 100,
        eval_episodes: int = 30,
        max_steps_per_episode: int = 500,
    ):
        total_episodes = max(1, int(total_episodes))
        eval_every = max(1, int(eval_every))
        eval_episodes = max(1, int(eval_episodes))
        max_steps_per_episode = max(50, int(max_steps_per_episode))

        records = []
        recent_scores: Deque[int] = deque(maxlen=eval_every)
        recent_rewards: Deque[float] = deque(maxlen=eval_every)

        rounds = (total_episodes + eval_every - 1) // eval_every
        for i in range(rounds):
            remain = total_episodes - i * eval_every
            train_now = min(eval_every, remain)

            train_metrics = self.train_batch(episodes=train_now, max_steps_per_episode=max_steps_per_episode)
            recent_scores.append(float(train_metrics["avg_score"]))
            recent_rewards.append(float(train_metrics["avg_reward"]))
            eval_metrics = self.evaluate_policy(episodes=eval_episodes, max_steps_per_episode=max_steps_per_episode)

            records.append(
                {
                    "after_episodes": (i + 1) * eval_every if remain >= eval_every else total_episodes,
                    "epsilon": self.agent.epsilon,
                    "q_states": len(self.agent.q_table),
                    "train_avg_score_recent": sum(recent_scores) / len(recent_scores),
                    "train_avg_reward_recent": sum(recent_rewards) / len(recent_rewards),
                    "eval_avg_score": eval_metrics["avg_score"],
                    "eval_max_score": eval_metrics["max_score"],
                    "eval_avg_survival_steps": eval_metrics["avg_survival_steps"],
                    "eval_max_survival_steps": eval_metrics["max_survival_steps"],
                    "eval_avg_reward": eval_metrics["avg_reward"],
                }
            )

        return records

    def get_status(self):
        return {
            "mode": self.mode,
            "episodes": self.episodes,
            "best_score": self.best_score,
            "agent": self.agent.params(),
            "env": self.env.snapshot(),
            "space": {
                "state": "danger_front(2) x danger_left(2) x danger_right(2) x food_dx_sign(3) x food_dy_sign(3) x head_dir(4)",
                "state_size": 288,
                "action": "relative actions: F(0), L(1), R(2)",
                "action_size": 3,
            },
            "reward": {
                "eat_food": self.env.reward_cfg.eat_food,
                "collision": self.env.reward_cfg.collision,
                "step_cost": self.env.reward_cfg.step_cost,
                "move_closer": self.env.reward_cfg.move_closer,
                "move_away": self.env.reward_cfg.move_away,
                "timeout": self.env.reward_cfg.timeout,
            },
        }
