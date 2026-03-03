import sys
import time
from typing import List, Tuple

import pygame

from snake_rl import SnakeQLearningGame


WINDOW_W = 1100
WINDOW_H = 720
BOARD_SIZE = 640
MARGIN = 20
PANEL_X = BOARD_SIZE + 2 * MARGIN

BG = (20, 22, 28)
PANEL_BG = (30, 34, 44)
GRID_LINE = (45, 50, 60)
SNAKE_COLOR = (110, 200, 255)
SNAKE_HEAD = (200, 240, 255)
FOOD_COLOR = (255, 90, 120)
TEXT = (230, 235, 245)
MUTED = (165, 175, 195)
HILITE = (255, 210, 120)


class PygameSnakeUI:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Q-learning 贪吃蛇 (Python + Pygame)")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 20)
        self.font_small = pygame.font.SysFont("consolas", 16)
        self.font_title = pygame.font.SysFont("consolas", 24, bold=True)
        self.input_grabbed = True
        pygame.event.set_grab(self.input_grabbed)
        if hasattr(pygame.event, "set_keyboard_grab"):
            pygame.event.set_keyboard_grab(self.input_grabbed)

        self.game = SnakeQLearningGame()
        self.running = True
        self.auto_play = True
        self.pending_manual_dir = None

        self.last_step_time = 0.0
        self.last_action = "-"
        self.last_reward = 0.0
        self.last_reward_terms = {}
        self.last_key_name = "-"

        self.params_meta = [
            ("alpha", 0.01, 0.0, 1.0),
            ("gamma", 0.01, 0.0, 0.999),
            ("epsilon", 0.01, 0.0, 1.0),
            ("epsilon_decay", 0.001, 0.9, 1.0),
            ("min_epsilon", 0.01, 0.0, 0.5),
            ("steps_per_sec", 1.0, 1.0, 60.0),
        ]
        self.selected_param = 0
        self.steps_per_sec = 12.0
        self.project_files = [
            "main.py",
            "snake_rl.py",
            "README.md",
            "requirements.txt",
        ]

    def _clip(self, value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    def _param_value(self, name: str) -> float:
        agent = self.game.agent
        if name == "steps_per_sec":
            return self.steps_per_sec
        return float(getattr(agent, name))

    def _set_param(self, name: str, value: float):
        if name == "steps_per_sec":
            self.steps_per_sec = value
            return
        setattr(self.game.agent, name, value)

    def _adjust_selected_param(self, delta_sign: int):
        name, step, lo, hi = self.params_meta[self.selected_param]
        v = self._param_value(name)
        v = self._clip(v + delta_sign * step, lo, hi)
        self._set_param(name, v)

    def _toggle_train_manual(self):
        # 需求中的“自动训练和人工游玩切换键”：T
        if self.game.mode == "train":
            self._switch_mode("manual")
        else:
            self._switch_mode("train")

    def _switch_mode(self, mode: str):
        self.game.set_mode(mode)
        # 死亡状态下切模式会看起来“没反应”，这里统一自动重开
        if not self.game.env.alive:
            self.game.reset()
        self.pending_manual_dir = None
        self.last_step_time = time.perf_counter()

    def _handle_keydown(self, key: int):
        self.last_key_name = pygame.key.name(key)
        if key == pygame.K_ESCAPE:
            self.running = False
            return
        if key == pygame.K_F1:
            self.input_grabbed = not self.input_grabbed
            pygame.event.set_grab(self.input_grabbed)
            if hasattr(pygame.event, "set_keyboard_grab"):
                pygame.event.set_keyboard_grab(self.input_grabbed)
            return
        if key == pygame.K_SPACE:
            self.auto_play = not self.auto_play
            return
        if key == pygame.K_t:
            self._toggle_train_manual()
            return
        if key == pygame.K_m:
            self._switch_mode("manual")
            return
        if key == pygame.K_i:
            self._switch_mode("ai")
            return
        if key == pygame.K_r:
            self.game.reset()
            self.pending_manual_dir = None
            self.last_step_time = time.perf_counter()
            return
        if key == pygame.K_n:
            self._step_once()
            return
        if key == pygame.K_b:
            self.game.train_batch(episodes=200, max_steps_per_episode=500)
            return

        # 手动模式下的人类控制（优先级高于参数调节，避免方向键冲突）
        if self.game.mode == "manual":
            if key in (pygame.K_w, pygame.K_UP):
                self.pending_manual_dir = 0
                return
            if key in (pygame.K_d, pygame.K_RIGHT):
                self.pending_manual_dir = 1
                return
            if key in (pygame.K_s, pygame.K_DOWN):
                self.pending_manual_dir = 2
                return
            if key in (pygame.K_a, pygame.K_LEFT):
                self.pending_manual_dir = 3
                return

        # 参数选择与调节
        if key == pygame.K_LEFTBRACKET:
            self.selected_param = (self.selected_param - 1) % len(self.params_meta)
            return
        if key == pygame.K_RIGHTBRACKET:
            self.selected_param = (self.selected_param + 1) % len(self.params_meta)
            return
        if key == pygame.K_MINUS:
            self._adjust_selected_param(-1)
            return
        if key in (pygame.K_EQUALS, pygame.K_PLUS):
            self._adjust_selected_param(1)
            return

    def _handle_textinput(self, text: str):
        # 一些输入法/系统环境下 KEYDOWN 可能不稳定，这里做文本输入兜底
        if not text:
            return
        ch = text.lower()
        key_map = {
            "w": pygame.K_w,
            "a": pygame.K_a,
            "s": pygame.K_s,
            "d": pygame.K_d,
            "r": pygame.K_r,
            "t": pygame.K_t,
            "m": pygame.K_m,
            "i": pygame.K_i,
            "n": pygame.K_n,
            "b": pygame.K_b,
            " ": pygame.K_SPACE,
            "\r": pygame.K_RETURN,
            "\n": pygame.K_RETURN,
        }
        mapped = key_map.get(ch)
        if mapped is not None:
            self._handle_keydown(mapped)

    def _step_once(self):
        # 手动模式死亡后不再持续 step，避免“按键无效”的错觉
        if self.game.mode == "manual" and not self.game.env.alive:
            return
        manual_dir = self.pending_manual_dir if self.game.mode == "manual" else None
        result = self.game.step(manual_dir=manual_dir)
        self.pending_manual_dir = None
        self.last_action = result["action"]
        self.last_reward = float(result["reward"])
        self.last_reward_terms = result.get("reward_terms", {})

    def _auto_tick(self):
        if not self.auto_play:
            return
        now = time.perf_counter()
        interval = 1.0 / max(1.0, self.steps_per_sec)
        if now - self.last_step_time >= interval:
            self._step_once()
            self.last_step_time = now

    def _draw_board(self):
        env = self.game.env
        cell = BOARD_SIZE // env.grid_size
        board_rect = pygame.Rect(MARGIN, MARGIN, BOARD_SIZE, BOARD_SIZE)
        pygame.draw.rect(self.screen, (14, 16, 20), board_rect)

        for i in range(env.grid_size + 1):
            x = MARGIN + i * cell
            y = MARGIN + i * cell
            pygame.draw.line(self.screen, GRID_LINE, (x, MARGIN), (x, MARGIN + BOARD_SIZE), 1)
            pygame.draw.line(self.screen, GRID_LINE, (MARGIN, y), (MARGIN + BOARD_SIZE, y), 1)

        fx, fy = env.food
        food_rect = pygame.Rect(MARGIN + fx * cell + 4, MARGIN + fy * cell + 4, cell - 8, cell - 8)
        pygame.draw.rect(self.screen, FOOD_COLOR, food_rect, border_radius=8)

        for idx, (x, y) in enumerate(env.snake):
            color = SNAKE_HEAD if idx == len(env.snake) - 1 else SNAKE_COLOR
            body_rect = pygame.Rect(MARGIN + x * cell + 3, MARGIN + y * cell + 3, cell - 6, cell - 6)
            pygame.draw.rect(self.screen, color, body_rect, border_radius=8)

    def _draw_text_line(self, text: str, x: int, y: int, color=TEXT, small=False):
        font = self.font_small if small else self.font
        surf = font.render(text, True, color)
        self.screen.blit(surf, (x, y))

    def _draw_panel(self):
        panel_rect = pygame.Rect(PANEL_X, MARGIN, WINDOW_W - PANEL_X - MARGIN, WINDOW_H - 2 * MARGIN)
        pygame.draw.rect(self.screen, PANEL_BG, panel_rect, border_radius=10)

        status = self.game.get_status()
        env = status["env"]
        agent = status["agent"]

        y = MARGIN + 14
        self._draw_text_line("Q-learning Snake Status", PANEL_X + 14, y, color=HILITE)
        y += 34
        self._draw_text_line(f"mode: {status['mode']}   auto_play: {self.auto_play}", PANEL_X + 14, y)
        y += 28
        focus = pygame.key.get_focused()
        self._draw_text_line(
            f"focus: {focus}   grab: {self.input_grabbed}   last_key: {self.last_key_name}",
            PANEL_X + 14,
            y,
            small=True,
            color=MUTED,
        )
        y += 24
        self._draw_text_line(f"alive: {env['alive']}   score: {env['score']}   best: {status['best_score']}", PANEL_X + 14, y)
        y += 28
        self._draw_text_line(f"episodes: {status['episodes']}   steps: {env['steps']}   q_states: {agent['q_states']}", PANEL_X + 14, y)
        y += 28
        self._draw_text_line(f"state: {tuple(env['state'])}", PANEL_X + 14, y, small=True)
        y += 24
        self._draw_text_line(f"action: {self.last_action}", PANEL_X + 14, y)
        y += 24
        reward_color = (130, 230, 160) if self.last_reward >= 0 else (255, 130, 130)
        self._draw_text_line(f"reward: {self.last_reward:+.3f}", PANEL_X + 14, y, color=reward_color)
        y += 24

        terms = self.last_reward_terms or {}
        reward_terms_text = (
            f"terms step:{terms.get('step_cost', 0):+.2f} "
            f"eat:{terms.get('eat_food', 0):+.2f} "
            f"dist:{terms.get('distance_shape', 0):+.2f} "
            f"col:{terms.get('collision', 0):+.2f} "
            f"time:{terms.get('timeout', 0):+.2f}"
        )
        self._draw_text_line(reward_terms_text, PANEL_X + 14, y, small=True, color=MUTED)
        y += 32

        self._draw_text_line("Params ([ / ] select, - / + adjust)", PANEL_X + 14, y, color=HILITE, small=True)
        y += 24
        for idx, (name, _step, _lo, _hi) in enumerate(self.params_meta):
            val = self._param_value(name)
            color = HILITE if idx == self.selected_param else TEXT
            self._draw_text_line(f"{name:14s} = {val:.4f}", PANEL_X + 18, y, color=color, small=True)
            y += 22

        y += 10
        self._draw_text_line("State space: 2*2*2*3*3*4 = 288", PANEL_X + 14, y, small=True)
        y += 22
        self._draw_text_line("Action space: F/L/R (relative actions)", PANEL_X + 14, y, small=True)
        y += 30

        self._draw_text_line("Project Files:", PANEL_X + 14, y, color=HILITE)
        y += 24
        for filename in self.project_files:
            self._draw_text_line(f"- {filename}", PANEL_X + 18, y, small=True, color=MUTED)
            y += 18
        y += 14

        hotkeys: List[str] = [
            "[F1] toggle input grab",
            "[T] manual <-> train toggle",
            "[M] manual mode, [I] ai mode",
            "[SPACE] pause/resume auto stepping",
            "[N] single step, [R] reset",
            "[B] batch train 200 episodes (max 500 steps/ep)",
            "Manual control: WASD / Arrow keys",
        ]
        self._draw_text_line("Hotkeys:", PANEL_X + 14, y, color=HILITE)
        y += 24
        for hk in hotkeys:
            self._draw_text_line(hk, PANEL_X + 18, y, small=True, color=MUTED)
            y += 20

    def run(self):
        self.game.reset()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._handle_keydown(event.key)
                elif event.type == pygame.TEXTINPUT:
                    self._handle_textinput(event.text)

            self._auto_tick()

            self.screen.fill(BG)
            self._draw_board()
            self._draw_panel()
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
        sys.exit(0)


if __name__ == "__main__":
    PygameSnakeUI().run()
