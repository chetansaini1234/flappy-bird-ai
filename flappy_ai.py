# flappy_ai.py
# ------------------------------------------------------------
# Flappy Bird AI (Q-Learning) — MCA-ready mini project
# Modes:
#   --train N   : trains a Q-learning agent headlessly for N episodes
#   --play      : visualizes the trained agent in Pygame
# Saves/loads: q_table.npy
# ------------------------------------------------------------
import sys
import math
import random
import argparse
from collections import deque
import numpy as np

# ---------- Game Config ----------
WIN_W, WIN_H = 420, 680
GROUND_H     = 110

PIPE_GAP       = 170
PIPE_SPEED     = 3.2
PIPE_SPAWN_SEC = 1.4

GRAVITY        = 0.38
FLAP_VELOCITY  = -7.6

BIRD_R   = 14
BIRD_X   = WIN_W // 3

# ---------- RL Config ----------
# Discretization bins (keep small for compact Q-table)
DX_BINS   = np.array([0, 30, 60, 90, 120, 160, 220, 300, 420, 600], dtype=float)   # horizontal distance bird->next pipe
DY_BINS   = np.array([-260, -180, -120, -80, -40, -15, 0, 15, 40, 80, 120, 180, 260], dtype=float)  # vertical diff (bird.y - gap_y)
VEL_BINS  = np.array([-7.5, -5.5, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.5, 6.5], dtype=float)

N_DX   = len(DX_BINS)+1
N_DY   = len(DY_BINS)+1
N_VEL  = len(VEL_BINS)+1
N_ACT  = 2  # 0: no flap, 1: flap

ALPHA  = 0.25      # learning rate
GAMMA  = 0.98      # discount
EPS0   = 0.12      # starting epsilon for eps-greedy
EPS_MIN= 0.02
EPS_DECAY = 0.9995  # per step decay

R_STEP   = 0.6     # living reward per frame alive
R_PASS   = 120.0   # reward when passing a pipe
R_DEAD   = -300.0  # penalty on death

MAX_STEPS_PER_EPISODE = 20000  # safety cap

# ============================================================
# Headless Environment (no pygame needed for training)
# ============================================================
class PipePair:
    WIDTH = 66

    def __init__(self, x, gap_y, gap=PIPE_GAP):
        self.x = x
        self.gap_y = gap_y
        self.gap = gap
        self.passed = False

    def top_rect(self):
        return (int(self.x), 0, self.WIDTH, int(self.gap_y - self.gap/2))

    def bot_rect(self):
        top = int(self.gap_y + self.gap/2)
        return (int(self.x), top, self.WIDTH, WIN_H - GROUND_H - top)

    def update(self):
        self.x -= PIPE_SPEED

class FlappyEnv:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.bird_x = float(BIRD_X)
        self.bird_y = float(WIN_H//2)
        self.bird_v = 0.0

        self.pipes = []
        self.time_since_spawn = 0.0
        self.score = 0
        self.alive = True

        # make sure we start with one pipe ahead
        self._spawn_pipe(x=WIN_W+80)
        return self._get_state()

    def _spawn_pipe(self, x=None):
        if x is None:
            x = WIN_W + 30
        gap_y = self.rng.randint(140, WIN_H - GROUND_H - 140)
        self.pipes.append(PipePair(x, gap_y, PIPE_GAP))

    @staticmethod
    def _rects_overlap(a, b):
        # a,b = (x,y,w,h)
        return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0]
                    or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])

    def _bird_rect(self):
        x = int(self.bird_x - BIRD_R)
        y = int(self.bird_y - BIRD_R)
        return (x, y, BIRD_R*2, BIRD_R*2)

    def _collision(self):
        # ground / sky
        if self.bird_y - BIRD_R < -20:
            return True
        if self.bird_y + BIRD_R > WIN_H - GROUND_H:
            return True
        # pipes
        b = self._bird_rect()
        for p in self.pipes:
            if self._rects_overlap(b, p.top_rect()) or self._rects_overlap(b, p.bot_rect()):
                return True
        return False

    def _next_pipe(self):
        # pipe whose right edge is ahead of bird
        candidates = [p for p in self.pipes if p.x + PipePair.WIDTH >= self.bird_x - BIRD_R]
        return min(candidates, key=lambda p: p.x) if candidates else None

    def _get_state(self):
        p = self._next_pipe()
        if p is None:
            dx = 600.0
            dy = 0.0
        else:
            dx = (p.x + PipePair.WIDTH) - self.bird_x
            dy = self.bird_y - p.gap_y
        return np.array([dx, dy, self.bird_v], dtype=float)

    def step(self, action, dt=1/60.0):
        # action: 0 no flap, 1 flap
        reward = R_STEP
        if action == 1:
            self.bird_v = FLAP_VELOCITY

        # physics
        self.bird_v += GRAVITY
        self.bird_y += self.bird_v

        # pipes update/spawn
        self.time_since_spawn += dt
        if self.time_since_spawn >= PIPE_SPAWN_SEC:
            self.time_since_spawn = 0.0
            self._spawn_pipe()

        passed_reward = 0.0
        for p in list(self.pipes):
            p.update()
            if not p.passed and p.x + PipePair.WIDTH < self.bird_x - BIRD_R:
                p.passed = True
                self.score += 1
                passed_reward += R_PASS
            if p.x + PipePair.WIDTH < -10:
                self.pipes.remove(p)

        done = False
        if self._collision():
            reward += R_DEAD
            done = True

        reward += passed_reward
        return self._get_state(), reward, done, {"score": self.score}

# ============================================================
# Discretizer & Q-Table helpers
# ============================================================
def discretize(state):
    dx, dy, vel = state
    i = np.digitize(dx, DX_BINS)
    j = np.digitize(dy, DY_BINS)
    k = np.digitize(vel, VEL_BINS)
    return (i, j, k)

def q_init():
    return np.zeros((N_DX, N_DY, N_VEL, N_ACT), dtype=np.float32)

def q_load(path="q_table.npy"):
    try:
        return np.load(path)
    except Exception:
        return q_init()

def q_save(Q, path="q_table.npy"):
    np.save(path, Q)

def eps_greedy(Q, s, eps):
    if random.random() < eps:
        return random.randint(0, N_ACT-1)
    return int(np.argmax(Q[s[0], s[1], s[2]]))

# ============================================================
# Training Loop (headless)
# ============================================================
def train(episodes=1000, seed=None):
    env = FlappyEnv(seed=seed)
    Q = q_load()  # continue training if exists

    eps = EPS0
    best = -1
    moving = deque(maxlen=50)

    for ep in range(1, episodes+1):
        s_vec = env.reset()
        s = discretize(s_vec)
        total_r = 0.0

        for t in range(MAX_STEPS_PER_EPISODE):
            a = eps_greedy(Q, s, eps)
            s2_vec, r, done, info = env.step(a)
            s2 = discretize(s2_vec)

            # Q-learning update
            q_old = Q[s[0], s[1], s[2], a]
            q_max = np.max(Q[s2[0], s2[1], s2[2]])
            Q[s[0], s[1], s[2], a] = (1-ALPHA)*q_old + ALPHA*(r + GAMMA*q_max)

            total_r += r
            s = s2
            eps = max(EPS_MIN, eps*EPS_DECAY)

            if done:
                break

        q_save(Q)
        moving.append(info["score"])
        avg = np.mean(moving) if moving else 0.0
        best = max(best, info["score"])

        # brief progress print
        print(f"Ep {ep:4d} | score={info['score']:3d} | avg50={avg:6.2f} | eps={eps:.3f}")

    print(f"\nTraining complete. Best score seen: {best}")
    return Q

# ============================================================
# Visualization (Pygame) using learned policy
# ============================================================
def play_visual():
    import pygame  # import here so training doesn't require pygame
    Q = q_load()
    pygame.init()
    WIN = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Flappy Bird AI (Q-Learning)")
    clock = pygame.time.Clock()
    FONT = pygame.font.SysFont("arial", 24, bold=True)

    # simple draw helpers
    def draw_text(text, y, size=24, color=(30,30,30), center=True):
        font = pygame.font.SysFont("arial", size, bold=True)
        surf = font.render(text, True, color)
        rect = surf.get_rect()
        if center: rect.centerx = WIN_W//2
        rect.y = y
        WIN.blit(surf, rect)

    def draw_background(scroll):
        WIN.fill((121, 197, 255))
        for i in range(5):
            x = (scroll * (0.4 + 0.1*i)) % (WIN_W + 200)
            pygame.draw.ellipse(WIN, (255,255,255), (WIN_W - x - 100*i, 80+40*i, 140, 52))

    def draw_ground(offset):
        y = WIN_H - GROUND_H
        pygame.draw.rect(WIN, (222,200,140), (0, y, WIN_W, GROUND_H))
        for i in range(0, WIN_W, 32):
            pygame.draw.rect(WIN, (210,190,130), (i - int(offset) % 32, y+36, 22, 12), border_radius=4)

    # A small live environment wrapper reusing FlappyEnv logic
    env = FlappyEnv(seed=None)
    # for visual, we re-run physics but also render
    def bird_rect():
        return pygame.Rect(int(env.bird_x - BIRD_R), int(env.bird_y - BIRD_R), BIRD_R*2, BIRD_R*2)

    running = True
    paused = False
    scroll = 0.0
    ground_scroll = 0.0
    dt = 1/60.0

    # start fresh episode
    env.reset()

    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_p:
                    paused = not paused
                elif e.key == pygame.K_r:
                    env.reset()

        if paused:
            draw_background(scroll)
            # draw pipes
            for p in env.pipes:
                # draw like original style
                # top
                tr = p.top_rect()
                br = p.bot_rect()
                pygame.draw.rect(WIN, (72,160,88), pygame.Rect(*tr), border_radius=6)
                pygame.draw.rect(WIN, (72,160,88), pygame.Rect(*br), border_radius=6)
            draw_ground(ground_scroll)
            pygame.draw.circle(WIN, (255, 220, 90), (int(env.bird_x), int(env.bird_y)), BIRD_R)
            draw_text("PAUSED", 70, 36)
            pygame.display.flip()
            clock.tick(60)
            continue

        # choose action from Q-table
        s = discretize(env._get_state())
        a = int(np.argmax(Q[s[0], s[1], s[2]]))

        # step world
        _, _, done, info = env.step(a, dt=dt)

        # draw
        scroll += 40 * dt
        ground_scroll += 120 * dt
        draw_background(scroll)

        # pipes
        for p in env.pipes:
            tr = p.top_rect()
            br = p.bot_rect()
            pygame.draw.rect(WIN, (72,160,88), pygame.Rect(*tr), border_radius=6)
            pygame.draw.rect(WIN, (72,160,88), pygame.Rect(*br), border_radius=6)
            cap_h = 12
            pygame.draw.rect(WIN, (60,140,76),
                             pygame.Rect(tr[0]-4, tr[1]+tr[3]-cap_h, PipePair.WIDTH+8, cap_h), border_radius=6)
            pygame.draw.rect(WIN, (60,140,76),
                             pygame.Rect(br[0]-4, br[1], PipePair.WIDTH+8, cap_h), border_radius=6)

        # ground + bird
        draw_ground(ground_scroll)
        pygame.draw.circle(WIN, (255, 220, 90), (int(env.bird_x), int(env.bird_y)), BIRD_R)
        # eye & beak (cute!)
        pygame.draw.circle(WIN, (255,255,255), (int(env.bird_x+5), int(env.bird_y-6)), 4)
        pygame.draw.circle(WIN, (20,20,20), (int(env.bird_x+6), int(env.bird_y-6)), 2)
        beak = [(env.bird_x+BIRD_R, env.bird_y),
                (env.bird_x+BIRD_R+8, env.bird_y-4),
                (env.bird_x+BIRD_R+8, env.bird_y+4)]
        pygame.draw.polygon(WIN, (255,140,0), [(int(a),int(b)) for a,b in beak])

        draw_text(f"Score: {info['score']}", 8, 24)
        draw_text("AI: Q-Learning  |  P: pause  R: restart  ESC: quit", WIN_H-36, 18, (40,40,40))

        if done:
            # restart automatically after a brief text
            draw_text("AI Crashed! Restarting...", 70, 28, (140,20,20))
            pygame.display.flip()
            pygame.time.delay(650)
            env.reset()
            scroll = 0.0
            ground_scroll = 0.0
        else:
            pygame.display.flip()

        clock.tick(60)

    pygame.quit()

# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=0, help="number of training episodes (headless)")
    ap.add_argument("--play", action="store_true", help="visualize the trained agent in Pygame")
    ap.add_argument("--seed", type=int, default=None, help="random seed (optional)")
    args = ap.parse_args()

    if args.train and args.train > 0:
        train(episodes=args.train, seed=args.seed)

    if args.play:
        play_visual()

    if not args.train and not args.play:
        print("Nothing to do. Try:")
        print("  python flappy_ai.py --train 1500")
        print("  python flappy_ai.py --play")

if __name__ == "__main__":
    main()