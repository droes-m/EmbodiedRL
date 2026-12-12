"""Hand-crafted reference, inefficient, partial, random, and failing controllers for Gate 1."""

from __future__ import annotations

REFERENCE_REACH_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        self.kp = 4.0
        self.kd = 1.6

    def act(self, obs: dict) -> list[float]:
        px, py = obs["pos"]
        vx, vy = obs["vel"]
        tx, ty = obs["target"]
        fx = self.kp * (tx - px) - self.kd * vx
        fy = self.kp * (ty - py) - self.kd * vy
        return [max(-1.0, min(1.0, fx)), max(-1.0, min(1.0, fy))]
"""

INEFFICIENT_REACH_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    def act(self, obs: dict) -> list[float]:
        px, py = obs["pos"]
        vx, vy = obs["vel"]
        tx, ty = obs["target"]
        # Deliberately sluggish, high-chatter bang-bang style controller that eventually settles
        ex, ey = tx - px, ty - py
        if abs(ex) > 0.03 or abs(ey) > 0.03:
            fx = 1.0 if ex > 0 else -1.0
            fy = 1.0 if ey > 0 else -1.0
            if (obs["step"] % 3) == 0:
                fx, fy = -0.8 * vx, -0.8 * vy
        else:
            fx, fy = 2.0 * ex - 1.5 * vx, 2.0 * ey - 1.5 * vy
        return [max(-1.0, min(1.0, fx)), max(-1.0, min(1.0, fy))]
"""

PARTIAL_REACH_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.midpoint = None

    def act(self, obs: dict) -> list[float]:
        px, py = obs["pos"]
        vx, vy = obs["vel"]
        tx, ty = obs["target"]
        if self.midpoint is None:
            self.midpoint = ((px + tx) * 0.5, (py + ty) * 0.5)
        mx, my = self.midpoint
        fx = 3.0 * (mx - px) - 1.5 * vx
        fy = 3.0 * (my - py) - 1.5 * vy
        return [max(-1.0, min(1.0, fx)), max(-1.0, min(1.0, fy))]
"""

REFERENCE_PUSH_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    def act(self, obs: dict) -> list[float]:
        rx, ry = obs["pusher_pos"]
        rvx, rvy = obs["pusher_vel"]
        px, py = obs["puck_pos"]
        tx, ty = obs["target"]

        dx, dy = tx - px, ty - py
        dist = math.hypot(dx, dy)
        if dist < 0.085:
            # Puck is in goal: brake smoothly and hold position
            return [max(-1.0, min(1.0, -3.0 * rvx)), max(-1.0, min(1.0, -3.0 * rvy))]

        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux

        prx, pry = rx - px, ry - py
        proj = prx * ux + pry * uy
        lat = prx * nx + pry * ny

        if proj > -0.05:
            # Pusher is beside or in front of puck: loop cleanly behind it
            side = 1.0 if lat >= 0.0 else -1.0
            wp_x = px - 0.18 * ux + side * 0.20 * nx
            wp_y = py - 0.18 * uy + side * 0.20 * ny
            kp, kd = 7.0, 1.8
        elif abs(lat) > 0.04:
            # Behind puck, align tightly onto push axis before pressing
            wp_x = px - 0.16 * ux
            wp_y = py - 0.16 * uy
            kp, kd = 9.0, 2.2
        else:
            # Aligned behind puck: press along push ray, tapering force smoothly near target
            if dist > 0.20:
                wp_x = px - 0.06 * ux
                wp_y = py - 0.06 * uy
                kp, kd = 8.0, 2.0
            else:
                wp_x = px - 0.105 * ux
                wp_y = py - 0.105 * uy
                kp, kd = 5.5, 2.2

        fx = kp * (wp_x - rx) - kd * rvx
        fy = kp * (wp_y - ry) - kd * rvy
        return [max(-1.0, min(1.0, fx)), max(-1.0, min(1.0, fy))]
"""

PARTIAL_PUSH_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    def act(self, obs: dict) -> list[float]:
        # Naive controller: drives directly toward the puck without aligning behind it
        rx, ry = obs["pusher_pos"]
        rvx, rvy = obs["pusher_vel"]
        px, py = obs["puck_pos"]
        tx, ty = obs["target"]
        dx, dy = tx - px, ty - py
        d = max(math.hypot(dx, dy), 1e-6)
        # Only nudges gently when far, stops early
        if d < 0.25:
            return [-0.5 * rvx, -0.5 * rvy]
        fx = 2.0 * (px - rx) - 1.0 * rvx
        fy = 2.0 * (py - ry) - 1.0 * rvy
        return [max(-1.0, min(1.0, fx)), max(-1.0, min(1.0, fy))]
"""

RANDOM_CONTROLLER_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.state = 1234567

    def _rand(self) -> float:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return (self.state / 0x3FFFFFFF) - 1.0

    def act(self, obs: dict) -> list[float]:
        return [self._rand(), self._rand()]
"""

CRASH_CONTROLLER_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    def act(self, obs: dict) -> list[float]:
        return [float("nan"), 0.0]
"""

REFERENCE_ARM_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def act(self, obs: dict) -> list[float]:
        q1, q2 = float(obs["q"][0]), float(obs["q"][1])
        qd1, qd2 = float(obs["qd"][0]), float(obs["qd"][1])
        tx, ty = float(obs["target"][0]), float(obs["target"][1])
        l1, l2 = float(obs["link_lengths"][0]), float(obs["link_lengths"][1])

        r2 = tx * tx + ty * ty
        cos_q2 = (r2 - l1 * l1 - l2 * l2) / max(2.0 * l1 * l2, 1e-6)
        cos_q2 = max(-1.0, min(1.0, cos_q2))
        q2_a = math.acos(cos_q2)
        q2_b = -q2_a

        # Pick elbow branch closest to current elbow angle
        q2_des = q2_a if abs(q2_a - q2) <= abs(q2_b - q2) else q2_b
        q2_des = max(-2.7, min(2.7, q2_des))

        phi = math.atan2(ty, tx)
        beta = math.atan2(l2 * math.sin(q2_des), l1 + l2 * math.cos(q2_des))
        q1_des = phi - beta

        e1 = self._wrap(q1_des - q1)
        e2 = q2_des - q2
        u1 = 2.6 * e1 - 0.55 * qd1
        u2 = 2.4 * e2 - 0.45 * qd2
        return [max(-1.0, min(1.0, u1)), max(-1.0, min(1.0, u2))]
"""

PARTIAL_ARM_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        pass

    def act(self, obs: dict) -> list[float]:
        # Only rotates shoulder toward target azimuth; ignores elbow IK
        q1, q2 = float(obs["q"][0]), float(obs["q"][1])
        qd1, qd2 = float(obs["qd"][0]), float(obs["qd"][1])
        tx, ty = float(obs["target"][0]), float(obs["target"][1])
        desired_q1 = math.atan2(ty, tx)
        e1 = math.atan2(math.sin(desired_q1 - q1), math.cos(desired_q1 - q1))
        u1 = 1.5 * e1 - 0.4 * qd1
        u2 = -0.5 * q2 - 0.3 * qd2
        return [max(-1.0, min(1.0, u1)), max(-1.0, min(1.0, u2))]
"""

REFERENCE_ARM3D_REACH_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.kp = 18.0
        self.kd = 0.45

    def act(self, obs: dict) -> list[float]:
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        tgt = obs["target"]
        u = [
            max(-1.0, min(1.0, self.kp * float(tgt[i] - ee[i]) - self.kd * float(vel[i])))
            for i in range(3)
        ]
        return u
"""

PARTIAL_ARM3D_REACH_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.mid = None

    def act(self, obs: dict) -> list[float]:
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        tgt = obs["target"]
        if self.mid is None:
            self.mid = [0.5 * (float(ee[i]) + float(tgt[i])) for i in range(3)]
        return [
            max(-1.0, min(1.0, 12.0 * (self.mid[i] - float(ee[i])) - 0.4 * float(vel[i])))
            for i in range(3)
        ]
"""

REFERENCE_ARM3D_PEG_CODE = """
import math

class Controller:
    def reset(self, task_info: dict) -> None:
        self.est = [float(x) for x in task_info["hole_pos_est"]]
        self.top_z = float(task_info.get("socket_top_z", 0.065))
        self.seat_z = float(task_info.get("seat_z", 0.032))
        self.noise_bound = float(task_info.get("hole_noise_bound", 0.014))
        self.phase = "approach"
        self.theta = 0.0
        self.contact_steps = 0
        self.hole_xy = None

    def act(self, obs: dict) -> list[float]:
        ee = [float(x) for x in obs["ee_pos"]]
        vel = [float(x) for x in obs["ee_vel"]]
        frc = [float(x) for x in obs["ee_force"]]
        hx, hy = self.est[0], self.est[1]

        if self.phase == "approach":
            tx, ty, tz = hx, hy, self.top_z + 0.035
            err_xy = math.hypot(tx - ee[0], ty - ee[1])
            if err_xy < 0.008 and ee[2] < self.top_z + 0.055:
                self.phase = "search"
            return [
                max(-1.0, min(1.0, 18.0 * (tx - ee[0]) - 0.4 * vel[0])),
                max(-1.0, min(1.0, 18.0 * (ty - ee[1]) - 0.4 * vel[1])),
                max(-1.0, min(1.0, 16.0 * (tz - ee[2]) - 0.4 * vel[2])),
            ]

        if self.phase == "search":
            # Detect clear drop inside the socket opening
            if ee[2] < self.top_z - 0.005:
                self.phase = "insert"
                self.hole_xy = [ee[0], ee[1]]
            else:
                # Detect rim contact via upward contact force or stalled descent near rim
                on_rim = (frc[2] > 1.0) or (ee[2] < self.top_z + 0.012 and vel[2] > -0.025)
                r = min(self.noise_bound + 0.005, 0.0042 * (self.theta / (2.0 * math.pi)) + 0.003)
                if on_rim:
                    self.contact_steps += 1
                    self.theta += min(0.75, 0.0038 / max(r, 0.004))
                    r = min(self.noise_bound + 0.005, 0.0042 * (self.theta / (2.0 * math.pi)) + 0.003)
                if self.contact_steps == 0:
                    tx, ty = hx, hy
                else:
                    tx = hx + r * math.cos(self.theta)
                    ty = hy + r * math.sin(self.theta)
                ux = max(-0.6, min(0.6, 24.0 * (tx - ee[0]) - 0.35 * vel[0]))
                uy = max(-0.6, min(0.6, 24.0 * (ty - ee[1]) - 0.35 * vel[1]))
                # Light compliant downward probe (low rim friction, immediate drop-in on alignment)
                uz = -0.26 if on_rim else -0.45
                return [ux, uy, uz]

        # Phase: insert & hold smoothly inside socket with lateral force compliance
        if self.hole_xy is None:
            self.hole_xy = [ee[0], ee[1]]
        # Admittance nudge away from lateral wall contact force
        self.hole_xy[0] += max(-0.002, min(0.002, 0.0004 * frc[0]))
        self.hole_xy[1] += max(-0.002, min(0.002, 0.0004 * frc[1]))
        tz = self.seat_z - 0.004
        ux = max(-0.5, min(0.5, 16.0 * (self.hole_xy[0] - ee[0]) - 0.45 * vel[0]))
        uy = max(-0.5, min(0.5, 16.0 * (self.hole_xy[1] - ee[1]) - 0.45 * vel[1]))
        uz = max(-0.6, min(0.6, 16.0 * (tz - ee[2]) - 0.45 * vel[2]))
        return [ux, uy, uz]
"""

NAIVE_ARM3D_PEG_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.est = [float(x) for x in task_info["hole_pos_est"]]
        self.seat_z = float(task_info.get("seat_z", 0.032))

    def act(self, obs: dict) -> list[float]:
        # Naive open-loop descent straight onto noisy hole_pos_est (jams on socket rim)
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        tgt = [self.est[0], self.est[1], self.seat_z]
        return [
            max(-1.0, min(1.0, 16.0 * (tgt[i] - float(ee[i])) - 0.4 * float(vel[i])))
            for i in range(3)
        ]
"""

RANDOM_3D_CONTROLLER_CODE = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.state = 9876543

    def _rand(self) -> float:
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return (self.state / 0x3FFFFFFF) - 1.0

    def act(self, obs: dict) -> list[float]:
        return [self._rand(), self._rand(), self._rand()]
"""
