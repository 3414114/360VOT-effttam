from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
import numpy as np


class PanoKalmanTracker:
    def __init__(self, init_bfov, process_noise=0.1, measurement_noise=5.0):
        """
        初始化全景卡尔曼滤波器
        状态向量 X = [lon, lat, fov_h, fov_v, v_lon, v_lat, v_fh, v_fv] (8维)
        """
        self.kf = KalmanFilter(dim_x=8, dim_z=4)

        # 1. 状态转移矩阵 F (匀速模型: x = x + v*dt)
        dt = 1.0
        self.kf.F = np.eye(8)
        self.kf.F[0, 4] = dt  # lon += v_lon
        self.kf.F[1, 5] = dt  # lat += v_lat
        self.kf.F[2, 6] = dt  # fov_h += v_fh
        self.kf.F[3, 7] = dt  # fov_v += v_fv

        # 2. 观测矩阵 H
        self.kf.H = np.eye(4, 8)

        # 3. 初始状态
        self.kf.x = np.array([
            init_bfov.clon,
            init_bfov.clat,
            init_bfov.fov_h,
            init_bfov.fov_v,
            0., 0., 0., 0.
        ]).reshape(8, 1)

        # 4. 噪声矩阵 P (初始不确定性)
        self.kf.P *= 100.0

        # R (测量噪声): 观测时的抖动
        self.kf.R = np.eye(4) * measurement_noise
        # 🔧 技巧1：我们可以让垂直方向的测量噪声稍大一点，让KF更不敏感垂直抖动
        self.kf.R[1, 1] *= 2.0  # lat noise

        # Q (过程噪声): 预测时的不确定性
        # 🔧 技巧2：构建各向异性的 Q 矩阵
        # 我们希望水平方向(lon)允许灵活变化，垂直方向(lat)相对僵硬
        q_var = process_noise
        # 创建一个 8x8 的全零矩阵
        self.kf.Q = np.eye(8) * 0.001

        # 使用 Q_discrete_white_noise 填充对应块，但我们要手动微调
        # 这里为了简单，我们手动设置对角线方差，效果更可控
        # [位置噪声, 速度噪声]
        pos_noise = 0.01
        vel_noise = 0.1

        # 水平方向 (Lon) - 允许较大的速度噪声 (因为车会转弯，速度会变)
        self.kf.Q[0, 0] = pos_noise
        self.kf.Q[4, 4] = vel_noise * 1.0

        # 垂直方向 (Lat) - 给予极小的速度噪声 (假设物体几乎不垂直变速)
        self.kf.Q[1, 1] = pos_noise
        self.kf.Q[5, 5] = vel_noise * 0.01  # <--- 关键：限制垂直加速度

        self.lost_counter = 0

    def _normalize_state(self):
        """辅助函数：归一化经度，限制纬度和尺寸"""
        # 1. 经度归一化 [-180, 180)
        self.kf.x[0, 0] = (self.kf.x[0, 0] + 180) % 360 - 180

        # 2. 纬度钳位 [-90, 90]
        self.kf.x[1, 0] = np.clip(self.kf.x[1, 0], -90, 90)

        # 3. 尺寸限制
        self.kf.x[2, 0] = max(3, self.kf.x[2, 0])
        self.kf.x[3, 0] = max(3, self.kf.x[3, 0])

    def update(self, bfov):
        """当有检测结果时，更新"""
        self.lost_counter = 0

        # 安全转换
        def to_scalar(val):
            return val.item() if hasattr(val, 'item') else val

        obs_lon = to_scalar(bfov.clon)
        obs_lat = to_scalar(bfov.clat)
        obs_fov_h = to_scalar(bfov.fov_h)
        obs_fov_v = to_scalar(bfov.fov_v)

        pred_lon = self.kf.x[0, 0]

        # 经度环绕处理
        diff = obs_lon - pred_lon
        if diff > 180:
            obs_lon -= 360
        elif diff < -180:
            obs_lon += 360

        z = np.array([obs_lon, obs_lat, obs_fov_h, obs_fov_v]).reshape(4, 1)
        self.kf.update(z)
        self._normalize_state()

    def predict(self):
        """当目标丢失时，纯预测"""

        # 1. 执行标准预测 (这一步会根据当前速度更新位置: x += v)
        self.kf.predict()

        # ==========================================
        # 🔧 关键修改：手动干预速度向量 (Velocity Decay)
        # ==========================================

        # 索引说明:
        # x[4]: v_lon (水平速度) -> 保持，或者轻微衰减 (0.95)
        # x[5]: v_lat (垂直速度) -> 强力衰减 (0.1) 或者直接归零 (0.0)
        # x[6]: v_fh  (宽度变化)
        # x[7]: v_fv  (高度变化)

        # 策略：丢失时，让垂直方向的动量迅速消失，防止“飞”到天上或地下
        vertical_decay = 0.1  # 每次预测，垂直速度变成原来的 10%
        horizontal_decay = 0.95  # 水平速度稍微减一点点，模拟摩擦力

        self.kf.x[4, 0] *= horizontal_decay  # 保持水平运动趋势
        self.kf.x[5, 0] *= vertical_decay  # ⚡ 迅速扼杀垂直漂移

        # 尺寸变化也可以做衰减，防止丢失时框变得极大或极小
        self.kf.x[6, 0] *= 0.8
        self.kf.x[7, 0] *= 0.8

        self.lost_counter += 1
        self._normalize_state()

        return (self.kf.x[0, 0], self.kf.x[1, 0],
                self.kf.x[2, 0], self.kf.x[3, 0])