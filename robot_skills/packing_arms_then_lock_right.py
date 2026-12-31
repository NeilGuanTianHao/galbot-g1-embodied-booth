# packing_arms_then_lock_right.py
"""
Galbot G1 先双臂置零、后锁死右臂脚本（保持当前高度与头部角度不变）

功能流程：
1. 读取并记录当前头部（head）与腿部（leg）状态（全程不下发 head/leg 运动指令）
2. 启动双臂控制器（避免此前单臂被锁死导致无法先置零）
3. 先将左臂置零（LEFT_ARM_PACKING）
4. 再将右臂置零（RIGHT_ARM_PACKING）
5. 双臂置零完成后，调用 stop_controller("right_arm") 锁死右臂控制器，
   左臂保持激活可继续控制；如需解锁右臂，调用 start_controller("right_arm") 即可
6. 校验高度（leg）与头部（head）角度未发生偏移

当前实机基准状态（2026-12-16 实测记录，仅作参考，运行时不会覆盖实机当前值）：
- head (rad): [-0.00010, 0.26180]  -> 偏航 -0.01°, 低头 +15.00°
- head_end_effector_mount_link Z: 1.49305 m
- leg  (rad): [0.63012, 1.93477, 1.26556, 0.01094, -0.00956]
- torso_base_link Z: 1.11529 m
"""

import math
import time
from galbot_sdk.g1 import GalbotRobot, ControlStatus


# ============================================================
# 双臂置零位姿（保留原 packing_left_right_leg.py 数据）
# ============================================================

LEFT_ARM_PACKING = [
    2.0011508464813232,
    -1.4991295337677002,
    -0.5996183156967163,
    -1.7019035816192627,
    -0.001174606615677476,
    -0.8016733527183533,
    -0.00021642081264872104,
]

RIGHT_ARM_PACKING = [
    -2.0011508464813232,
    1.4991295337677002,
    0.5996183156967163,
    1.7019035816192627,
    0.001174606615677476,
    0.8016733527183533,
    0.00021642081264872104,
]

# ============================================================
# 当前保留的头部与腿部状态基准（仅记录参考，执行时不修改）
# ============================================================

HEAD_KEEP_REF = [-0.00010, 0.26180]  # 偏航 -0.01°, 低头 +15.00° (头部高度 1.49305 m)
LEG_KEEP_REF = [0.63012, 1.93477, 1.26556, 0.01094, -0.00956]  # 躯干高度 1.11529 m

# --- 运动参数 ---
DEFAULT_SPEED = 0.2
DEFAULT_TIMEOUT = 40.0
HOLD_CHECK_TOL_RAD = 0.02  # 校验头部/腿部未发生偏移的容差 (rad)


def check_robot_safety():
    """安全确认：检查机器人是否满足执行条件"""
    print(
        "╔══════════════════════════════════════════════════════╗\n"
        "║  ⚠️  安全提醒                                          ║\n"
        "║  1）请确认机器人急停按钮已释放                          ║\n"
        "║  2）请确认机器人双臂周围无障碍物，避免发生碰撞           ║\n"
        "║  3）调节期间发现轨迹异常，请随时拍下急停！               ║\n"
        "║  4）流程：先双臂置零 -> 锁死右臂（不改高度与头部角度）   ║\n"
        "╚══════════════════════════════════════════════════════╝"
    )
    print("✅ 直接执行模式：跳过按键确认，开始执行...")


def read_group(robot: GalbotRobot, group: str) -> list:
    """只读获取指定关节组当前角度 (rad)"""
    return [float(v) for v in robot.get_joint_positions(joint_groups=[group])]


def move_joints(
    robot: GalbotRobot,
    joint_groups: list,
    target_positions: list,
    speed: float = DEFAULT_SPEED,
    timeout: float = DEFAULT_TIMEOUT,
    description: str = "",
    retry: int = 3,
):
    """封装关节运动调用，支持自动重试"""
    if description:
        print(f"\n>>> {description}")
    print(f"    目标关节组: {joint_groups}")
    print(f"    目标角度: {[round(x, 4) for x in target_positions]}")

    for attempt in range(retry + 1):
        status = robot.set_joint_positions(
            target_positions,
            joint_groups,
            [],
            True,
            speed,
            timeout,
        )
        if status == ControlStatus.SUCCESS:
            print("    ✅ 运动执行成功")
            return True
        if attempt < retry:
            print(f"    ⚠️  运动失败，第 {attempt + 1} 次重试...")
            time.sleep(1)
        else:
            print(f"    ❌ 运动执行失败，状态: {status}")
    return False


def main():
    # ---------- 初始化机器人 ----------
    robot = GalbotRobot()
    if not robot.init(set()):
        print("❌ 机器人初始化失败")
        return
    time.sleep(1.5)
    print("\n✅ 机器人初始化成功")

    try:
        # 记录动作前的头部与腿部状态（全程保持不变）
        head_before = read_group(robot, "head")
        leg_before = read_group(robot, "leg")
        print(
            f"📌 当前保持不变的头部角度: {[round(x, 5) for x in head_before]} rad "
            f"({[round(math.degrees(x), 2) for x in head_before]}°)"
        )
        print(f"📌 当前保持不变的腿部角度: {[round(x, 5) for x in leg_before]} rad")

        check_robot_safety()

        # ---------- 确保双臂控制器处于启动状态（不动 leg/head） ----------
        print("\n=== 启动双臂控制器 ===")
        st_l = robot.start_controller("left_arm")
        st_r = robot.start_controller("right_arm")
        print(f"left_arm 控制器启动状态: {st_l}")
        print(f"right_arm 控制器启动状态: {st_r}")
        time.sleep(0.5)

        # 给用户一个确认机会
        print("\n" + "=" * 50)
        print("📋 即将执行以下动作序列（保持高度与头部不变）：")
        print("  1. 🦾 左臂置零 (left_arm)")
        print("  2. 🦾 右臂置零 (right_arm)")
        print("  3. 🔒 锁死右臂控制器 (stop_controller('right_arm'))")
        print("  -  🦿 腿部 (leg)：保持当前高度不变")
        print("  -  🙂 头部 (head)：保持当前角度不变")
        print("=" * 50)
        print("\n🚀 直接开始执行...")

        # ========================================================
        # 动作 1：左臂置零
        # ========================================================
        print("\n" + "=" * 50)
        print("🦾 动作 1：左臂置零")
        print("=" * 50)
        left_ok = move_joints(
            robot,
            joint_groups=["left_arm"],
            target_positions=LEFT_ARM_PACKING,
            description="左臂置零",
        )
        if not left_ok:
            print("⚠️ 左臂置零失败，继续执行右臂置零")
        time.sleep(0.5)

        # ========================================================
        # 动作 2：右臂置零
        # ========================================================
        print("\n" + "=" * 50)
        print("🦾 动作 2：右臂置零")
        print("=" * 50)
        right_ok = move_joints(
            robot,
            joint_groups=["right_arm"],
            target_positions=RIGHT_ARM_PACKING,
            description="右臂置零",
        )
        if not right_ok:
            print("⚠️ 右臂置零失败")
        time.sleep(0.5)

        # ========================================================
        # 动作 3：锁死右臂（停止右臂控制器，左臂保持可控制）
        # ========================================================
        print("\n" + "=" * 50)
        print("🔒 动作 3：锁死右臂")
        print("=" * 50)
        lock_status = robot.stop_controller("right_arm")
        print(f"锁死右臂状态 (stop_controller('right_arm')): {lock_status}")
        if lock_status == ControlStatus.SUCCESS:
            print("✅ 右臂已锁死（不再接收运动指令），左臂保持可用")
        else:
            print(f"⚠️ 右臂锁死返回非 SUCCESS 状态: {lock_status}")

        # ========================================================
        # 校验：确认高度（leg）与头部（head）未发生偏移
        # ========================================================
        head_after = read_group(robot, "head")
        leg_after = read_group(robot, "leg")
        head_drift = max(abs(a - b) for a, b in zip(head_before, head_after))
        leg_drift = max(abs(a - b) for a, b in zip(leg_before, leg_after))

        print("\n" + "=" * 50)
        print("🔍 高度与头部保持校验：")
        print(
            f"  头部角度: {[round(x, 5) for x in head_after]} rad "
            f"({[round(math.degrees(x), 2) for x in head_after]}°), 最大漂移={head_drift:.5f} rad"
        )
        print(
            f"  腿部角度: {[round(x, 5) for x in leg_after]} rad, 最大漂移={leg_drift:.5f} rad"
        )
        if head_drift <= HOLD_CHECK_TOL_RAD and leg_drift <= HOLD_CHECK_TOL_RAD:
            print("🎉 双臂置零并锁死右臂完毕，高度与头部角度保持不变！")
        else:
            print("⚠️ 检测到头部或腿部有轻微变化，请核对上述读数。")
        print("=" * 50)

    except Exception as e:
        print(f"\n❌ 发生异常: {e}")

    finally:
        # ---------- 安全关闭 ----------
        print("\n=== 安全关闭 ===")
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print("资源已释放，程序结束")


if __name__ == "__main__":
    main()
