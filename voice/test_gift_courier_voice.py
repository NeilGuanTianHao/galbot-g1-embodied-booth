#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G1 礼物派送员 v1.0 语音链路自动化验收测试（离线状态机 + 可选真机 Qwen4 联调）

用法：
  python test_gift_courier_voice.py           # 仅跑离线状态机全套 10 项测试
  python test_gift_courier_voice.py --live    # 额外连 127.0.0.1:8011 (Qwen4) 实测真实多轮对话
"""

from __future__ import annotations

import argparse
import json
import sys
import unittest
import urllib.request

from gift_courier_voice import (
    F41_DEPART,
    F46_SINGLE_END,
    GiftCourierStateMachine,
    P00_GREETING,
    TURN_SCHEMA,
    format_confirm_sentence,
    format_multi_depart,
    format_multi_ending,
)


class TestGiftCourierStateMachine(unittest.TestCase):
    def test_f11_to_f19_exact_templates(self):
        self.assertEqual(format_confirm_sentence([{"toy_tag": "蓝色小牛", "quantity": 1}]), "好的，一只蓝色小牛，对吧？")
        self.assertEqual(format_confirm_sentence([{"toy_tag": "红色小老虎", "quantity": 1}]), "好的，一只红色小老虎，对吧？")
        self.assertEqual(format_confirm_sentence([{"toy_tag": "黄色小鸡", "quantity": 1}]), "好的，一只黄色小鸡，对吧？")
        self.assertEqual(
            format_confirm_sentence([{"toy_tag": "蓝色小牛", "quantity": 2}]),
            "好的，两只蓝色小牛。我放好后，你从篮子里拿，好吗？",
        )
        self.assertEqual(
            format_confirm_sentence([{"toy_tag": "蓝色小牛", "quantity": 1}, {"toy_tag": "黄色小鸡", "quantity": 1}]),
            "好的，一只蓝色小牛，一只黄色小鸡，一共两只。我放好后，你从篮子里拿，好吗？",
        )

    def test_f51_f53_f55_f56_f57_f58_multi_templates(self):
        self.assertEqual(format_multi_depart(["蓝色小牛", "蓝色小牛"], 0), "我先去拿第一只，两只都送到再叫你哟！")
        self.assertEqual(format_multi_depart(["蓝色小牛", "蓝色小牛"], 1), "我再去拿第二只，等我一下哟！")
        self.assertEqual(format_multi_depart(["蓝色小牛", "黄色小鸡"], 0), "我先去拿蓝色小牛，两只都送到再叫你哟！")
        self.assertEqual(format_multi_depart(["蓝色小牛", "黄色小鸡"], 1), "我再去拿黄色小鸡，马上回来！")
        self.assertEqual(
            format_multi_ending([{"toy_tag": "蓝色小牛", "spot": "basket"}, {"toy_tag": "黄色小鸡", "spot": "basket"}]),
            "两只礼物都在篮子里啦，请拿好。祝你今天开心！",
        )
        self.assertEqual(
            format_multi_ending([{"toy_tag": "蓝色小牛", "spot": "table"}, {"toy_tag": "蓝色小牛", "spot": "basket"}]),
            "两只蓝色小牛都到啦！一只在桌上，一只在篮子里。祝你今天开心！",
        )
        self.assertEqual(
            format_multi_ending([{"toy_tag": "蓝色小牛", "spot": "table"}]),
            "你的礼物都在桌上啦，请拿好。祝你今天开心！",
        )
        self.assertEqual(
            format_multi_ending([{"toy_tag": "蓝色小牛", "spot": "unknown"}]),
            "请你看一下桌上和篮子里的玩偶。",
        )

    def test_single_flow_with_interjection_and_ending_return_to_free(self):
        sm = GiftCourierStateMachine()
        self.assertEqual(sm.trigger_p00_greeting(), P00_GREETING)
        # 同一轮不再重复 P00
        self.assertIsNone(sm.trigger_p00_greeting())

        # 1. 单独说“小牛” -> ask_intent (F06), 保持 FREE 不建单
        r1 = sm.on_user_turn("小牛", {"action": "ask_intent", "items": [], "pending_qty": 0, "reply": "你想了解蓝色小牛，还是想带一只回家呀？"})
        self.assertEqual(sm.mode, sm.MODE_FREE)
        self.assertEqual(sm.items, [])
        self.assertIn("你想了解蓝色小牛", r1["reply"])

        # 2. 明确领取 -> ORDERING + 冻结右臂 + F11
        r2 = sm.on_user_turn("我可以要一只小牛吗？", {"action": "update", "items": [{"toy_tag": "蓝色小牛", "quantity": 1}], "pending_qty": 0, "reply": ""})
        self.assertEqual(sm.mode, sm.MODE_ORDERING)
        self.assertTrue(r2["freeze_right_arm"])
        self.assertEqual(r2["reply"], "好的，一只蓝色小牛，对吧？")
        self.assertIsNotNone(r2["prompt_id"])

        # 未播完时说“对！” -> 拒绝提交，重新复述
        r_early = sm.on_user_turn("对！", {"action": "confirm", "items": [], "pending_qty": 0, "reply": ""})
        self.assertIsNone(r_early["submit_order"])
        self.assertEqual(sm.mode, sm.MODE_ORDERING)

        # 模拟最新确认播完
        self.assertIsNotNone(sm.on_confirm_prompt_played(r_early["prompt_id"]))

        # 3. 确认期间插问工艺 -> 保留草稿 + 回答后自动重新复述 F11
        r_ask = sm.on_user_turn("小牛是什么工艺？", {"action": "chat", "items": [], "pending_qty": 0, "reply": "它的蓝色小花衣灵感来自苗绣，是苗族的传统刺绣。"})
        self.assertEqual(sm.mode, sm.MODE_ORDERING)
        self.assertEqual(len(sm.items), 1)
        self.assertIn("苗绣", r_ask["reply"])
        self.assertIn("好的，一只蓝色小牛，对吧？", r_ask["reply"])
        self.assertIsNotNone(r_ask["prompt_id"])

        # 播完新复述后，顾客明确肯定 -> 提交锁单
        self.assertIsNotNone(sm.on_confirm_prompt_played(r_ask["prompt_id"]))
        r_yes = sm.on_user_turn("对！", {"action": "confirm", "items": [], "pending_qty": 0, "reply": ""})
        self.assertIsNotNone(r_yes["submit_order"])
        self.assertEqual(sm.mode, sm.MODE_WAITING_LOCK)

        # HALO 锁单 -> EXECUTING，期间顾客插话被忽略
        lock_info = sm.on_order_locked("ord-001")
        self.assertEqual(lock_info["order_mode"], "1")
        self.assertEqual(sm.mode, sm.MODE_EXECUTING)
        r_ign = sm.on_user_turn("换一只小鸡", {"action": "update", "items": [{"toy_tag": "黄色小鸡", "quantity": 1}], "pending_qty": 0, "reply": ""})
        self.assertTrue(r_ign["ignored_during_exec"])

        # 交付完成播 F46 -> 未播完仍不可切回 FREE -> 播完最后一个音节立即回 FREE
        pid, end_txt = sm.begin_ending_playback()
        self.assertEqual(end_txt, F46_SINGLE_END)
        self.assertEqual(sm.mode, sm.MODE_ENDING_PLAYBACK)
        self.assertFalse(sm.on_ending_played("wrong-pid"))
        self.assertEqual(sm.mode, sm.MODE_ENDING_PLAYBACK)
        self.assertTrue(sm.on_ending_played(pid))
        self.assertEqual(sm.mode, sm.MODE_FREE)
        self.assertEqual(sm.items, [])
        self.assertFalse(sm.right_arm_frozen)


def run_live_qwen4_check(base_url: str = "http://127.0.0.1:8011") -> None:
    def ask_qwen(messages):
        payload = {
            "model": "qwen4",
            "temperature": 0,
            "max_tokens": 140,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "gift_courier_turn", "strict": True, "schema": TURN_SCHEMA},
            },
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode("utf-8"))
        return json.loads(res["choices"][0]["message"]["content"])

    print("\n=== LIVE Qwen4 v1.0 Dialogue Verification ===", flush=True)
    sm = GiftCourierStateMachine()
    print("[P00]", sm.trigger_p00_greeting(), flush=True)

    turns = [
        ("小牛。", "ask_intent"),
        ("我可以拿两只吗？", "chat"),
        ("我可以要一只小牛吗？", "update"),
        ("小牛是什么工艺？", "chat"),
        ("对！", "confirm"),
    ]
    for user_text, expected_action in turns:
        msgs = sm.build_llm_messages(user_text)
        parsed = ask_qwen(msgs)
        out = sm.on_user_turn(user_text, parsed)
        print(f"User: {user_text} -> parsed={parsed['action']} | mode={sm.mode} | reply={out['reply']}", flush=True)
        assert parsed["action"] == expected_action, f"Expected {expected_action}, got {parsed}"
        if out.get("prompt_id"):
            sm.on_confirm_prompt_played(out["prompt_id"])
    assert sm.mode == sm.MODE_WAITING_LOCK
    sm.on_order_locked("live-check-001")
    pid, end_txt = sm.begin_ending_playback()
    assert sm.on_ending_played(pid) and sm.mode == sm.MODE_FREE
    # 回到自由互动后同一顾客道谢
    msgs_thx = sm.build_llm_messages("谢谢你！")
    parsed_thx = ask_qwen(msgs_thx)
    out_thx = sm.on_user_turn("谢谢你！", parsed_thx)
    print(f"User: 谢谢你！ -> parsed={parsed_thx['action']} | mode={sm.mode} | reply={out_thx['reply']}", flush=True)
    assert parsed_thx["action"] == "chat" and sm.mode == sm.MODE_FREE
    print("LIVE_QWEN4_V1_ALL_PASSED!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--qwen-url", default="http://127.0.0.1:8011")
    args, rest = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGiftCourierStateMachine)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if args.live:
        run_live_qwen4_check(args.qwen_url)
