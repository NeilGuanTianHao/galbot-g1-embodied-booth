import unittest
from unittest.mock import Mock
import json

from g1_dialogue import Desk, valid_items

COW = {"toy_tag": "蓝色小牛", "quantity": 1}
CHICK = {"toy_tag": "黄色小鸡", "quantity": 2}


def result(item):
    answer = {"action": "update", "items": [item], "reply": ""}
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}]}


class DeskTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(side_effect=[result(COW), result(CHICK)])
        self.d = Desk(self.api)
        self.d.receive("我要小牛")
        self.p = self.d.prompt

    def test_text_only(self):
        port, path, body, _ = self.api.call_args.args
        self.assertEqual((port, path, body["model"]), (8011, "/v1/chat/completions", "qwen4"))
        self.assertTrue(all(type(m["content"]) is str for m in body["messages"]))
        self.assertNotIn("tools", body)

    def test_modify_and_duplicate(self):
        self.assertTrue(self.d.presented(self.p))
        self.d.receive("对，等等，换成两只小鸡", prompt_id=self.p)
        new = self.d.prompt
        self.assertFalse(self.d.presented(self.p))
        self.assertTrue(self.d.presented(new))
        self.assertFalse(self.d.presented(new))
        self.assertEqual(self.d.receive("对", prompt_id=self.p)[0], "ignored")
        self.assertEqual(self.d.receive("对", prompt_id=new)[0], "submit")
        self.assertEqual(self.d.receive("对", prompt_id=new)[0], "ignored")
        self.assertEqual(self.d.receive("取消")[0], "ignored")
        events = self.d.orders.events
        self.assertEqual(events[-1]["revision"], 2)
        self.assertEqual(events[-1]["prompt_id"], new)
        self.assertEqual(self.d.orders.items, [CHICK])
        self.assertEqual(sum(e["event_type"] == "order.submit_requested" for e in events), 1)
        self.assertFalse(any(e["event_type"] == "order.locked" for e in events))

    def test_no_playback_or_no_proof(self):
        self.d.receive("对", prompt_id=self.p)
        self.assertFalse(self.d.orders.submission)
        self.d.presented(self.p)
        self.d.receive("对")
        self.assertFalse(self.d.orders.submission)

    def test_echo_partial_silence(self):
        self.d.presented(self.p)
        self.assertEqual(self.d.receive("对", final=False, prompt_id=self.p)[0], "ignored")
        self.assertEqual(self.d.receive("对", source="tts", prompt_id=self.p)[0], "ignored")
        self.d.receive("", prompt_id=self.p)
        self.d.receive("对", prompt_id=self.p)
        self.assertFalse(self.d.orders.submission)

    def test_bad_model_response(self):
        self.d.presented(self.p)
        self.api.side_effect = [result(dict(COW, quantity=False))]
        with self.assertRaises(ValueError):
            self.d.receive("换成小鸡", prompt_id=self.p)
        self.d.receive("对", prompt_id=self.p)
        self.assertFalse(self.d.orders.submission)
        self.assertEqual(self.d.orders.items, [COW])

    def test_bad_items(self):
        for items in ([], [COW,COW], [dict(COW, quantity=0)], [dict(COW, toy_tag="红色小牛")],
                      [dict(COW, quantity=1.1)], [dict(COW, command="move")]):
            with self.assertRaises(ValueError):
                valid_items(items)

    def test_no_visual_inference_or_false_order(self):
        self.assertEqual(self.d.receive("我要中间那个")[0], "clarify")
        self.assertEqual(self.d.receive("我有两只蓝色小牛")[0], "chat")
        self.assertEqual(self.api.call_count, 1)
        self.assertFalse(self.d.orders.submission)


if __name__ == "__main__":
    unittest.main()
