import unittest

from lora_filter.data import build_messages, coerce_sft_text


class DataTests(unittest.TestCase):
    def test_build_messages_from_instruction_output_pair(self):
        messages = build_messages(
            {
                "instruction": "Answer under US law.",
                "input": "Can I sign this contract for someone else?",
                "output": "It depends on your authority and local law.",
            }
        )

        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("Answer under US law.", messages[0]["content"])
        self.assertIn("Can I sign this contract", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "assistant")

    def test_coerce_sft_text_prefers_existing_text_field(self):
        text = coerce_sft_text({"text": "already formatted"}, text_field="text")

        self.assertEqual(text, "already formatted")

    def test_build_messages_accepts_chat_messages(self):
        source = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        }

        self.assertEqual(build_messages(source), source["messages"])


if __name__ == "__main__":
    unittest.main()
