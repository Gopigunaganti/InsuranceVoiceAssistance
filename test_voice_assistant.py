import tempfile
import unittest
from pathlib import Path

from voice_assistant import (
    DEMO_POLICIES,
    PolicyRetriever,
    answer_question,
    load_policy_documents,
    word_error_rate,
)


class VoiceAssistantTests(unittest.TestCase):
    def test_wer_handles_exact_match_and_word_substitution(self):
        self.assertEqual(word_error_rate("claim is covered", "claim is covered"), 0)
        self.assertAlmostEqual(word_error_rate("claim is covered", "claim was covered"), 1 / 3)

    def test_wer_rejects_empty_reference(self):
        with self.assertRaises(ValueError):
            word_error_rate("", "anything")

    def test_policy_loader_uses_demo_only_when_no_files_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            documents, is_demo = load_policy_documents(directory)
            self.assertTrue(is_demo)
            self.assertEqual(documents, DEMO_POLICIES)

            policy_path = Path(directory) / "policy.txt"
            policy_path.write_text("Claims need a completed claim form.", encoding="utf-8")
            documents, is_demo = load_policy_documents(directory)
            self.assertFalse(is_demo)
            self.assertEqual(documents[0]["text"], "Claims need a completed claim form.")

    def test_retriever_abstains_when_policy_has_no_answer(self):
        retriever = PolicyRetriever(DEMO_POLICIES)
        result = answer_question("What is the office's cafeteria menu?", retriever)
        self.assertEqual(result["answer_mode"], "abstain")
        self.assertEqual(result["source"], "")
        self.assertIn("don't know", result["answer"])

    def test_retrieved_answer_is_an_exact_policy_sentence(self):
        retriever = PolicyRetriever(DEMO_POLICIES)
        result = answer_question("How long is the initial waiting period?", retriever)
        source = next(doc for doc in DEMO_POLICIES if doc["source"] == result["source"])
        self.assertIn(result["answer"], source["text"])
        self.assertIn("30-day initial waiting period", result["answer"])


if __name__ == "__main__":
    unittest.main()
