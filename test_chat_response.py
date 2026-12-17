import unittest
from unittest.mock import Mock, patch

import pandas as pd

import flask_app


class ChatResponseTest(unittest.TestCase):
    def test_query_returns_only_the_new_turn_and_preserves_history(self):
        client = flask_app.app.test_client()
        runner = Mock()
        runner.run_question.side_effect = [
            {"final_response": "Previous answer"},
            {
                "final_response": "Denmark had the lowest sales quantity.",
                "sql_result": pd.DataFrame({
                    "COUNTRY": ["Denmark", "Sweden", "Switzerland"],
                    "total_quantity": [1301136, 1681811, 1822191],
                }),
                "trace": {
                    "ms": 3951, "calls": 2,
                    "steps": [{
                        "name": "SQL", "status": "Done", "ms": 2950,
                        "calls": 1, "detail": "Retrieved 3 records.",
                        "code": "SELECT COUNTRY FROM Ranked",
                    }],
                },
            },
        ]
        question = "Show the bottom 3 countries by total sales quantity."
        with patch.dict("sys.modules", graph_runner=runner), patch.object(
            flask_app, "chat_sessions", {}
        ):
            self.assertEqual(client.post("/", data={"question": "First"}).status_code, 302)
            response = client.post("/", data={"question": question},
                                   headers={"X-Chat-Request": "turn"})
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertEqual(data["history_limit"], flask_app.MAX_MESSAGES)
            html = data["html"]
            self.assertNotIn("Previous answer", html)
            self.assertIn(question, html)
            self.assertIn("Retrieved 3 records.", html)
            self.assertIn("Denmark had the lowest sales quantity.", html)
            self.assertIn("Switzerland", html)
            page = client.get("/").get_data(as_text=True)
            self.assertIn("Previous answer", page)
            self.assertEqual(page.count(question), 1)
            self.assertEqual(runner.run_question.call_count, 2)
