from unittest.mock import patch

import pandas as pd

from graph import nodes


# ============================================================
# STEP 1: Create sample SQL results
# ============================================================

# Assume SQL has already calculated the correct percentages.
df = pd.DataFrame({
    "RETAILER_KEY": [1, 2, 3],
    "RETAILER_NAME": ["Retailer A", "Retailer B", "Retailer C"],
    "revenue": [500, 300, 200],
    "share_of_total_pct": [50.0, 30.0, 20.0],
    "__share_denominator": [1000, 1000, 1000],
})


# ============================================================
# STEP 2: Create a sample LangGraph state
# ============================================================

state = {
    "question": (
        "Calculate every retailer's revenue contribution "
        "and identify the top 2 retailers."
    ),

    "request_mode": "analysis",
    "analysis_required": True,

    "sql_result": df,

    "analysis_code": "",
    "error": None,

    "requested_tables": [
        {
            "title": "All retailers",
            "ranking": None,
        },
        {
            "title": "Top 2 retailers",
            "ranking": {
                "direction": "top",
                "metric": "revenue",
                "limit": 2,
                "key_column": "RETAILER_KEY",
                "name_column": "RETAILER_NAME",
                "grouped": False,
                "additive": True,
            },
        },
    ],
}


# ============================================================
# STEP 3: Simulate correct LLM-generated Python code
# ============================================================

correct_code = """
full = df.copy()

top = full.nlargest(2, "revenue").copy()

top["rank"] = [1, 2]

result = [full, top]
"""


# ============================================================
# STEP 4: Simulate incorrect LLM-generated Python code
# ============================================================

# Intentionally reproduce our previous percentage error.
# Correct percentage: 50%
# Incorrect percentage: 5000%

incorrect_code = """
full = df.copy()

top = full.nlargest(2, "revenue").copy()

top["rank"] = [1, 2]

top["share_of_total_pct"] = top["share_of_total_pct"] * 100

result = [full, top]
"""


# ============================================================
# TEST 1: First attempt incorrect, second attempt correct
# ============================================================

def test_retry_success():

    print("\n" + "=" * 60)
    print("TEST 1: AUTOMATIC RETRY AND RECOVERY")
    print("=" * 60)

    # Simulate two responses from the Python generation model.
    # Attempt 1 returns incorrect code.
    # Attempt 2 returns corrected code.
    with patch.object(
        nodes,
        "generate_python_code",
        side_effect=[incorrect_code, correct_code],
    ) as mock_generator:

        # Execute our actual Python node.
        result = nodes.python_node(state.copy())

        # Confirm that exactly two attempts were made.
        assert mock_generator.call_count == 2, (
            f"Expected 2 attempts. "
            f"Received {mock_generator.call_count}."
        )

        # Check whether the validation error was passed
        # back to the second generation attempt.
        previous_error = (
            mock_generator.call_args_list[1]
            .kwargs["previous_error"]
        )

        assert "Percentage validation failed" in previous_error, (
            f"Expected a mathematical validation error. "
            f"Received: {previous_error}"
        )

        # Confirm that the failing code was also provided.
        assert incorrect_code in previous_error

        # Confirm that the corrected result was accepted.
        assert result.get("error") is None, result.get("error")

        # Retrieve both completed result tables.
        final_tables = result["final_tables"]

        assert len(final_tables) == 2

        full_df = final_tables[0]["df"]
        top_df = final_tables[1]["df"]

        # Confirm that the percentages are correct.
        assert full_df["share_of_total_pct"].tolist() == [
            50.0, 30.0, 20.0
        ]

        assert top_df["share_of_total_pct"].tolist() == [
            50.0, 30.0
        ]

        print("\n[TEST 1 PASSED]")
        print("Incorrect percentages detected.")
        print("Validation error passed to retry mechanism.")
        print("Second attempt returned correct percentages.")
        print("Both result tables generated successfully.")


# ============================================================
# TEST 2: All three attempts return incorrect calculations
# ============================================================

def test_retry_failure():

    print("\n" + "=" * 60)
    print("TEST 2: MAXIMUM RETRY LIMIT")
    print("=" * 60)

    # Simulate incorrect code on every attempt.
    with patch.object(
        nodes,
        "generate_python_code",
        return_value=incorrect_code,
    ) as mock_generator:

        # Execute the actual Python node.
        result = nodes.python_node(state.copy())

        # Confirm that the retry limit was respected.
        assert mock_generator.call_count == 3, (
            f"Expected 3 attempts. "
            f"Received {mock_generator.call_count}."
        )

        # Confirm that an error was returned.
        assert result.get("error") is not None

        assert "Percentage validation failed" in result["error"]

        # Confirm that incorrect tables were never accepted.
        assert not result.get("final_tables")

        assert result.get("python_result") is None

        print("\n[TEST 2 PASSED]")
        print("All three incorrect attempts were rejected.")
        print("Maximum retry limit respected.")
        print("Incorrect result tables were blocked.")


# ============================================================
# STEP 5: Execute both tests
# ============================================================

if __name__ == "__main__":

    test_retry_success()

    test_retry_failure()

    print("\n" + "=" * 60)
    print("ALL PERCENTAGE VALIDATION TESTS PASSED")
    print("=" * 60)