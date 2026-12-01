
from typing import TypedDict
import pandas as pd


class AgentState(TypedDict):
    question: str
    request_mode: str

    # SQL execution
    sql_query: str
    sql_result: pd.DataFrame | None

    # Initial Python processing
    python_code: str
    python_result: pd.DataFrame | None

    # Analysis workflow
    analysis_required: bool
    analysis_code: str
    analysis_result: pd.DataFrame | None
    analysis_attempts: int

    # Descriptions of the final tables requested for this question.
    requested_tables: list[dict]  # What the planner wants to display.
    final_tables: list[dict]      # Completed tables, each with a title and DataFrame.

    # Final response
    final_response: str
    error: str | None
